"""Compare frozen and current detectors on unchanged Gazebo frames."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time
from types import ModuleType

import cv2
import numpy as np

from evaluate_curve_calibration import (Course, SURVEY, camera_info, draw, evaluate_points, load,
                                        reference_in_robot, save_csv)
from robot_panel.curve_sensor_fusion import CurveFusion, lower_observation
from robot_panel.front_lane_detection import FrontGroundProjection, detect_front_lane
from robot_panel.lane_detection import LaneConfig, LaneDetector
from robot_panel.perspective_correction import PerspectiveCalibrations


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"evidence/autorace_curve_optimization"
ARCHIVE = ROOT/"evidence/autorace_curve_calibration"


def stats(values):
    return dict(n=len(values), median=float(np.median(values)), p95=float(np.percentile(values, 95)),
                maximum=float(np.max(values))) if len(values) else None


def read_rgb(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def main():
    cv2.setNumThreads(1)
    baseline = ModuleType("robot_panel.front_baseline")
    sys.modules[baseline.__name__] = baseline
    source = OUT/"front_baseline.py.txt"
    exec(compile(source.read_text(encoding="utf-8"), str(source), "exec"), baseline.__dict__)
    config = LaneConfig.load()
    detector = LaneDetector(config)
    calibrations = PerspectiveCalibrations()
    front_cal, line_cal = calibrations.get("front"), calibrations.get("line")
    course = Course(load(SURVEY))
    results = {}
    for label, dataset in (("archived", ARCHIVE), ("new", OUT)):
        rows, estimates = [], []
        for epoch, case in enumerate(load(dataset/"cases.json"), 1):
            directory = dataset/"stations"/case["name"]
            if not (directory/"stationary.json").exists():
                continue
            raw = load(directory/"stationary.json")
            info = camera_info(raw["camera_info"]["front"])
            tf = raw["camera_tf"]["front"]
            before, after = (module(info, tf, front_cal) for module in (baseline.FrontGroundProjection, FrontGroundProjection))
            for projection in (before, after):
                projection.maps((0., 0., 1.), 0.)
            stripes = reference_in_robot(raw, course)
            wheel = raw["own_odometry"]["odometry"]
            encoder = dict(wheel, epoch=epoch, history_revision=wheel["revision"])
            history = raw["own_odometry"]["poses"]
            legacy_fusion, fusion = CurveFusion(), CurveFusion()
            front_rows, lower_rows = (raw["cameras"][name]["samples"] for name in ("front", "line"))
            for index, sample in enumerate(front_rows):
                began = time.perf_counter()
                rgb = read_rgb(directory/f"front_{index:02}.png")
                lower_index, lower = min(enumerate(lower_rows), key=lambda pair: abs(pair[1]["stamp_ns"]-sample["stamp_ns"]))
                lower_rgb = read_rgb(directory/f"line_{lower_index:02}.png")
                decode_ms = (time.perf_counter()-began)*1000
                stamp = sample["stamp_ns"]
                clock = max(sample["clock_ns"], lower["clock_ns"], stamp, lower["stamp_ns"])
                now = max(sample["arrived"], lower["arrived"])
                kwargs = dict(stamp_ns=stamp, clock_ns=clock, arrived=sample["arrived"], now=now,
                              epoch=epoch, lane_config=config)
                stages = {}
                old = baseline.detect_front_lane(rgb, before, **kwargs)
                new = detect_front_lane(rgb, after, **kwargs, profile=stages)
                observation = lower_observation(lower["legacy_lane"], ppm=line_cal.ppm, far=line_cal.far_m,
                                                reference_x=line_cal.reference_x, stamp_ns=lower["stamp_ns"],
                                                arrived=lower["arrived"], epoch=epoch, tf_ok=True)
                bev, valid = line_cal.warp(lower_rgb)
                lane = detector.detect(bev, "line", "bev", valid, line_cal.reference_x)
                paint = (dict(yellow=lane.yellow_mask, white=lane.white_mask), lane.roi_mask,
                         line_cal.ppm, line_cal.far_m, line_cal.reference_x)
                prefer_lower = case["position"] == "exit"
                old_fused = legacy_fusion.update(old.result, observation, encoder, history, now=now, clock_ns=clock,
                                                 epoch=epoch, prefer_lower=prefer_lower)
                fused = fusion.update(new.result, observation, encoder, history, now=now, clock_ns=clock, epoch=epoch,
                                      prefer_lower=prefer_lower, lower_paint=paint)
                scored, identified = evaluate_points(new.result, stripes, case["name"], index)
                errors = [abs(r["error_mm"]) for r in scored if r["scored"]]
                keys = ("state", "left_m", "right_m", "center_m", "quality", "observed_length_m", "diagnostics")
                equivalent = all(old.result.get(key) == new.result.get(key) for key in keys)
                rows.append(dict(case=case["name"], station=case["position"], frame=index, stamp_ns=stamp,
                                 lower_stamp_ns=lower["stamp_ns"], front_age_ros_ms=sample["ros_age_s"]*1000,
                                 lower_age_ros_ms=lower["ros_age_s"]*1000, equivalent=equivalent, identified=identified,
                                 lower_state=observation["state"], state=fused["state"], reason=fused["reason"],
                                 legacy_state=old_fused["state"], legacy_reason=old_fused["reason"],
                                 diagnostic_status=fused["diagnostic_status"], local_sides=" ".join(fused.get("local_lower_support_m", {})),
                                 max_error_mm=max(errors, default=None), old_ms=old.result["detector_ms"],
                                 new_ms=new.result["detector_ms"], fusion_ms=fused["fusion_ms"], decode_two_png_ms=decode_ms, **stages))
                if label == "new":
                    estimates.append(dict(case=case["name"], frame=index, front=new.result, lower=observation, fusion=fused))
            if label == "new" and new.ground_rgb is not None:
                draw(directory, rgb, new)
        if not rows:
            continue
        save_csv(OUT/(label+".csv"), rows)
        if estimates:
            (OUT/"new-observations.json").write_text(json.dumps(estimates, allow_nan=False), encoding="utf-8")
        station_rows = defaultdict(list)
        for row in rows:
            station_rows[row["station"]].append(row)
        results[label] = dict(frames=len(rows), equivalent=sum(r["equivalent"] for r in rows),
                              identified=sum(r["identified"] for r in rows), max_error_mm=max(r["max_error_mm"] or 0 for r in rows),
                              baseline_reasons=dict(Counter(r["legacy_reason"] for r in rows)),
                              reasons=dict(Counter(r["reason"] for r in rows)),
                              stations={key: dict(total=len(data), baseline=sum(r["legacy_state"] == "observed" for r in data),
                                                  agreed=sum(r["state"] == "observed" for r in data),
                                                  local=sum(bool(r["local_sides"]) for r in data),
                                                  lower_pair=sum(r["lower_state"] == "paired" for r in data),
                                                  lower_partial=sum(r["lower_state"] == "partial" for r in data))
                                        for key, data in station_rows.items()},
                              timing={key: stats([r[key] for r in rows]) for key in rows[0] if key.endswith("_ms") and key != "max_error_mm"})
    (OUT/"comparison.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    if results["archived"]["equivalent"] != 312:
        raise SystemExit("Detector geometry changed on the held-out archive")


if __name__ == "__main__":
    main()
