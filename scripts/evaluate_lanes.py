#!/usr/bin/env python3
"""Offline numerical observations on real captured frames; no ROS or movement."""
import argparse
import copy
import json
import pathlib

import cv2
import numpy as np

from robot_panel.lane_detection import LaneConfig, LaneDetector, draw_lane_overlay
from robot_panel.perspective_correction import PerspectiveCalibrations, mark_unavailable

parser = argparse.ArgumentParser()
parser.add_argument("--directory", default="evidence/lanes")
args = parser.parse_args()
root = pathlib.Path(__file__).resolve().parents[1]
directory = root/args.directory
captured = json.loads((directory/"capture.json").read_text())
detector = LaneDetector()
if detector.error:
    raise ValueError(detector.error)
calibrations = PerspectiveCalibrations()
report = {"method": "Actual captured RGB; original and BEV in independent coordinates; heuristic quality, not ground truth accuracy",
          "validation_scope": "One stationary pose and distinct timestamps; complete-track accuracy not measured", "frames": [], "probes": []}
for camera, frames in captured["cameras"].items():
    for index, sample in enumerate(frames):
        rgb = cv2.cvtColor(cv2.imread(str(directory/sample["file"])), cv2.COLOR_BGR2RGB)
        calibration = calibrations.get(camera)
        corrected, valid = calibration.warp(rgb)
        for source, image, mask, reference_x in (("original", rgb, None, None),
                ("bev", corrected, valid, calibration.reference_x)):
            frame = detector.detect(image, camera, source, mask, reference_x)
            report["frames"].append(dict(frame.result, stamp_ns=sample["stamp_ns"], frame=index))
            if index == 0:
                prefix = camera+"_"+source
                output = draw_lane_overlay(image, frame, True)
                if mask is not None:
                    output = mark_unavailable(output, mask)
                cv2.imwrite(str(directory/(prefix+"_result.png")), cv2.cvtColor(output, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(directory/(prefix+"_yellow.png")), frame.yellow_mask)
                cv2.imwrite(str(directory/(prefix+"_white.png")), frame.white_mask)
    if camera == "line":
        original = cv2.cvtColor(cv2.imread(str(directory/frames[0]["file"])), cv2.COLOR_BGR2RGB)
        corrected, valid = calibration.warp(original)
        for name, source, image, mask, polygon, ref, sections in (
                ("left_only_roi", "bev", corrected, valid, [[.12,.1],[.45,.1],[.45,.95],[.12,.95]], .8, [.35,.6,.8]),
                ("no_boundary_roi", "bev", corrected, valid, [[.45,.1],[.55,.1],[.55,.95],[.45,.95]], .8, [.35,.6,.8]),
                ("distant_visible_bend", "original", original, None, [[.05,0],[.80,0],[.80,.12],[.05,.12]], .08, [.03,.06,.08])):
            data = copy.deepcopy(detector.config.data)
            data["configuration_id"] += "-probe-"+name
            data["profiles"][camera][source].update(roi=polygon, reference_y_ratio=ref, sample_y_ratios=sections)
            frame = LaneDetector(LaneConfig(data)).detect(image, camera, source, mask,
                calibration.reference_x if source == "bev" else None)
            report["probes"].append({"name": name, "method": "Real pixels; explicitly changed analysis ROI, unchanged candidate thresholds", "result": frame.result})
            cv2.imwrite(str(directory/("probe_"+name+".png")), cv2.cvtColor(draw_lane_overlay(image, frame, True), cv2.COLOR_RGB2BGR))
(directory/"recorded_results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
print(json.dumps([{k: frame[k] for k in ("camera", "source", "frame", "state", "quality", "width_px", "offset_px")}
                  for frame in report["frames"]], indent=2))
