"""Roll up delivered live results and independently verify local stripe identities."""
from collections import Counter
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate_curve_calibration import Course, SURVEY, reference_in_robot, signed_distance
from profile_curve_optimization import ARCHIVE, OUT, load, stats


def main():
    comparison = load(OUT/"comparison.json")
    live_path = OUT/"live/timing.json"
    retest_path = OUT/"live-timed/timing.json"
    if retest_path.exists() and load(retest_path)["success"]:
        live_path = retest_path
    live = load(live_path)
    observed = [row for row in live["observations"] if row["phase"] == "observer"]
    fields = ("front_ms", "fusion_ms", "worker_ms", "front_ready_age_ms", "delivery_ms",
              "front_ready_ros_age_ms", "front_display_ros_age_ms",
              "front_decision_age_ms", "line_decision_age_ms", "stamp_skew_ms")
    stages = {key for row in observed for key in row["stages"]}
    timing = {key: stats([row[key] for row in observed if row.get(key) is not None]) for key in fields}
    timing.update({key: stats([row["stages"][key] for row in observed if key in row["stages"]]) for key in sorted(stages)})
    timing["qt_plot_paint_ms"] = stats(live["qt_curve_paint_ms"])

    course = Course(load(SURVEY))
    reference = {}
    identities = Counter()
    errors = []
    for row in load(OUT/"new-observations.json"):
        name = row["case"]
        if name not in reference:
            reference[name] = reference_in_robot(load(OUT/"stations"/name/"stationary.json"), course)
        stripes = reference[name]
        for side, points in row["fusion"].get("local_lower_support_m", {}).items():
            index = 0 if side == "left_m" else 1
            xy = np.asarray(points)
            same, segment, _ = signed_distance(xy, stripes[:, index])
            other = np.abs(signed_distance(xy, stripes[:, 1-index])[0])
            interior = (segment > 0) & (segment < len(stripes)-2)
            same, other = np.abs(same[interior]), other[interior]
            errors.extend(same*1000)
            identities["outside_survey_points"] += int((~interior).sum())
            if len(same) < 3:
                identities["insufficient_survey_overlap"] += 1
            elif (same < other).all() and (same <= .025).all():
                identities["same_stripe"] += 1
            else:
                identities["unconfirmed"] += 1

    history_reasons = Counter()
    archive = load(ARCHIVE/"detections.json")
    for row in archive:
        raw = load(ARCHIVE/"stations"/row["case"]["name"]/"stationary.json")
        stamps = [p[0] for p in raw["own_odometry"]["poses"]]
        lowers = raw["cameras"]["line"]["samples"]
        for frame in row["frames"]:
            if frame["fusion"]["reason"] != "odometry does not bracket both exposures":
                continue
            front = frame["front"]["stamp_ns"]
            lower = min(lowers, key=lambda l: abs(l["stamp_ns"]-front))["stamp_ns"]
            if not stamps:
                history_reasons["no poses"] += 1
            elif min(front, lower) < stamps[0]:
                history_reasons["exposure precedes first saved pose"] += 1
            elif max(front, lower) > stamps[-1]:
                history_reasons["exposure after last saved pose"] += 1
            else:
                history_reasons["bracket exceeds 90 ms"] += 1

    source_intervals = {}
    for camera in ("front", "line"):
        source = [r["stamp_ns"] for r in live["image_samples"] if r["camera"] == camera]
        source_intervals[camera] = stats([delta/1e6 for delta in np.diff(source) if delta > 0])
    summary = dict(success=live["success"], nonzero_commands=live["nonzero_commands"], displayed=len(observed),
                   source=str(live_path.relative_to(OUT)),
                   timing_ms=timing, source_stamp_interval_ros_ms=source_intervals, workloads=live["timings"],
                   stop=live["stop"], local_identity=dict(identities), local_stripe_abs_error_mm=stats(errors),
                   archived_odometry_failures=dict(history_reasons), full_route_ready=False, motion_authorized=False,
                   actual_dynamic_residual_mm=None, permitted_unobserved_travel_m=0.0)
    (OUT/"measurements.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    archived = comparison["archived"]
    before, after = (archived["timing"][key] for key in ("old_ms", "new_ms"))
    x = np.arange(3)
    for index, (label, values) in enumerate((("Frozen", before), ("Optimized", after))):
        axes[0].bar(x+(index-.5)*.35, [values[k] for k in ("median", "p95", "maximum")], .35, label=label)
    axes[0].set(xticks=x, xticklabels=("Median", "P95", "Maximum"), title="Same 312 archived frames", ylabel="Detector time, ms")
    axes[0].legend()
    if observed:
        start = observed[0]["t"]
        for key, label in (("front_ms", "Front compute"), ("front_ready_age_ms", "Arrival → result"),
                           ("front_decision_age_ms", "Arrival → GUI sample")):
            rows = [row for row in observed if row[key] is not None]
            axes[1].plot([row["t"]-start for row in rows], [row[key] for row in rows], ".-", label=label)
    axes[1].axhline(100, color="firebrick", linestyle="--", label="100 ms research target")
    axes[1].set(title="Loaded Qt panel", xlabel="Wall time, s", ylabel="Time, ms")
    axes[1].legend(fontsize=8)
    stations = comparison["new"]["stations"]
    for index, (label, key) in enumerate((("Legacy", "baseline"), ("Local support", "agreed"))):
        axes[2].bar(np.arange(len(stations))+(index-.5)*.35, [row[key] for row in stations.values()], .35, label=label)
    axes[2].set(xticks=np.arange(len(stations)), xticklabels=tuple(stations), title="New stationary recordings", ylabel="Agreed frames out of 16")
    axes[2].tick_params(axis="x", labelrotation=30)
    axes[2].legend()
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
    fig.savefig(OUT/"optimization.png", dpi=140)


if __name__ == "__main__":
    main()
