#!/usr/bin/env python3
"""Offline calibration evaluation ONLY, not a perception or driving node.

Colour masks measure the two visible boundaries inside an explicitly recorded
straight-road ROI. The same ground ROI is inverse-projected into the original.
No measured boundary points are used to fit or tune the homography.
"""
import json
import pathlib

import cv2
import numpy as np

from robot_panel.perspective_correction import PerspectiveCalibrations, mark_unavailable

root = pathlib.Path(__file__).resolve().parents[1]
directory = root/"evidence/perspective"
store = PerspectiveCalibrations()
report = {"method": "Offline HSV masks and per-row centres; linear x(y) least squares on recorded straight patch.",
          "roi_rationale": "Exclude the actual far road bend, vertical objects and adjacent lane; same ground ROI before/after.",
          "motion": "none; five distinct ROS timestamps at the same stationary pose; temporal validation only",
          "cameras": {}}


def measurements(rgb, roi):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    masks = {"yellow": cv2.inRange(hsv, (18, 100, 100), (40, 255, 255)),
             "white": cv2.inRange(hsv, (0, 0, 160), (179, 60, 255))}
    centres, fits = {}, {}
    for name, mask in masks.items():
        points = []
        for row in range(rgb.shape[0]):
            columns = np.flatnonzero((mask[row] > 0) & roi[row])
            columns = columns[columns < rgb.shape[1]/2] if name == "yellow" else columns[columns >= rgb.shape[1]/2]
            if not len(columns):
                continue
            # Nearest contiguous coloured run to lane centre avoids adjacent lanes.
            runs = np.split(columns, np.flatnonzero(np.diff(columns) > 1)+1)
            run = runs[-1] if name == "yellow" else runs[0]
            points.append((float(np.median(run)), row))
        points = np.asarray(points, float)
        if len(points) < 6:
            raise RuntimeError("Insufficient real boundary rows: "+name)
        slope, intercept = np.polyfit(points[:, 1], points[:, 0], 1)
        residual = points[:, 0]-(slope*points[:, 1]+intercept)
        fits[name] = {"angle_from_vertical_deg": float(np.degrees(np.arctan(slope))),
                      "slope_x_per_y": float(slope), "intercept_x": float(intercept),
                      "rows": len(points), "row_range": [int(points[:, 1].min()), int(points[:, 1].max())],
                      "fit_rms_px": float(np.sqrt(np.mean(residual**2)))}
        centres[name] = dict((int(y), float(x)) for x, y in points)
    common = sorted(set(centres["yellow"]) & set(centres["white"]))
    widths = np.array([centres["white"][y]-centres["yellow"][y] for y in common])
    if len(widths) < 6:
        raise RuntimeError("Insufficient rows shared by both boundaries")
    return {"boundaries": fits, "direction_difference_deg": abs(
        fits["yellow"]["angle_from_vertical_deg"]-fits["white"]["angle_from_vertical_deg"]),
        "width": {"rows": len(widths), "mean_px": float(widths.mean()),
                  "min_px": float(widths.min()), "max_px": float(widths.max()),
                  "range_percent": float(100*np.ptp(widths)/widths.mean()),
                  "std_percent": float(100*widths.std()/widths.mean())}}


for key in ("front", "line"):
    calibration = store.get(key)
    x0, x1, y0, y1 = (150, 480, 220, 450) if key == "front" else (150, 490, 60, 430)
    target_roi = np.zeros((480, 640), np.uint8)
    target_roi[y0:y1+1, x0:x1+1] = 255
    original_roi = cv2.warpPerspective(target_roi, np.linalg.inv(calibration.matrix), calibration.source_size,
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0
    frames = []
    for index in range(5):
        original = cv2.cvtColor(cv2.imread(str(directory/(key+"_raw_{}.png".format(index)))), cv2.COLOR_BGR2RGB)
        corrected, valid = calibration.warp(original)
        after_roi = (target_roi > 0) & valid
        frames.append({"index": index, "before": measurements(original, original_roi),
                       "after": measurements(corrected, after_roi), "valid_fraction": float(valid.mean())})
        output = mark_unavailable(corrected, valid)
        cv2.imwrite(str(directory/(key+"_corrected_{}.png".format(index))), cv2.cvtColor(output, cv2.COLOR_RGB2BGR))
        if index == 0:
            annotated_before, annotated_after = original.copy(), output.copy()
            contours, _ = cv2.findContours(original_roi.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(annotated_before, contours, -1, (0, 200, 255), 1)
            cv2.rectangle(annotated_after, (x0, y0), (x1, y1), (0, 200, 255), 1)
            cv2.imwrite(str(directory/(key+"_measurement_roi_before.png")), cv2.cvtColor(annotated_before, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(directory/(key+"_measurement_roi_after.png")), cv2.cvtColor(annotated_after, cv2.COLOR_RGB2BGR))
    report["cameras"][key] = {"calibration": calibration.identifier, "approximate": calibration.approximate,
        "measurement_roi_output_xyxy": [x0, y0, x1, y1], "frames": frames,
        "worst_direction_difference_after_deg": max(f["after"]["direction_difference_deg"] for f in frames)}
(directory/"quality.json").write_text(json.dumps(report, indent=2)+"\n")
print(json.dumps(report, indent=2))
