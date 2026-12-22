#!/usr/bin/env python3
"""Generate per-camera ground-plane homographies from captured ROS and URDF data.

No lane observations enter the fit: four metric road points are projected through
the pinhole / documented Gazebo lens, then mapped to an isotropic ground grid.
"""
import datetime
import json
import pathlib
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from tf.transformations import quaternion_matrix

root = pathlib.Path(__file__).resolve().parents[1]
directory = root / "evidence/perspective"
captured = json.loads((directory/"camera_parameters.json").read_text())
description = ET.fromstring((directory/"robot_description.xml").read_text())
configuration = {"version": 1, "calibration_id": "autorace-ground-v1",
                 "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "cameras": {}}
for key, data in captured["cameras"].items():
    # The same number of pixels per metre along both road axes. Nose is up.
    near, far, half_width = (.12, .72, .4) if key == "line" else (.22, .97, .5)
    size = (640, 480)
    ppm = (size[0]-1)/(2*half_width)
    # Make (height-1)/(far-near) exactly equal to ppm, without stretching.
    far = near+(size[1]-1)/ppm
    ground = np.array([[far, half_width, 0], [far, -half_width, 0],
                       [near, -half_width, 0], [near, half_width, 0]], float)
    rotation = quaternion_matrix(data["tf"]["quaternion"])[:3, :3]
    translation = np.array(data["tf"]["translation"])
    optical = (rotation.T @ (ground-translation).T).T
    if key == "line":
        intrinsic = np.array(data["K"]).reshape(3, 3)
        rays = (intrinsic @ optical.T).T
        source = rays[:, :2]/rays[:, 2:]
        method = "pinhole_K_TF_ground_plane"
        sensor = description.find(".//sensor[@name='camera_line']/camera")
        optics = {"K": data["K"], "D": data["D"], "horizontal_fov_rad": float(sensor.findtext("horizontal_fov"))}
        limits = ["Flat road z=0 in base_footprint; fixed mounting; body pitch/roll not compensated.",
                  "Vertical objects are not on the calibration plane and will be distorted."]
    else:
        # Gazebo custom lens: r=c1*f*tan(theta/c2+c3), scale_to_hfov=true.
        # c1*f cancels after normalising r at theta=hfov/2. No undistortion.
        xy = optical[:, :2]
        radius = np.linalg.norm(xy, axis=1)
        theta = np.arctan2(radius, optical[:, 2])
        sensor = description.find(".//sensor[@type='wideanglecamera']/camera")
        lens = sensor.find("lens")
        hfov = float(sensor.findtext("horizontal_fov"))
        c2 = float(lens.findtext("custom_function/c2"))
        c3 = float(lens.findtext("custom_function/c3", "0"))
        if lens.findtext("custom_function/fun") != "tan" or lens.findtext("scale_to_hfov") != "true" or c3 != 0:
            raise ValueError("Unsupported lens model: recalibration code must be reviewed")
        pixel_radius = (data["width"]/2)*np.tan(theta/c2)/np.tan(hfov/(2*c2))
        source = np.array([data["width"]/2, data["height"]/2])+xy/radius[:, None]*pixel_radius[:, None]
        method = "local_ground_patch_Gazebo_custom_lens_TF"
        optics = {"reported_K_not_used": data["K"], "reported_D": data["D"],
                  "horizontal_fov_rad": hfov, "type": "custom", "c1": float(lens.findtext("custom_function/c1")),
                  "c2": c2, "c3_default": c3, "f": float(lens.findtext("custom_function/f")), "fun": "tan", "scale_to_hfov": True}
        limits = ["Approximate local BEV: nonlinear wide-angle projection cannot be inverted by one homography.",
                  "Reported pinhole K has negative focal length and is NOT used; frame camera_link is absent from TF.",
                  "TF camera_optical_frame is the URDF optical frame of camera_frame; slight rounded RPY error retained.",
                  "No radial/spherical correction; no guarantee of global metric accuracy or straight edges.",
                  "Only the selected flat road patch is used; vertical objects are distorted."]
    target = np.array([[0, 0], [size[0]-1, 0], [size[0]-1, size[1]-1], [0, size[1]-1]], np.float32)
    matrix = cv2.getPerspectiveTransform(source.astype(np.float32), target)
    entry = {"topic": data["topic"], "source_size": [data["width"], data["height"]],
             "method": method, "source_points": source.tolist(), "target_points": target.tolist(),
             "homography": matrix.tolist(), "output_size": list(size), "pixels_per_metre": ppm,
             "ground_points_base_footprint_m": ground.tolist(), "ground_plane_z_m": 0,
             "ground_bounds_m": {"near": near, "far": far, "left": half_width, "right": -half_width},
             "tf": data["tf"], "camera_info": data, "optics": optics, "limitations": limits,
             "approximate": key == "front", "valid_source_polygon": source.tolist()}
    entry["calibration_rationale"] = "Four metric corners projected through captured TF and camera model; no lane pixels used to fit H."
    entry["output_axes"] = "u=ppm*(left-y), v=ppm*(far-x); uniform metric grid; front only approximate"
    configuration["cameras"][key] = entry
    rgb = cv2.imread(str(directory/(key+"_raw_0.png")))
    output = cv2.warpPerspective(rgb, matrix, size, borderMode=cv2.BORDER_CONSTANT, borderValue=(50, 25, 45))
    cv2.imwrite(str(directory/(key+"_calibration_preview.png")), output)
(root/"config/camera_perspective.json").write_text(json.dumps(configuration, indent=2)+"\n")
print(json.dumps({key: {name: value[name] for name in ("source_points", "homography", "ground_bounds_m")}
                  for key, value in configuration["cameras"].items()}, indent=2))
