#!/usr/bin/env python3
"""Expand the local overlay, with optional simulation sensor settings."""
import argparse
import pathlib
import sys
import xacro

parser = argparse.ArgumentParser()
parser.add_argument("--odometry-source", choices=("encoder", "world"), default="encoder")
parser.add_argument("--scan-rate-hz", type=int, help="Override the simulated LDS update rate")
parser.add_argument("--imu-rate-hz", type=int, help="Override the simulated IMU update rate")
parser.add_argument("--front-env-texture-size", type=int, choices=(128, 256, 512, 1024),
                    help="Override the wide-angle camera's internal cubemap resolution")
args = parser.parse_args()
if args.scan_rate_hz is not None and args.scan_rate_hz <= 0:
    parser.error("--scan-rate-hz must be positive")
if args.imu_rate_hz is not None and args.imu_rate_hz < 0:
    parser.error("--imu-rate-hz must be nonnegative")
path = pathlib.Path(__file__).resolve().parent.parent / "models/turtlebot3_stage1.urdf.xacro"
document = xacro.process_file(str(path))
plugins = [p for p in document.getElementsByTagName("plugin")
           if p.getAttribute("filename") == "libgazebo_ros_diff_drive.so"]
if len(plugins) != 1:
    raise RuntimeError("Expected exactly one original differential drive plugin")
elements = plugins[0].getElementsByTagName("odometrySource")
if len(elements) != 1:
    raise RuntimeError("Expected one odometrySource setting")
elements[0].firstChild.nodeValue = args.odometry_source
if args.imu_rate_hz is not None:
    imus = [p for p in document.getElementsByTagName("plugin")
            if p.getAttribute("filename") == "libgazebo_ros_imu.so"]
    if len(imus) != 1 or len(imus[0].getElementsByTagName("updateRate")) != 1:
        raise RuntimeError("Expected one IMU plugin with a single updateRate")
    imus[0].getElementsByTagName("updateRate")[0].firstChild.nodeValue = str(args.imu_rate_hz)
if args.scan_rate_hz is not None:
    lasers = [sensor for sensor in document.getElementsByTagName("sensor")
              if sensor.getAttribute("name") == "lds_lfcd_sensor" and sensor.getAttribute("type") == "ray"]
    if len(lasers) != 1 or len(lasers[0].getElementsByTagName("update_rate")) != 1:
        raise RuntimeError("Expected one LDS sensor with a single update_rate")
    lasers[0].getElementsByTagName("update_rate")[0].firstChild.nodeValue = str(args.scan_rate_hz)
if args.front_env_texture_size is not None:
    textures = document.getElementsByTagName("env_texture_size")
    if len(textures) != 1:
        raise RuntimeError("Expected one wide-angle environment texture size")
    textures[0].firstChild.nodeValue = str(args.front_env_texture_size)
sys.stdout.write(document.toxml())
