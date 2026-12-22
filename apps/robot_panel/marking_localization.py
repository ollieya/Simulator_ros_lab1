"""Metric observations of paint in the calibrated upper-camera ground view."""
import math

import cv2
import numpy as np


def ground_pixels(mask, camera):
    rows, columns = np.nonzero(mask)
    return rows, camera.far_m-rows/camera.ppm, (camera.reference_x-columns)/camera.ppm


def teaching_marking_pose(rgb, valid, camera, predicted, solid_x, crossing_y=None):
    """Observe cross-track and heading, plus along-track at a parking stripe."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    yellow = cv2.inRange(hsv, (18, 100, 100), (40, 255, 255)) != 0
    rows, forward, left = ground_pixels(yellow & valid, camera)
    px, py, yaw = predicted
    world_x = px+math.cos(yaw)*forward-math.sin(yaw)*left
    keep = (forward >= .18) & (forward <= .58) & (abs(world_x-solid_x) <= .11)
    forward, left = forward[keep], left[keep]
    _, starts, counts = np.unique(rows[keep], return_index=True, return_counts=True)
    high, low = left[starts], left[starts+counts-1]
    widths = high-low
    usable = (counts >= 3) & (widths <= .024) & (counts >= .8*(1+widths*camera.ppm))
    forward = forward[starts[usable]]
    if len(forward) < .24*camera.ppm:
        return None
    left = (high[usable]+low[usable])/2
    if np.ptp(forward) < .26 or np.max(np.abs(np.diff(forward))) > .025:
        return None
    slope, intercept = np.polyfit(forward, left, 1)
    rms = np.sqrt(np.mean((left-(slope*forward+intercept))**2))
    heading = math.pi/2-math.atan(slope)
    x = solid_x+math.sin(heading)*intercept
    if rms > .006 or abs(x-px) > .09 or abs(heading-yaw) > math.radians(15):
        return None
    if crossing_y is None:
        return (x, py, heading)

    white = cv2.inRange(hsv, (0, 0, 165), (179, 65, 255)) != 0
    _, forward, left = ground_pixels(white & valid, camera)
    world_x = x+math.cos(heading)*forward-math.sin(heading)*left
    along = math.sin(heading)*forward+math.cos(heading)*left
    # Sample inside the parking side, beyond the broken lane boundary x=1.04.
    keep = (world_x >= 1.08) & (world_x <= 1.24) & (abs(py+along-crossing_y) <= .11)
    if not np.any(keep):
        return None
    offsets = along[keep]
    lateral = world_x[keep]
    bins = np.arange(crossing_y-py-.11, crossing_y-py+.12, .004)
    counts, edges = np.histogram(offsets, bins)
    index = int(np.argmax(counts))
    centre = (edges[index]+edges[index+1])/2
    stripe = abs(offsets-centre) <= .010
    occupied = len(np.unique(np.floor(lateral[stripe]/.004)))
    if occupied < 20 or np.count_nonzero(abs(offsets-centre) <= .025) > 1.35*np.count_nonzero(stripe):
        return None
    return (x, crossing_y-float(np.median(offsets[stripe])), heading)
