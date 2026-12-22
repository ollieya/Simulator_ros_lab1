"""Metric camera cross-checks against a surveyed road, for replay only."""
import math

import cv2
import numpy as np


def quaternion_matrix(quaternion):
    x, y, z, w = quaternion
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


class Course:
    """Piecewise line/arc/line surveying reference. Never supplied to the robot."""
    def __init__(self, survey):
        self.centres = np.array(survey["fitted_circle_centers_m"])
        self.radii = np.array(survey["radii_m"])
        self.radius = float(self.radii.mean())
        self.yaw = math.pi+survey["world_yaw_rad"]
        self.length = self.radius*math.pi/2
        self.entry = self.points(np.array([0.]))[0].mean(axis=0)

    def tangents(self, s):
        return self.yaw + np.clip(s, 0, self.length)/self.radius

    def points(self, s):
        s = np.asarray(s)
        angle = self.tangents(s)
        radial = np.column_stack((np.sin(angle), -np.cos(angle)))
        tangent = np.column_stack((np.cos(angle), np.sin(angle)))
        straight = s-np.clip(s, 0, self.length)
        return (self.centres[None, :] + radial[:, None]*self.radii[None, :, None] +
                straight[:, None, None]*tangent[:, None])

    def local(self, poses):
        x, y, yaw = np.asarray(poses).T
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        xy = (np.column_stack((x, y))-self.entry) @ [[c, -s], [s, c]]
        return np.column_stack((xy, yaw-self.yaw))

    def nominal_poses(self, distances):
        xy = self.points(distances).mean(axis=1)
        return self.local(np.column_stack((xy, self.tangents(distances))))


def project(points, sensor, metadata, lens, ppm, reference_x, far):
    """Map ground points to raw pinhole, line BEV, or custom tan lens pixels."""
    if sensor == "line_bev":
        uv = np.stack((reference_x-ppm*points[..., 1], ppm*(far-points[..., 0])), axis=-1)
        return uv, np.ones(points.shape[:-1], bool)
    camera = "line" if sensor == "line_raw" else "front"
    tf = metadata["camera_tf"][camera]
    xy0 = np.concatenate((points, np.zeros((*points.shape[:-1], 1))), axis=-1)
    ray = (xy0-np.asarray(tf["translation"])) @ quaternion_matrix(tf["quaternion"])
    depth = ray[..., 2]
    if sensor == "line_raw":
        K = metadata["camera_info"]["line"]["K"]
        scale = np.where(depth > 0, depth, 1.)
        uv = ray[..., :2]/scale[..., None]*[K[0], K[4]] + [K[2], K[5]]
        return uv, depth > .02
    transverse = np.linalg.norm(ray[..., :2], axis=-1)
    distance = np.linalg.norm(ray, axis=-1)
    theta = np.arctan2(transverse, depth)
    coefficient = lens["source_size"][0]/(2*math.tan(lens["horizontal_fov_rad"]/(2*lens["c2"])))
    px = coefficient*np.tan(theta/lens["c2"])
    direction = ray[..., :2]/np.maximum(1e-9, transverse[..., None])
    uv = direction*px[..., None]+lens["centre_px"]
    # Grazing rays and the rear-looking periphery give poor metric leverage.
    valid = (depth > 0) & (distance >= .10) & (distance <= .75)
    return uv, valid


OFFSETS = np.linspace(-.046, .046, 93)


def sample_stripes(uv, allowed, masks, valid):
    """Find one isolated real paint run around each surveyed transect."""
    height, width = valid.shape
    rounded = np.rint(uv).astype(int)
    x, y = np.moveaxis(rounded, -1, 0)
    inside = allowed & (x >= 1) & (x < width-1) & (y >= 1) & (y < height-1)
    x, y = x.clip(0, width-1), y.clip(0, height-1)
    available = inside & valid[y, x]
    offsets = np.full(available.shape[:-1], np.nan)
    thickness = offsets.copy()
    for side, color in enumerate(("yellow", "white")):
        hits = (masks[color][y[:, side], x[:, side]] != 0) & available[:, side]
        for i, row in enumerate(hits):
            edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
            matches = []
            for start, stop in zip(edges[::2], edges[1::2]):
                if (not 0 < start < stop < len(row) or not 5 <= stop-start <= 32 or
                        not available[i, side, start-1:stop+1].all() or
                        np.array_equal(rounded[i, side, start], rounded[i, side, stop-1])):
                    continue
                centre = (OFFSETS[start]+OFFSETS[stop-1])/2
                if abs(centre) <= .03:
                    matches.append((centre, (stop-start)*.001))
            if len(matches) == 1:
                offsets[i, side], thickness[i, side] = matches[0]
    return offsets, thickness


def mask_overlay(rgb, uv, allowed, measured):
    overlay = rgb.copy()
    middle = len(OFFSETS)//2
    for points, flags, seen in zip(uv[:, :, middle], allowed[:, :, middle], measured):
        for side, ((x, y), on_sensor, confirmed) in enumerate(zip(points, flags, seen)):
            if on_sensor and 2 <= x < rgb.shape[1]-2 and 2 <= y < rgb.shape[0]-2:
                colour = ((255, 213, 48) if side == 0 else (72, 195, 244)) if confirmed else (239, 88, 111)
                cv2.circle(overlay, (int(round(x)), int(round(y))), 3 if confirmed else 2, colour, 1, cv2.LINE_AA)
    return overlay
