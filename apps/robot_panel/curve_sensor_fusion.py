"""Read-only reconciliation of existing camera observations and wheel poses."""
import bisect
import math
import time

import numpy as np


SIDES = ("left_m", "right_m")


def lower_observation(lane, *, ppm, far, reference_x, stamp_ns, arrived, epoch, tf_ok):
    """Use measured line-camera samples. Only an accepted legacy pair supplies its centre."""
    result = dict(stamp_ns=stamp_ns, arrived=arrived, epoch=epoch, source="line", state="unreliable",
                  reason=lane.get("reason", ""), tf_ok=tf_ok)

    def metres(points):
        return [[far-y/ppm, (reference_x-x)/ppm] for x, y in points]

    if not tf_ok:
        return result
    for key, side in zip(SIDES, ("left", "right")):
        boundary = lane.get(side, {})
        if boundary.get("state") == "detected":
            result[key] = metres(boundary.get("points", []))
    if lane.get("state") == "detected" and lane.get("quality", 0) >= .65:
        centers = list(reversed(metres(lane.get("center_points", []))))
        if len(centers) >= 5:
            delta = np.diff(centers, axis=0)
            directions = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
            length = np.linalg.norm(delta, axis=1).sum()
            result.update(state="paired", center_m=centers, quality=lane["quality"],
                          observed_length_m=float(length), heading_rad=float(directions[0]),
                          curvature_m_inv=float((directions[-1]-directions[0])/max(length, .001)),
                          uncertainty={"certified_bound_m": None})
    elif any(result.get(key) for key in SIDES):
        result["state"] = "partial"
    return result


def pose_at(history, stamp, gap_ns=90000000):
    """Interpolate an already integrated wheel pose. Never extrapolate or integrate."""
    stamps = [item[0] for item in history]
    index = bisect.bisect_left(stamps, stamp)
    if index < len(history) and stamps[index] == stamp:
        return tuple(history[index][1])
    if not 0 < index < len(history) or not 0 < stamps[index]-stamps[index-1] <= gap_ns:
        return None
    fraction = (stamp-stamps[index-1])/(stamps[index]-stamps[index-1])
    a, b = history[index-1][1], history[index][1]
    delta = math.atan2(math.sin(b[2]-a[2]), math.cos(b[2]-a[2]))
    return (a[0]+fraction*(b[0]-a[0]), a[1]+fraction*(b[1]-a[1]), a[2]+fraction*delta)


def _rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s], [-s, c]])


def _relocate(observation, old, new):
    result = dict(observation)
    for key in (*SIDES, "center_m"):
        if observation.get(key):
            points = np.asarray(observation[key])
            result[key] = ((points @ _rotation(old[2]) + np.asarray(old[:2])-new[:2])
                           @ _rotation(-new[2])).tolist()
    if "heading_rad" in observation:
        result["heading_rad"] = observation["heading_rad"]+old[2]-new[2]
    return result


def _agreement(a, b):
    """Measure cross-track discrepancy only inside the other polyline's support."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 3 or len(b) < 3:
        return None
    delta = np.diff(b, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    keep = (lengths >= .0001) & (lengths <= .06)
    if not keep.any():
        return None
    residual = a[:, None]-b[:-1][None, keep]
    steps = delta[keep]
    factors = np.sum(residual*steps, axis=-1)/(lengths[keep]**2)
    supported = (factors >= 0) & (factors <= 1)
    distances = np.linalg.norm(residual-factors[..., None]*steps, axis=-1)
    nearest = np.where(supported, distances, np.inf).min(axis=1)
    matched = np.flatnonzero(np.isfinite(nearest))
    if len(matched) < 3 or np.linalg.norm(a[matched[0]]-a[matched[-1]]) < .035:
        return None
    return float(np.percentile(nearest[matched], 90))


def local_stripe(points, mask, valid, ppm, far, reference_x):
    """Check the same colored stripe over consecutive lower-camera sections."""
    if len(points) < 3:
        return []
    points = np.asarray(points)
    tangent = np.gradient(points, axis=0)
    lengths = np.linalg.norm(tangent, axis=1)
    normals = np.column_stack((-tangent[:, 1], tangent[:, 0]))/np.maximum(lengths[:, None], 1e-6)
    offsets = np.linspace(-.044, .044, 45)
    rays = points[:, None]+normals[:, None]*offsets[None, :, None]
    u = np.rint(reference_x-ppm*rays[..., 1]).astype(int)
    v = np.rint(ppm*(far-rays[..., 0])).astype(int)
    height, width = mask.shape
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v = u.clip(0, width-1), v.clip(0, height-1)
    inside &= valid[v, u]
    segments = [[]]
    for i, (seen, supported) in enumerate(zip(mask[v, u] != 0, inside)):
        edges = np.flatnonzero(np.diff(np.r_[False, seen & supported, False]))
        runs = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b-a >= 3]
        if len(runs) == 1:
            a, b = runs[0]
            offset = (offsets[a]+offsets[b-1])/2
            if (lengths[i] > 1e-6 and 5 <= b-a <= 18 and 0 < a < b < len(offsets) and
                    supported[a-1] and supported[b] and abs(offset) <= .018):
                match = points[i]+normals[i]*offset
                if segments[-1]:
                    delta = match-segments[-1][-1]
                    expected = points[i]-points[i-1]
                    if (np.linalg.norm(expected) > .06 or
                            delta@expected < .94*np.linalg.norm(delta)*np.linalg.norm(expected)):
                        segments.append([])
                segments[-1].append(match)
                continue
        if segments[-1]:
            segments.append([])
    best = max(segments, key=len)
    return np.asarray(best).tolist() if len(best) >= 3 and np.linalg.norm(best[-1]-best[0]) >= .052 else []


class CurveFusion:
    """Consume fresh pairs once. The result is always diagnostic-only."""
    def __init__(self):
        self.last = None

    def update(self, front, lower, encoder, history, *, now, clock_ns, epoch, prefer_lower=False, lower_paint=None):
        started = time.perf_counter()
        meta = dict(epoch=epoch, front_age_s=None, line_age_s=None, stamp_skew_ms=None,
                    center_m=[], motion_authorized=False, certified_bound_m=None, diagnostic_status=None)

        if (front and front.get("state") == "paired" and front.get("tf_ok", True) and
                front.get("epoch") == epoch and clock_ns is not None and
                0 <= now-front["arrived"] <= .6 and 0 <= clock_ns-front["stamp_ns"] <= 600000000):
            meta["diagnostic_status"] = "FRONT_ONLY_VALID"

        def result(state, reason, **fields):
            return dict(meta, state=state, reason=reason, fusion_ms=(time.perf_counter()-started)*1000, **fields)

        if front is None or lower is None or clock_ns is None:
            return result("unavailable", "camera or clock unavailable")
        for source, data in (("front", front), ("line", lower)):
            stamp, arrived = data.get("stamp_ns"), data.get("arrived")
            if arrived is not None:
                meta[source+"_age_s"] = now-arrived
            if data.get("tf_ok", True) is not True:
                return result("unavailable", source+" TF/calibration unavailable")
            if data.get("epoch") != epoch:
                return result("unavailable", "different clock epochs")
            if (stamp is None or arrived is None or not 0 <= now-arrived <= .6 or
                    not 0 <= clock_ns-stamp <= 600000000):
                return result("unavailable", source+" stale or unsynchronized")
        if (encoder.get("state") != "active" or encoder.get("age_s") is None or
                not 0 <= encoder["age_s"] <= .6 or encoder.get("epoch") != epoch):
            return result("unavailable", "own odometry unavailable")
        a, b = front["stamp_ns"], lower["stamp_ns"]
        meta.update(stamp_skew_ms=abs(a-b)/1e6, stamp_ns=max(a, b))
        if abs(a-b) > 120000000:
            return result("unavailable", "camera skew exceeds diagnostic window")
        revision = encoder.get("revision")
        if self.last and self.last[:2] == (epoch, revision) and (a <= self.last[2] or b <= self.last[3]):
            return result("unavailable", "old or repeated source frame")
        local_front = front
        pose_a = pose_b = None
        if a != b:
            if encoder.get("history_revision") != revision:
                return result("unavailable", "odometry revision mismatch")
            pose_a, pose_b = pose_at(history, a), pose_at(history, b)
            if pose_a is None or pose_b is None:
                return result("unavailable", "odometry does not bracket both exposures")
            if (math.dist(pose_a[:2], pose_b[:2]) > .025 or
                    abs(math.atan2(math.sin(pose_a[2]-pose_b[2]), math.cos(pose_a[2]-pose_b[2]))) > .12):
                return result("unavailable", "transfer exceeds short pose window")
            if a < b:
                front = _relocate(front, pose_a, pose_b)
                local_front = front
            else:
                local_front = _relocate(front, pose_a, pose_b)
                lower = _relocate(lower, pose_b, pose_a)
        self.last = (epoch, revision, a, b)
        discrepancies = {}
        for side in SIDES:
            p, q = front.get(side, []), lower.get(side, [])
            left = _agreement(p, q)
            right = _agreement(q, p)
            supported = [d for d in (left, right) if d is not None]
            if supported:
                discrepancies[side] = max(supported)
        if any(d > .023 for d in discrepancies.values()):
            meta["diagnostic_status"] = None
            return result("conflict", "camera boundaries disagree", discrepancy_m=discrepancies)
        local = {}
        local_history = (a != b or (encoder.get("history_revision") == revision and pose_at(history, b) is not None))
        if not discrepancies and lower_paint is not None and local_history and front.get("state") == "paired":
            masks, valid, ppm, far, reference_x = lower_paint
            for side, color in zip(SIDES, ("yellow", "white")):
                stripe = local_stripe(local_front.get(side, []), masks[color], valid, ppm, far, reference_x)
                if stripe:
                    local[side] = stripe
            if a > b:
                local = _relocate(local, pose_b, pose_a)
            for side, points in local.items():
                error = _agreement(np.asarray(points), front[side])
                if error is not None and error <= .018:
                    discrepancies[side] = error
            local = {side: points for side, points in local.items() if side in discrepancies}
        paired = [o for o in (lower, front) if o.get("state") == "paired" and o.get("center_m")]
        if not paired:
            return result("unreliable", "neither camera has a measured pair", discrepancy_m=discrepancies)
        if not discrepancies:
            return result("unreliable", "no common boundary support", discrepancy_m=discrepancies)
        primary = front if local else (paired[0] if prefer_lower else paired[-1])
        meta["center_m"] = primary["center_m"]
        meta["diagnostic_status"] = "CROSS_CAMERA_OBSERVED"
        return result("observed", "one measured pair with cross-camera agreement",
                      primary=primary["source"], left_m=primary.get("left_m", []), right_m=primary.get("right_m", []),
                      observed_length_m=primary["observed_length_m"], heading_rad=primary["heading_rad"],
                      curvature_m_inv=primary["curvature_m_inv"], quality=primary["quality"],
                      discrepancy_m=discrepancies, local_lower_support_m=local)
