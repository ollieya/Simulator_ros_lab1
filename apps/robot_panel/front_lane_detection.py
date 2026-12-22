"""Experimental front-camera lane observations in base_footprint XY.

Ground projections are hypotheses for paint. Only supported, paired stripe
sections form the output. No map, evaluator pose or command interface.
"""
from dataclasses import dataclass
import math
import time

import cv2
import numpy as np

from .image_processing import validate_rgb
from .lane_detection import LaneConfig, color_masks
from .object_detection import ObjectConfig
from .perspective_correction import PerspectiveCalibrations


PPM = 400.
FAR = .65
REFERENCE = 156.
SIZE = (313, 243)
NORMAL_OFFSETS = np.linspace(-.205, .205, 165)
STEP = .028


def rotation_matrix(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1) > .002:
        raise ValueError("Invalid optical TF quaternion")
    x, y, z, w = q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


class FrontGroundProjection:
    """Calibrated custom/tan ray model; CameraInfo K is a contract, not a pinhole."""
    def __init__(self, info, optical_tf, calibration=None):
        calibration = calibration or PerspectiveCalibrations().get("front")
        calibration.check_info(info)
        expected = calibration.tf
        self.translation = np.asarray(optical_tf["translation"], dtype=float)
        q = optical_tf["quaternion"]
        self.rotation = rotation_matrix(q)
        if (optical_tf.get("frame") != expected["child"] or self.translation.shape != (3,) or
                not np.isfinite(self.translation).all() or
                np.linalg.norm(self.translation-expected["translation"]) > .0005 or
                not np.allclose(self.rotation, rotation_matrix(expected["quaternion"]), atol=.001)):
            raise ValueError("Front optical TF does not match the calibrated camera")
        lens = ObjectConfig.load().data["calibration"]
        self.size = tuple(lens["source_size"])
        self.centre = np.asarray(lens["centre_px"])
        self.c2 = lens["c2"]
        self.f = self.size[0]/(2*math.tan(lens["horizontal_fov_rad"]/(2*self.c2)))
        self.last_plane = self.last_maps = None

    @staticmethod
    def _plane(normal, height):
        normal = np.asarray(normal, dtype=float)
        if (normal.shape != (3,) or not np.isfinite(normal).all() or
                abs(np.linalg.norm(normal)-1) > .002 or normal[2] < .98 or
                not math.isfinite(height) or abs(height) > .025):
            raise ValueError("Unusable road plane")
        return normal

    def pixels_to_ground(self, uv, normal=(0., 0., 1.), height=0.):
        normal = self._plane(normal, height)
        pixels = np.asarray(uv, dtype=float)-self.centre
        r = np.linalg.norm(pixels, axis=-1)
        theta = self.c2*np.arctan(r/self.f)
        direction = pixels/np.maximum(r[..., None], 1e-12)*np.sin(theta)[..., None]
        rays = np.concatenate((direction, np.cos(theta)[..., None]), axis=-1) @ self.rotation.T
        denominator = rays @ normal
        distance = np.divide(height-self.translation@normal, denominator,
                             out=np.zeros_like(denominator), where=denominator < -.05)
        valid = (distance >= .10) & (distance <= .75) & (theta < math.pi/2)
        return self.translation+distance[..., None]*rays, valid

    def ground_to_pixels(self, xy, normal=(0., 0., 1.), height=0.):
        normal = self._plane(normal, height)
        xy = np.asarray(xy, dtype=float)
        z = (height-xy @ normal[:2])/normal[2]
        rays = (np.concatenate((xy, z[..., None]), axis=-1)-self.translation) @ self.rotation
        r = np.linalg.norm(rays[..., :2], axis=-1)
        theta = np.arctan2(r, rays[..., 2])
        distance = np.linalg.norm(rays, axis=-1)
        uv = self.centre + rays[..., :2]*(self.f*np.tan(theta/self.c2)/np.maximum(r, 1e-12))[..., None]
        valid = ((rays[..., 2] > 0) & (distance >= .10) & (distance <= .75) &
                 (uv[..., 0] >= 1) & (uv[..., 0] < self.size[0]-2) &
                 (uv[..., 1] >= 1) & (uv[..., 1] < self.size[1]-2))
        return uv, valid

    def maps(self, normal, height):
        key = (*normal, height)
        if key != self.last_plane:
            x, y = np.meshgrid(FAR-np.arange(SIZE[1])/PPM, (REFERENCE-np.arange(SIZE[0]))/PPM, indexing="ij")
            uv, valid = self.ground_to_pixels(np.stack((x, y), axis=-1), normal, height)
            self.last_maps = (uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32), valid)
            self.last_plane = key
        return self.last_maps


def _angle(delta):
    return math.atan2(delta[1], delta[0])


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def _runs(rows, supported):
    padded = np.pad(rows & supported, ((0, 0), (1, 1)))
    row, edge = np.nonzero(padded[:, 1:] != padded[:, :-1])
    row, start, stop = row[::2], edge[::2], edge[1::2]
    inside = (stop-start >= 3) & (stop-start <= 19) & (start > 0) & (stop < rows.shape[1])
    row, start, stop = row[inside], start[inside], stop[inside]
    # All interior samples belong to rows & supported. Check the two neighbors.
    keep = supported[row, start-1] & supported[row, stop]
    return row[keep], (NORMAL_OFFSETS[start[keep]]+NORMAL_OFFSETS[stop[keep]-1])/2


def _sample_sections(origins, headings, masks, valid):
    normals = np.column_stack((-np.sin(headings), np.cos(headings)))
    rays = origins[:, None, :] + normals[:, None, :]*NORMAL_OFFSETS[None, :, None]
    xx = np.rint(REFERENCE-PPM*rays[..., 1]).astype(int)
    yy = np.rint(PPM*(FAR-rays[..., 0])).astype(int)
    inside = (xx >= 0) & (xx < SIZE[0]) & (yy >= 0) & (yy < SIZE[1])
    xx, yy = xx.clip(0, SIZE[0]-1), yy.clip(0, SIZE[1]-1)
    supported = inside & valid[yy, xx]
    yellow, white = masks["yellow"][yy, xx] != 0, masks["white"][yy, xx] != 0
    left_rows, left = _runs(yellow, supported)
    right_rows, right = _runs(white, supported)
    candidates = {}
    for i, r in zip(right_rows, right):
        if r < -.048:
            candidates.setdefault(i, []).append(r)
    pairs = {}
    for i, l in zip(left_rows, left):
        if l > .048:
            for r in candidates.get(i, ()):
                if .214 <= l-r <= .291 and abs(l+r) <= .080:
                    pairs.setdefault(i, []).append((l, r))
    sections = [None]*len(origins)
    for i, found in pairs.items():
        if len(found) == 1:
            l, r = found[0]
            sections[i] = (origins[i]+l*normals[i], origins[i]+r*normals[i],
                           origins[i]+(l+r)/2*normals[i], l-r)
    return sections


def _seed_grid():
    seeds = []
    for s in (.105, .133, .161, .187):
        for k in (-4.5, -3., -1.5, 0., 1.5, 3., 4.5):
            x, y = (s, 0.) if k == 0 else (math.sin(k*s)/k, (1-math.cos(k*s))/k)
            for offset in (-.035, 0., .035):
                for yaw in (-.14, 0., .14):
                    c, sn = math.cos(yaw), math.sin(yaw)
                    seeds.append((x*c-y*sn, x*sn+y*c+offset, k*s+yaw))
    return np.asarray(seeds)


SEEDS = _seed_grid()


def _extend(previous, predicted, sections, angles):
    candidates = []
    for section, normal_heading in zip(sections, angles):
        if section is None:
            continue
        left, right, centre = (section[i]-previous[i] for i in range(3))
        step, dl, dr = (math.hypot(*vector) for vector in (centre, left, right))
        if not (.020 <= step <= .041 and .006 <= dl <= .069 and .006 <= dr <= .069):
            continue
        tangent = _angle(centre)
        gap = abs(_wrap(_angle(left)-_angle(right)))
        if (gap > .43 or abs(_wrap(tangent-predicted)) > .32 or
                abs(section[3]-previous[3]) > .023):
            continue
        cost = gap+.32*abs(_wrap(tangent-normal_heading))+4*abs(section[3]-.25)
        candidates.append((cost, section, tangent))
    return min(candidates, key=lambda item: item[0], default=None)


def _trace_many(seeds, masks, valid):
    active = [([section], angle, 0.) for section, angle in seeds]
    complete = []
    for _ in range(15):
        if not active:
            break
        predicted = np.asarray([heading+turn for _, heading, turn in active])
        angles = predicted[:, None]+[-.13, 0., .13]
        centres = np.asarray([sections[-1][2] for sections, _, _ in active])
        origins = centres[:, None]+STEP*np.stack((np.cos(angles), np.sin(angles)), axis=-1)
        proposals = _sample_sections(origins.reshape(-1, 2), angles.ravel(), masks, valid)
        continuing = []
        for i, (sections, heading, turn) in enumerate(active):
            result = _extend(sections[-1], predicted[i], proposals[3*i:3*i+3], angles[i])
            if result is None:
                complete.append(sections)
                continue
            _, section, tangent = result
            turn = max(-.16, min(.16, .65*_wrap(tangent-heading)+.35*turn))
            sections.append(section)
            continuing.append((sections, tangent, turn))
        active = continuing
    return complete+[sections for sections, _, _ in active]


def _describe(sections):
    centres = np.array([s[2] for s in sections])
    widths = np.array([s[3] for s in sections])
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(centres, axis=0), axis=1))]
    if len(sections) < 5 or distance[-1] < .105 or np.ptp(widths) > .056:
        return None
    near = distance <= .186
    x, y = np.polynomial.polynomial.polyfit(distance[near], centres[near], 2).T
    x_d, y_d = x[1]+2*x[2]*.06, y[1]+2*y[2]*.06
    curvature = (x_d*2*y[2]-y_d*2*x[2])/max(1e-6, (x_d*x_d+y_d*y_d)**1.5)
    fitted = np.column_stack((np.polynomial.polynomial.polyval(distance[near], x),
                              np.polynomial.polynomial.polyval(distance[near], y)))
    rms = float(np.sqrt(np.mean(np.sum((centres[near]-fitted)**2, axis=1))))
    if rms > .009 or abs(curvature) > 6.5:
        return None
    score = min(.36, distance[-1])-.55*np.std(widths)-2*rms-.30*centres[0, 0]-.22*abs(np.mean(widths)-.25)
    return dict(left_m=[s[0].tolist() for s in sections], right_m=[s[1].tolist() for s in sections],
                center_m=centres.tolist(), observed_length_m=float(distance[-1]),
                width_range_m=[float(widths.min()), float(widths.max())], heading_rad=math.atan2(y_d, x_d),
                curvature_m_inv=float(curvature), fit_rms_m=rms, score=float(score))


def select_corridor(masks, valid, profile=None):
    began = time.perf_counter()
    starts = _sample_sections(SEEDS[:, :2], SEEDS[:, 2], masks, valid)
    found = [(section, angle) for section, angle in zip(starts, SEEDS[:, 2])
             if section is not None and section[0][1] > .038 and section[1][1] < -.032]
    found.sort(key=lambda item: abs(item[0][3]-.25)+.16*item[0][2][0]+.09*abs(item[0][2][1]))
    trials = {}
    for section, angle in found:
        x, y = section[2]
        bucket = (round(x/.027), round(y/.027), round(angle/.24))
        if bucket not in trials:
            trials[bucket] = (section, angle)
    accepted = []
    traces = _trace_many(list(trials.values())[:20], masks, valid)
    traced = time.perf_counter()
    for sections in traces:
        shape = _describe(sections)
        if shape is not None:
            accepted.append(shape)
    accepted.sort(key=lambda row: row["score"], reverse=True)
    if profile is not None:
        profile.update(boundary_search_ms=(traced-began)*1000, center_fit_ms=(time.perf_counter()-traced)*1000)
    if not accepted:
        return None, {"reason": "no continuous paired stripes", "seed_pairs": len(found), "traces": len(trials)}
    best = accepted[0]
    a = np.asarray(best["center_m"])
    for alternative in accepted[1:]:
        if best["score"]-alternative["score"] > .045:
            break
        b = np.asarray(alternative["center_m"])
        distance = np.linalg.norm(a[:, None]-b[None], axis=2)
        if (np.median(distance.min(axis=1)) > .060 and np.median(distance.min(axis=0)) > .060):
            return None, {"reason": "competing corridors", "seed_pairs": len(found),
                          "candidates": [best, alternative]}
    return best, {"seed_pairs": len(found), "accepted_traces": len(accepted),
                  "rejected_alternatives": [dict(score=r["score"], center_m=r["center_m"])
                                            for r in accepted[1:4]]}


@dataclass
class FrontLaneFrame:
    result: dict
    ground_rgb: np.ndarray
    masks: dict
    raw_masks: dict
    contours: dict


def detect_front_lane(rgb, projection, *, stamp_ns, arrived, clock_ns, now, epoch,
                      normal=(0., 0., 1.), height=0., plane_source="nominal", lane_config=None,
                      diagnostics=True, profile=None):
    validate_rgb(rgb)
    if rgb.shape[:2] != projection.size[::-1]:
        raise ValueError("Unexpected front RGB size")
    metadata = dict(stamp_ns=stamp_ns, arrived=arrived, epoch=epoch, source="front", plane_source=plane_source)
    if (not isinstance(stamp_ns, int) or stamp_ns <= 0 or not isinstance(clock_ns, int) or
            not 0 <= now-arrived <= .6 or not 0 <= clock_ns-stamp_ns <= 600000000):
        return FrontLaneFrame(dict(metadata, state="unavailable", reason="stale or unsynchronized front frame"),
                              None, {}, {}, {})
    began = time.perf_counter()
    raw_masks = color_masks(rgb, lane_config or LaneConfig.load(), np.ones(rgb.shape[:2], bool))
    masked = time.perf_counter()
    masks = {}
    contours = {}
    if diagnostics:
        for key, mask in raw_masks.items():
            contours[key] = [list(cv2.boundingRect(c)) for c in sorted(
                cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                key=cv2.contourArea, reverse=True)[:16] if cv2.contourArea(c) >= 5]
    contoured = time.perf_counter()
    u, v, valid = projection.maps(normal, height)
    for key, mask in raw_masks.items():
        warped = cv2.remap(mask, u, v, cv2.INTER_NEAREST)
        warped[~valid] = 0
        masks[key] = warped
    projected = time.perf_counter()
    best, details = select_corridor(masks, valid, profile)
    # Display the projected paint hypotheses only. Vertical objects stay in
    # the raw image and never get a floor-plane position in the object system.
    rendering = time.perf_counter()
    ground = None
    if diagnostics:
        ground = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
        ground[masks["yellow"] != 0] = (148, 126, 35)
        ground[masks["white"] != 0] = (131, 139, 145)
    if profile is not None:
        profile.update(hsv_ms=(masked-began)*1000, contours_ms=(contoured-masked)*1000,
                       projection_ms=(projected-contoured)*1000, diagnostic_image_ms=(time.perf_counter()-rendering)*1000)
    result = dict(metadata, diagnostics=details, detector_ms=(time.perf_counter()-began)*1000,
                  state="paired" if best else "unreliable",
                  reason="paired observed paint" if best else details["reason"])
    if best:
        quality = min(1., best["observed_length_m"]/.24)*max(0., 1-best["fit_rms_m"]/.012)
        result.update(best, quality=quality, uncertainty=dict(fit_rms_m=best["fit_rms_m"],
                      grid_half_step_m=.5/PPM, certified_bound_m=None,
                      unmeasured=["attitude and height", "association under motion"]))
    return FrontLaneFrame(result, ground, masks, raw_masks, contours)
