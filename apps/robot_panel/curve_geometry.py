"""Experimental metric road sections for offline evaluation of the first bend."""
import math

import numpy as np

from .lane_detection import color_masks


STEP_M = .035
SECTION_M = np.linspace(-.21, .21, 211)


def _paint_runs(mask, valid, rows, cols):
    paint = mask[rows, cols] != 0
    edges = np.flatnonzero(np.diff(np.r_[False, paint, False]))
    return [float((SECTION_M[start] + SECTION_M[end-1])/2)
            for start, end in zip(edges[::2], edges[1::2])
            if 4 <= end-start <= 24 and 0 < start < end < len(paint) and
            valid[start-1:end+1].all()]


def _section(origin, heading, masks, valid, calibration, far_m):
    normal = np.array([-math.sin(heading), math.cos(heading)])
    points = origin + SECTION_M[:, None]*normal
    cols = np.rint(calibration.reference_x - points[:, 1]*calibration.ppm).astype(int)
    rows = np.rint((far_m - points[:, 0])*calibration.ppm).astype(int)
    inside = (rows >= 0) & (rows < valid.shape[0]) & (cols >= 0) & (cols < valid.shape[1])
    rows = rows.clip(0, valid.shape[0]-1)
    cols = cols.clip(0, valid.shape[1]-1)
    supported = inside & valid[rows, cols]
    yellow = _paint_runs(masks["yellow"], supported, rows, cols)
    white = _paint_runs(masks["white"], supported, rows, cols)
    pairs = [(left, right) for left in yellow for right in white
             if left > .045 and right < -.045 and .205 <= left-right <= .295 and
             abs(left+right) <= .062]
    if len(pairs) != 1:
        return None, dict(origin=origin.tolist(), heading_deg=math.degrees(heading),
                          yellow_m=yellow, white_m=white, valid_fraction=float(supported.mean()),
                          reason="competing pairs" if pairs else "no observed pair")
    left, right = pairs[0]
    return dict(left=(origin+left*normal).tolist(), right=(origin+right*normal).tolist(),
                center=(origin+(left+right)/2*normal).tolist(), width_m=left-right,
                heading_deg=math.degrees(heading)), None


def _headings(points):
    delta = np.diff(points, axis=0)
    return np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))


def observe_curve(rgb, valid, calibration, lane_config, far_m):
    """Trace only paired measured stripes in the exact line-camera BEV.

    Coordinates are metres in the robot frame (+X forward, +Y left).
    The model terminates at the first unsupported section. Neither the
    inferred near blind area nor the rest of the turn is drivable evidence.
    """
    if calibration.key != "line" or calibration.approximate:
        raise ValueError("Exact line BEV required")
    masks = color_masks(rgb, lane_config, valid)
    origin = np.array([.18, 0.])
    heading = 0.
    sections = []
    for _ in range(19):
        section, rejected = _section(origin, heading, masks, valid, calibration, far_m)
        if section is None:
            break
        sections.append(section)
        center = np.asarray(section["center"])
        if len(sections) > 1:
            previous = np.asarray(sections[-2]["center"])
            delta = center-previous
            measured = math.atan2(delta[1], delta[0])
            # Orient the next section without jumping to a different tangent.
            change = math.atan2(math.sin(measured-heading), math.cos(measured-heading))
            heading += float(np.clip(change, -.20, .20))
        origin = center + STEP_M*np.array([math.cos(heading), math.sin(heading)])

    result = dict(state="unsupported", sections=sections, rejected=rejected, quality=0.,
                  left_quality=0., right_quality=0., observed_length_m=0.,
                  continuation=None, heading_deg=None, heading_change_deg=None,
                  signed_curvature_m_inv=None)
    if len(sections) < 5:
        return result, masks
    centers = np.asarray([s["center"] for s in sections])
    left = np.asarray([s["left"] for s in sections])
    right = np.asarray([s["right"] for s in sections])
    step = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    length = float(step.sum())
    angles = _headings(centers)
    left_angles, right_angles = _headings(left), _headings(right)
    agreement = np.abs(left_angles-right_angles)
    widths = np.asarray([s["width_m"] for s in sections])
    quality = float(min(1., length/.22)*max(0., 1-np.std(widths)/.045) *
                    max(0., 1-np.median(agreement)/.45))
    direction = float(np.median(angles[:3]))
    change = float(np.median(angles[-2:])-np.median(angles[:2]))
    left_change = float(np.median(left_angles[-2:])-np.median(left_angles[:2]))
    right_change = float(np.median(right_angles[-2:])-np.median(right_angles[:2]))
    turn = np.diff(angles)
    turn_sign = np.sign(change)
    curvature = turn/((step[:-1]+step[1:])/2)
    sustained_turn = np.count_nonzero(turn_sign*turn > .075) >= 3
    tight = abs(change) >= math.radians(18) and sustained_turn
    different_tangents = abs(change) >= math.radians(12) and abs(left_change-right_change) >= math.radians(12)
    quality_left = float(min(1., np.linalg.norm(np.diff(left, axis=0), axis=1).sum()/.20))
    quality_right = float(min(1., np.linalg.norm(np.diff(right, axis=0), axis=1).sum()/.20))
    # Each accepted continuation ends on measured paint. A rejected section
    # is recorded separately and never bridged.
    reliable = quality >= .75 and float(np.ptp(widths)) <= .05 and float(agreement.max()) <= .40
    state = "local_pair"
    if tight:
        state = "tight_curve"
    elif different_tangents:
        state = "different_tangents"
    result.update(state=state if reliable else "inconsistent",
                  quality=quality, left_quality=quality_left, right_quality=quality_right,
                  observed_length_m=length, heading_deg=math.degrees(direction),
                  heading_change_deg=math.degrees(change),
                  boundary_heading_change_deg=[math.degrees(left_change), math.degrees(right_change)],
                  signed_curvature_m_inv=float(np.median(curvature[-3:])),
                  continuation=[sections[0]["center"], sections[-1]["center"]] if reliable else None,
                  width_range_m=[float(widths.min()), float(widths.max())],
                  maximum_boundary_heading_gap_deg=math.degrees(float(agreement.max())))
    return result, masks


def pursuit_curvature(target):
    """Pure Pursuit preview in robot coordinates. No Twist or motion lease."""
    x, y = target
    if not math.isfinite(x) or not math.isfinite(y) or x < .16:
        raise ValueError("Unusable preview target")
    return 2*y/(x*x+y*y)
