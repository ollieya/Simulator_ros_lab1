"""Curve and swept-footprint geometry, independent of ROS and command publication."""
import math
import xml.etree.ElementTree as ET

import numpy as np


def arbitrate_protection(legacy, swept=None, *, verified=False, static_gap_m=None, veto=None):
    """Select one geometric verdict. A failed verified check cannot fall back."""
    if not verified:
        return dict(legacy, mode='LEGACY')
    selected = dict(swept or {'clear':False, 'reason':'Нет полного LaserScan'})
    if veto:
        selected.update(clear=False, reason=veto)
    elif selected['clear'] and (static_gap_m is None or not math.isfinite(static_gap_m) or static_gap_m<=0.):
        selected.update(clear=False, reason='Нет запаса до статического препятствия или края полосы')
    selected.update(mode='VERIFIED_SWEPT_VOLUME', legacy_clear=legacy['clear'], static_gap_m=static_gap_m)
    return selected


def straight_static_clearance(rectangles, pose, curvature, horizon, boxes, half_width, *, x_error, y_error):
    """Lower bound from inflated axis-aligned boxes along a near-straight sweep."""
    x,y,yaw = pose
    minimum_box = math.inf
    minimum_lane = math.inf
    step = .005
    # Covers the centre and corner motion between evaluated poses.
    sampling_error = step*(1+abs(curvature)*.12)
    for travel in np.linspace(0.,horizon,math.ceil(horizon/step)+1):
        angle = yaw+curvature*travel
        heading = (yaw+angle)/2
        chord = travel*np.sinc(curvature*travel/(2*math.pi))
        cx,cy = x+chord*math.cos(heading),y+chord*math.sin(heading)
        c,s = math.cos(angle),math.sin(angle)
        for x0,y0,x1,y1 in rectangles.values():
            xx = [cx+c*a-s*b for a in (x0,x1) for b in (y0,y1)]
            yy = [cy+s*a+c*b for a in (x0,x1) for b in (y0,y1)]
            west,east = min(xx)-x_error-sampling_error,max(xx)+x_error+sampling_error
            south,north = min(yy)-y_error-sampling_error,max(yy)+y_error+sampling_error
            minimum_lane = min(minimum_lane,half_width-max(abs(south),abs(north)))
            for bx0,by0,bx1,by1 in boxes:
                # Positive only when the conservative boxes are separated.
                minimum_box = min(minimum_box,max(bx0-east,west-bx1,by0-north,south-by1))
    return dict(obstacle_m=minimum_box,lane_m=minimum_lane)


def _origin(node):
    if node is None:
        return np.eye(3), np.zeros(3)
    r, p, y = map(float, node.get("rpy", "0 0 0").split())
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    rotation = np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                         [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                         [-sp, cp*sr, cp*cr]])
    return rotation, np.array(list(map(float, node.get("xyz", "0 0 0").split())))


def collision_rectangles(urdf):
    """Conservative XY projections of all stock Burger collision primitives."""
    root = ET.fromstring(urdf)
    joints = {j.find("child").get("link"): j for j in root.findall("joint")}
    for name, joint in joints.items():
        if joint.get("type") == "fixed":
            continue
        link = root.find(f"link[@name='{name}']")
        shapes = link.findall("collision")
        if (name not in ("wheel_left_link", "wheel_right_link") or len(shapes) != 1 or
                shapes[0].find("geometry/cylinder") is None or
                joint.find("axis").get("xyz") != "0 0 1"):
            raise ValueError("Unsupported moving collision primitive")
        rotation, offset = _origin(shapes[0].find("origin"))
        if np.linalg.norm(offset[:2]) > 1e-9 or not np.allclose(rotation[:, 2], [0, 0, 1]):
            raise ValueError("Wheel collision is not rotationally symmetric about its axle")

    def link_transform(name):
        if name == "base_footprint":
            return np.eye(3), np.zeros(3)
        joint = joints[name]
        parent_rotation, parent_offset = link_transform(joint.find("parent").get("link"))
        rotation, offset = _origin(joint.find("origin"))
        return parent_rotation @ rotation, parent_offset + parent_rotation @ offset

    rectangles = {}
    for link in root.findall("link"):
        for index, collision in enumerate(link.findall("collision")):
            name = link.get("name")
            link_rotation, link_offset = link_transform(name)
            rotation, offset = _origin(collision.find("origin"))
            centre = (link_offset + link_rotation @ offset)[:2]
            projection = (link_rotation @ rotation)[:2]
            box, cylinder = collision.find("geometry/box"), collision.find("geometry/cylinder")
            if box is not None:
                half = abs(projection) @ (np.array(list(map(float, box.get("size").split())))/2)
            elif cylinder is not None:
                half = (float(cylinder.get("radius"))*np.linalg.norm(projection[:, :2], axis=1) +
                        float(cylinder.get("length"))/2*abs(projection[:, 2]))
            else:
                raise ValueError("Unsupported collision geometry")
            rectangles[f"{name}/{index}"] = [*(centre-half), *(centre+half)]
    if not rectangles or not np.isfinite(list(rectangles.values())).all():
        raise ValueError("Invalid collision footprint")
    return rectangles


def lane_offset(points, radius):
    """Signed offset from the local left-turn axis (incoming tangent at 0,0)."""
    x, y = np.asarray(points).T
    return np.where(x <= 0, np.minimum(y, radius),
                    np.where(y >= radius, radius-x, radius-np.hypot(x, y-radius)))


def footprint_clearance(rectangles, poses, radius, width, paint_half_width, uncertainty, pose_sampling_m):
    """Lower-bound clearance in the surveyed line-arc-line corridor.

    Each rectangle is covered by a grid of radius <= sqrt(2)*step/2.
    pose_sampling_m bounds additional displacement between sampled poses.
    Independent lateral error allowances are summed, with no cancellation.
    """
    values = (radius, width, paint_half_width, uncertainty, pose_sampling_m)
    if not all(math.isfinite(v) and v >= 0 for v in values) or not radius or not width:
        raise ValueError("Invalid clearance inputs")
    step = .004
    samples = []
    for x0, y0, x1, y1 in rectangles.values():
        x = np.linspace(x0, x1, 1+math.ceil((x1-x0)/step))
        y = np.linspace(y0, y1, 1+math.ceil((y1-y0)/step))
        samples.append(np.column_stack([a.ravel() for a in np.meshgrid(x, y)]))
    if not samples:
        raise ValueError("No footprint")
    footprint = np.vstack(samples)
    poses = np.asarray(poses)
    if poses.ndim != 2 or poses.shape[1] != 3 or not len(poses) or not np.isfinite(poses).all():
        raise ValueError("No finite poses")
    extrema = []
    for x, y, yaw in poses:
        c, s = math.cos(yaw), math.sin(yaw)
        points = footprint @ [[c, s], [-s, c]] + [x, y]
        offset = lane_offset(points, radius)
        extrema.append([float(offset.min()), float(offset.max())])
    extrema = np.array(extrema)
    grid_bound = math.sqrt(2)*step/2 + pose_sampling_m
    inner = width/2-paint_half_width-grid_bound-extrema[:, 1]
    outer = width/2-paint_half_width-grid_bound+extrema[:, 0]
    available = np.minimum(inner, outer)
    return dict(min_inner_m=float(inner.min()), min_outer_m=float(outer.min()),
                geometric_margin_m=float(available.min()), sampling_bound_m=grid_bound,
                usable_margin_m=float(available.min()-uncertainty),
                fits=bool(available.min() > uncertainty), margin_by_pose_m=available.tolist())


def ray_status(scan):
    ranges = np.array([float(v) for v in scan["ranges"]])
    finite = np.isfinite(ranges)
    masks = dict(return_in_range=finite & (ranges >= scan["range_min"]) & (ranges <= scan["range_max"]),
                 below_range=finite & (ranges < scan["range_min"]),
                 above_range=finite & (ranges > scan["range_max"]),
                 no_return=np.isposinf(ranges), too_close=np.isneginf(ranges), invalid=np.isnan(ranges))
    return ranges, masks


def swept_sector(scan, transform, speed, curvature, *, now, clock_ns, gazebo_no_return=False,
                 rectangles=None, pose_allowance=0.):
    """Experimental same-plane ray coverage check for a proposed short path.

    +inf is eligible only with explicit provenance for Gazebo's ray sensor.
    Inside the sensor's minimum range and away from its scanning plane this
    check cannot certify free space. The live transition uses it alongside the
    existing guard and only inside the previously traversed approach.
    """
    ranges, masks = ray_status(scan)
    increment = scan["angle_increment"]
    span = (len(ranges)-1)*abs(increment)
    if (not 0 <= now-scan["arrived"] <= .6 or
            not 0 <= clock_ns-scan["stamp_ns"] <= 600000000):
        return dict(clear=False, reason="stale")
    if (not all(math.isfinite(value) for value in (span, scan["angle_min"], scan["angle_max"])) or
            not 0 < abs(increment) <= math.radians(1.1) or
            abs(scan["angle_max"]-scan["angle_min"]-(len(ranges)-1)*increment) > .0001 or
            abs(span-2*math.pi) > math.radians(1.1) or
            not 0 <= scan["range_min"] < scan["range_max"] < math.inf or
            scan["frame"] != "base_scan"):
        return dict(clear=False, reason="incomplete or invalid angular grid")
    qx, qy, _, _ = transform.rotation
    if abs(qx) > 1e-3 or abs(qy) > 1e-3:
        return dict(clear=False, reason="nonplanar scan TF")
    if not 0 <= speed <= .01 or not abs(curvature) <= 4.2:
        return dict(clear=False, reason="outside proposed slow speed/curvature")
    if not 0 <= pose_allowance <= .02:
        return dict(clear=False, reason="invalid pose allowance")

    origin = np.asarray(transform.xy(0., 0.))
    if np.linalg.norm(origin) + scan["range_min"] >= .165:
        return dict(clear=False, reason="scan origin or minimum range incompatible with guard")
    angles = scan["angle_min"] + increment*np.arange(len(ranges))
    beams = np.array([transform.xy(math.cos(a), math.sin(a)) for a in angles])-origin
    travel = .15 + speed*.35 + speed**2/(2*.03)
    distance = np.linspace(0, travel, 33)
    if abs(curvature) < 1e-8:
        centres = np.column_stack((distance, np.zeros_like(distance)))
    else:
        centres = np.column_stack((np.sin(curvature*distance), 1-np.cos(curvature*distance)))/curvature
    # Preserve the legacy radius and cover the gaps between sampled centres.
    radius = .165 + travel/64
    relative = centres-origin
    along = beams @ relative.T
    delta = radius**2-np.sum(relative**2, axis=1)+along**2
    exits = np.where(delta >= 0, along+np.sqrt(np.maximum(0, delta)), -np.inf)
    if rectangles is None:
        required = exits.max(axis=1)
        sector = required > exits[:, 0]+1e-6
    else:
        if not rectangles or any(len(bounds)!=4 or not all(math.isfinite(v) for v in bounds) or bounds[0]>=bounds[2] or
                                 bounds[1]>=bounds[3] for bounds in rectangles.values()):
            return dict(clear=False, reason='invalid collision rectangles')
        # Project the individual collision rectangles at each sampled pose.
        # The pad covers pose sampling and between-ray spacing for this horizon.
        pad = .008+pose_allowance
        required = np.full(len(beams),-np.inf)
        initial = required.copy()
        for index,(point,yaw) in enumerate(zip(centres,curvature*distance)):
            c,s = math.cos(yaw),math.sin(yaw)
            rotation = np.array([[c,-s],[s,c]])
            local_origin = (origin-point)@rotation
            directions = beams@rotation
            parallel = np.abs(directions)<1e-12
            for x0,y0,x1,y1 in rectangles.values():
                low = np.array([x0,y0])-pad-local_origin
                high = np.array([x1,y1])+pad-local_origin
                a = np.divide(low,directions,out=np.zeros_like(directions),where=~parallel)
                b = np.divide(high,directions,out=np.zeros_like(directions),where=~parallel)
                near = np.where(parallel,-np.inf,np.minimum(a,b)).max(axis=1)
                far = np.where(parallel,np.inf,np.maximum(a,b)).min(axis=1)
                hit = (far>=np.maximum(near,0.)) & (~parallel | ((low<=0)&(high>=0))).all(axis=1)
                required = np.maximum(required,np.where(hit,far,-np.inf))
            if index==0:
                initial = required.copy()
        sector = required > initial+1e-6
    usable = masks["return_in_range"] | (masks["no_return"] & gazebo_no_return)
    unknown = ~usable & ~masks["too_close"]
    # 30 mm inflation is a 3-sigma engineering allowance for the SDF's
    # 10 mm Gaussian noise, not a deterministic noise bound.
    blocked = masks["too_close"] | (masks["return_in_range"] & (ranges <= required+.03))
    covered = scan["range_max"] >= float(required.max())+.03 and not unknown.any()
    reason = "obstacle" if blocked.any() else "same-plane coverage" if covered else "unknown coverage"
    return dict(clear=bool(covered and not blocked.any()), reason=reason, sector_rays=int(sector.sum()),
                sector_status={k: int((m & sector).sum()) for k, m in masks.items()},
                blocked_indices=np.flatnonzero(blocked).tolist(), unknown_indices=np.flatnonzero(unknown).tolist(),
                required_max_m=float(required.max()), azimuth_step_deg=math.degrees(abs(increment)),
                unsensed_near_m=scan["range_min"])
