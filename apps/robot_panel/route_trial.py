"""Short mapped-route trial in a physically isolated Gazebo fixture."""
from dataclasses import dataclass
import math

import numpy as np

from .curve_sensor_fusion import local_stripe


@dataclass(frozen=True)
class RouteTrial:
    curve_start: float
    radius: float
    width: float
    initial_y: float = -.025
    control_y: float = None

    def __post_init__(self):
        if not (.08 <= self.curve_start <= .30 and .55 <= self.radius <= 2.1 and
                .25 <= self.width <= .40 and abs(self.initial_y) <= .025):
            raise ValueError("Unsupported isolated route geometry")
        if self.control_y is not None and not self.radius+.12 <= self.control_y <= self.radius+.25:
            raise ValueError("Control area must be just beyond the quarter-turn")

    @property
    def end_arc(self):
        return self.curve_start+self.radius*math.pi/2

    @property
    def limits(self):
        return (.54, 50) if self.control_y is None else (self.end_arc+self.control_y-self.radius+.105, 112)

    def tangent(self, progress):
        angle = max(0., (progress-self.curve_start)/self.radius)
        return min(angle, math.pi/2) if self.control_y is not None else angle

    def lookahead(self, progress):
        return .12

    def point(self, progress):
        if progress <= self.curve_start:
            return progress, 0.
        if self.control_y is not None and progress >= self.end_arc:
            return self.curve_start+self.radius, self.radius+progress-self.end_arc
        angle = (progress-self.curve_start)/self.radius
        return (self.curve_start+self.radius*math.sin(angle), self.radius*(1-math.cos(angle)))

    def target(self, x, y, heading):
        if self.control_y is not None and y >= self.radius:
            progress = self.end_arc+y-self.radius
            heading_error, lateral = math.pi/2-heading, self.curve_start+self.radius-x
        elif x <= self.curve_start:
            progress, heading_error, lateral = x, -heading, y
        else:
            angle = math.atan2(x-self.curve_start, self.radius-y)
            progress = self.curve_start+angle*self.radius
            heading_error = angle-heading
            lateral = self.radius-math.hypot(x-self.curve_start, self.radius-y)
        target = self.point(progress+self.lookahead(progress))
        dx, dy = target[0]-x, target[1]-y
        local = (math.cos(heading)*dx+math.sin(heading)*dy, -math.sin(heading)*dx+math.cos(heading)*dy)
        return progress, lateral, math.atan2(math.sin(heading_error), math.cos(heading_error)), target, local

    def reached(self, progress, lateral, heading_error):
        return (self.control_y is not None and progress >= self.end_arc+self.control_y-self.radius and
                abs(lateral) <= .025 and abs(heading_error) <= math.radians(6))


def visual_center(lane, width, ppm, reference_x, minimum_quality):
    """Metric counterpart of ROBOTIS's offset from one observed stripe."""
    if lane.get("state") == "detected" and lane.get("quality", 0.) >= minimum_quality:
        return -float(lane["offset_px"])/ppm, "pair"
    if lane.get("state") != "partial":
        return None, "missing"
    sides = [(lane.get(key, {}), sign) for key, sign in (("left", -1), ("right", 1))]
    reliable = [(line, sign) for line, sign in sides if line.get("state") == "detected" and
                line.get("quality", 0.) >= minimum_quality and line.get("position_x") is not None]
    if len(reliable) != 1:
        return None, "unconfirmed"
    line, sign = reliable[0]
    return (reference_x-line["position_x"])/ppm+sign*width/2, "single"


def corroborate_route_paint(route, progress, x, y, heading, frame, camera):
    """Find the same paint near surveyed sections when the global fit drops."""
    residuals = []
    c, s = math.cos(heading), math.sin(heading)
    for side, mask in ((1, frame.yellow_mask), (-1, frame.white_mask)):
        expected = []
        for along in np.arange(.05, .46, .02)+progress:
            px, py = route.point(along)
            tangent = route.tangent(along)
            dx = px-x-side*route.width/2*math.sin(tangent)
            dy = py-y+side*route.width/2*math.cos(tangent)
            expected.append([c*dx+s*dy, -s*dx+c*dy])
        points = local_stripe(expected, mask, frame.roi_mask, camera.ppm, camera.far_m, camera.reference_x)
        if points:
            expected = np.asarray(expected)
            measured = np.asarray(points)
            closest = np.linalg.norm(measured[:, None]-expected, axis=2).argmin(axis=1)
            residuals.append(float(np.median(measured[:, 1]-expected[closest, 1])))
    if not residuals or max(residuals)-min(residuals) > .018:
        return None
    return sum(residuals)/len(residuals)


def observed_exit(lane, camera, mapped_lateral, mapped_heading, *, tracking=False, width_range=(.30,.40)):
    """Use an independently observed straight corridor at the mapped exit."""
    if lane.get('state') != 'detected' or lane.get('quality',0.) < .75:
        return None
    if not width_range[0] <= lane.get('width_px',0.)/camera.ppm <= width_range[1]:
        return None
    points = np.asarray(lane.get('center_points',[]),dtype=float)
    if points.ndim != 2 or len(points)<5 or not np.isfinite(points).all():
        return None
    x = camera.far_m-points[:,1]/camera.ppm
    y = (camera.reference_x-points[:,0])/camera.ppm
    usable = (x>=.14)&(x<=.40)
    x,y=x[usable],y[usable]
    if len(x)<5 or np.ptp(x)<.08:
        return None
    slope,intercept=np.polyfit(x,y,1)
    heading=math.atan(slope)
    rms=float(np.sqrt(np.mean((y-(slope*x+intercept))**2)))
    yaw_limit = math.radians(4 if tracking else 16)
    lateral_limit = .018 if tracking else .03
    if (rms>.009 or abs(heading)>math.radians(25) or abs(heading-mapped_heading)>yaw_limit or
            abs(intercept+mapped_lateral)>lateral_limit):
        return None
    return (float(intercept),heading,float(slope))
