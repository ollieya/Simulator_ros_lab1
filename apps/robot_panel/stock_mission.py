"""Autonomous route for the original AutoRace 2020 world."""
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .landmark_localization import angle
from .original_route import OriginalRoute
from .teaching_mission import TeachingMission, project_pose, wall_faces, world_points


COURSE = Path(__file__).resolve().parents[2] / 'config/autorace_course_waypoints.json'
TEXTURE = (COURSE.parents[1] / 'catkin_ws/src/turtlebot3_simulations/turtlebot3_gazebo/models'
           / 'turtlebot3_autorace_2020/course/materials/textures/course.png')
BAYS = ((.24, .80), (.74, .80))
# Long faces of the four static walls from the saved state of the original world.
MAZE_BOXES = (
    (-1.91548, -1.005857, .05, 1.8),
    (-.994699, -1.92118, 1.8, .05),
    (-.021303, -.832071, .05, 1.53699),
    (-.814699, -.03074, 1.58, .05),
)
MAZE_WALLS = wall_faces(MAZE_BOXES)
MAZE_AXES = np.array([0,1,0,1])
MAZE_CENTRES = np.array([box[axis] for box,axis in zip(MAZE_BOXES,MAZE_AXES)])
CONSTRUCTION_BOXES = ((1.49,.54), (1.74,1.), (1.49,1.464))
CONSTRUCTION_WALLS = np.asarray([
    face
    for x,y in CONSTRUCTION_BOXES
    for sign in (-1., 1.)
    for face in (
        ((x+sign*.125,y-.05), (x+sign*.125,y+.05)),
        ((x-.125,y+sign*.05), (x+.125,y+sign*.05)),
    )
])
STAGES = (
    ('light', 'Стартовый светофор', (.8, -1.747)),
    ('approach', 'Светофор и первый поворот', (1.27, -.75)),
    ('direction', 'Распознавание LEFT / RIGHT', (1.27, -.75)),
    ('branch', 'Проезд развилки', (.75, -.75)),
    ('construction', 'Строительный участок', (1.55, 1.0)),
    ('search', 'Выбор свободного кармана', (.51, 1.18)),
    ('park', 'Парковка и выдержка 3 с', (.24, .80)),
    ('exit', 'Выезд из парковки', (.28, 1.76)),
    ('stop', 'STOP и выдержка 1 с', (-1.49, 1.25)),
    ('gate', 'Проезд шлагбаума', (-.75, 1.25)),
    ('tunnel', 'Подход ко входу в лабиринт', (-1.75, .10)),
    ('finish', 'Лабиринт и возврат к старту', (.8, -1.747)),
)


def texture_points(pixels):
    """Transform surveyed texture pixels using the 4 m plane and world yaw."""
    u, v = np.asarray(pixels, dtype=float).T
    xy = np.column_stack((4*(u/520-.5), 4*(.5-v/496)))
    c, s = math.cos(-3.14), math.sin(-3.14)
    return xy @ np.array(((c, s), (-s, c)))


def painted_boundaries():
    texture = cv2.imread(str(TEXTURE))
    if texture is None or texture.shape[:2] != (496, 520):
        raise ValueError('Недоступна исходная разметка AutoRace 2020')
    blue, green, red = cv2.split(texture)
    bright = (green >= 185) & (red >= 185)
    return {side: texture_points(np.column_stack(np.where(mask)[::-1]))
            for side, mask in (('left', bright & (blue < 65)), ('right', bright & (blue >= 185)))}


def paint_matches(predicted, map_points):
    """Find a local tangent to the surveyed stripe of the corresponding colour."""
    candidates = map_points[np.all((map_points >= predicted.min(axis=0)-.16) &
                                   (map_points <= predicted.max(axis=0)+.16), axis=1)]
    if len(candidates) < 28:
        return None
    distance2 = np.sum((predicted[:,None]-candidates)**2, axis=2)
    nearest = candidates[np.argpartition(distance2, 27, axis=1)[:,:28]]
    centre = nearest.mean(axis=1)
    spread = nearest-centre[:,None]
    eigenvalues, axes = np.linalg.eigh(spread.transpose(0,2,1) @ spread)
    direction_ok = eigenvalues[:,0] <= .45*eigenvalues[:,1]
    return centre, axes[:,:,0], direction_ok


def face_residual(points, axis, face, span):
    """Return the error of a surveyed sign face when several rays agree."""
    along = points[:, 1-axis]
    residual = face-points[:,axis]
    hits = residual[(along > span[0]) & (along < span[1]) & (abs(residual) < .104)]
    if len(hits) < 4:
        return None
    median = float(np.median(hits))
    return median if np.median(abs(hits-median)) < .013 else None


def smooth_samples(points):
    """Cubic interpolation through surveyed points and their local tangents."""
    points = np.asarray(points, dtype=float)
    tangents = np.empty_like(points)
    tangents[0], tangents[-1] = points[1]-points[0], points[-1]-points[-2]
    tangents[1:-1] = (points[2:]-points[:-2])/2
    segments = []
    for i, (a, b) in enumerate(zip(points, points[1:])):
        length = np.linalg.norm(b-a)
        if length < .002:
            continue
        ta, tb = (t*min(1.,length/max(np.linalg.norm(t), .001)) for t in tangents[i:i+2])
        t = np.linspace(0., 1., max(2, math.ceil(length/.015)+1))[1:, None]
        segments.append((2*t**3-3*t**2+1)*a+(t**3-2*t**2+t)*ta+
                        (-2*t**3+3*t**2)*b+(t**3-t**2)*tb)
    return np.vstack((points[:1], *segments))


def observed_bays(origin, hits, coverage):
    """Confirm an occupied bay by returns and a free bay by traversing rays."""
    endpoints = np.vstack((hits, coverage))
    states = []
    for centre in BAYS:
        blocked = np.all(np.abs(hits-centre) < [.115, .13], axis=1)
        if np.count_nonzero(blocked) >= 3:
            states.append('occupied')
            continue
        delta = np.asarray(centre)-origin
        distance = np.linalg.norm(delta)
        if distance < .14 or not len(endpoints):
            states.append('unknown')
            continue
        axis = delta/distance
        along = (endpoints-origin) @ axis
        side = (endpoints-origin) @ np.array([-axis[1], axis[0]])
        usable = along > distance+.16
        crossings = side[usable]*distance/along[usable]
        cells = np.histogram(crossings, [-.095, -.032, .032, .095])[0]
        states.append('free' if np.all(cells >= 2) and not blocked.any() else 'unknown')
    return states


class StockMission(TeachingMission):
    stages = STAGES
    maximum_speed = .023
    corridor_radius = .126

    def __init__(self, collision=None):
        course = json.loads(COURSE.read_text(encoding='utf-8'))
        self.zones = {zone['id']:zone for zone in course['zones']}
        self.initial_route = OriginalRoute.load()
        self.paint = painted_boundaries()
        self.collision = np.asarray(list(collision.values())) if collision else None
        super().__init__({'initial_robot': [.8, -1.747, 0.], 'occupied_bay_positions': BAYS}, np.empty((0, 2, 2)))

    def reset(self, pose):
        self.direction = None
        self.lane_stamp = None
        self.anchor_scan_stamp = None
        self.seen_parking = False
        self.dwell_goal = None
        self.gate_line_reached = False
        super().reset(pose)

    def build_route(self, bay):
        route = self.initial_route
        origin = np.array([.8, -1.749997780523194])
        distance = np.linspace(0., route.end_arc+.06, 86)
        initial = np.array([route.point(d) for d in distance])+origin
        # Pass the fixed intersection sign with clearance beyond the paint centre.
        initial[:,0] -= .028*np.clip((initial[:,1]+1.49)/.20, 0., 1.)
        path = list(initial)
        stops = {}

        def join(points):
            path.extend(smooth_samples(np.vstack((path[-1], points)))[1:])

        def checkpoint(key):
            stops[key] = len(path)-1

        def zone(key, field='points_px'):
            return texture_points(self.zones[key][field])

        approach = zone('approach_branch')
        approach[:2,0] -= [.028,.018]
        join(approach)
        checkpoint('approach'); checkpoint('direction')
        join(zone('left_right', 'alternate_px' if self.direction == 'RIGHT' else 'points_px')[1:])
        checkpoint('branch')
        join(zone('construction_approach')[1:12])
        # Route east of the outer blocks and west of the centre block.
        join([(1.66,.258),(1.77,.300),(1.822,.417),(1.822,.635),
              (1.766,.731),(1.655,.773),(1.506,.782),(1.423,.872),
              (1.418,1.08),(1.46,1.18),(1.54,1.227),(1.67,1.237),
              (1.79,1.300),(1.822,1.397),(1.822,1.535)])
        checkpoint('construction')
        join([(1.822,1.67),(1.775,1.739),(1.687,1.775),(1.05,1.76)])
        self.parking_view_cursor = len(path)-1
        join([(.95,1.74),(.76,1.727),(.68,1.72),(.55,1.64),(.51,1.54),(.51,1.18)])
        checkpoint('search')
        bx, by = BAYS[bay-1]
        sign = 1 if bx > .51 else -1
        join([(.51,1.05),(.51+sign*.04,.95),(.51+sign*.10,.86),(bx,by)])
        checkpoint('park')
        reverse = list(reversed(path[stops['search']:stops['park']]))
        path.extend(reverse)
        join([(.51,1.53),(.49,1.63),(.39,1.73),(.30,1.76)])
        checkpoint('exit')
        join(zone('parking')[-2:])
        join(zone('crossing')[1:-1]); join([(-1.49,1.25)]); checkpoint('stop')
        join([(-1.36,1.25)])
        self.gate_wait_cursor = len(path)-1
        join([(-.75,1.25)])
        checkpoint('gate')
        join(zone('tunnel'))
        join([*zone('finish')[1:-1], (-1.75,.10)])
        checkpoint('tunnel')
        # Cross between the cylinders, then line up with the narrow exit.
        join([(-1.754,.0),(-1.75,-.04),(-1.736,-.13),(-1.71,-.34),
              (-1.65,-.53),(-1.44,-.83),(-1.19,-1.01),
              (-1.03,-1.04),(-.81,-.99),(-.61,-.98),(-.42,-1.10),
              (-.32,-1.27),(-.29,-1.50),(-.25,-1.65),(-.16,-1.733),
              (-.04,-1.747),(.16,-1.747),(.8,-1.747)])
        checkpoint('finish')
        xy = np.asarray(path)
        delta = np.diff(xy, axis=0, append=xy[-1:])
        heading = np.arctan2(delta[:,1], delta[:,0]); heading[-1] = heading[-2]
        self.path = np.column_stack((xy, heading))
        self.stops = stops

    def diagnostic(self, light='unknown', trajectory=False):
        result = super().diagnostic(light, trajectory)
        result['config']['stock_full'] = True
        result['result']['intersection_sign'] = self.direction
        result['result']['localization'] = 'Колёсная одометрия, IMU и разметка'
        return result

    def correct_from_lane(self, lane):
        if (not lane or lane.get('state') != 'detected' or lane.get('quality', 0.) < .55 or
                lane.get('stamp_ns') == self.lane_stamp or not lane.get('ground_far_m') or
                not lane.get('pixels_per_metre')):
            return
        self.lane_stamp = lane['stamp_ns']
        ppm = lane['pixels_per_metre']
        systems, errors = [], []
        for side, map_points in self.paint.items():
            boundary = lane.get(side, {})
            if boundary.get('state') != 'detected' or boundary['quality'] < .55:
                continue
            pixels = np.asarray(boundary['points'], dtype=float).reshape((-1,2))
            local = np.column_stack((lane['ground_far_m']-pixels[:,1]/ppm,
                                     (lane['reference']['x']-pixels[:,0])/ppm))
            local = local[(local[:,0] >= .14) & (local[:,0] <= .45)]
            if len(local) < 8 or np.ptp(local[:,0]) < .12:
                continue
            local = local[::max(1, len(local)//25)]
            relative = world_points(local, (0., 0., self.pose[2]))
            projected = relative+self.pose[:2]
            matches = paint_matches(projected, map_points)
            if matches is None:
                continue
            centre, normal, reliable = matches
            error = np.sum((centre-projected)*normal, axis=1)
            keep = reliable & (np.linalg.norm(centre-projected, axis=1) <= .17)
            if np.count_nonzero(keep) < .78*len(local):
                continue
            lever = relative[:,0]*normal[:,1]-relative[:,1]*normal[:,0]
            systems.append(np.column_stack((normal, lever/.30))[keep])
            errors.append(error[keep])
        if not systems:
            return
        system, error = np.vstack(systems), np.concatenate(errors)
        shift = np.linalg.lstsq(system, error, rcond=.14)[0]
        if np.sqrt(np.mean((system@shift-error)**2)) > .017:
            return
        if np.linalg.norm(shift[:2]) <= .16 and abs(shift[2]) <= .13:
            self.pose[:2] += np.clip(.25*shift[:2], -.009, .009)
            self.pose[2] = angle(self.pose[2]+np.clip(.25*shift[2]/.30, -.027, .027))

    def correct_from_scan(self, stage, stamp, local, points, seen_light):
        if stamp == self.anchor_scan_stamp:
            return
        self.anchor_scan_stamp = stamp
        x, y = self.pose[:2]
        walls = None
        if stage in ('construction', 'search') and x >= 1.25 and .19 <= y <= 1.83:
            walls, radius = CONSTRUCTION_WALLS, 1.2
        elif x < 1.35 or stage in ('tunnel', 'finish'):
            inside = stage in ('tunnel', 'finish') and y <= .25
            # A reflected beam belongs to the observer-facing side, outdoors too.
            side = (self.pose[MAZE_AXES] > MAZE_CENTRES).astype(int)
            walls = MAZE_WALLS[2*np.arange(4)+side]
            radius = 1.0 if inside else 2.4
        if walls is not None:
            nearby = local[np.linalg.norm(local, axis=1) < radius]
            aligned = project_pose(self.pose, nearby, walls)
            correction = aligned-self.pose
            correction[2] = angle(correction[2])
            self.pose += np.clip(correction, [-.012,-.012,-.009], [.012,.012,.009])
            self.pose[2] = angle(self.pose[2])
            points = world_points(local, self.pose)
        if stage == 'approach' and seen_light and .92 <= x <= 1.16:
            anchor = (0, 1.28749, (-1.99,-1.915))
        elif stage == 'approach' and 1.65 <= x <= 1.85 and -1.43 <= y <= -1.075:
            anchor = (1, -1.0125, (1.904, 1.997))
        elif stage == 'branch' and .64 <= x <= .93 and -.62 <= y <= -.32 and self.direction == 'RIGHT':
            anchor = (1, -.7455, (.898, 1.002))
        else:
            return
        residual = face_residual(points, *anchor)
        if residual is not None:
            self.pose[anchor[0]] += np.clip(.32*residual, -.008, .008)

    def look_at(self, target, local):
        delta = np.asarray(target)-self.pose[:2]
        turn = angle(math.atan2(delta[1], delta[0])-self.pose[2])
        if abs(turn) <= .08 or np.any(np.linalg.norm(local, axis=1) < .15):
            return (0., 0.)
        return (0., float(np.clip(1.4*turn, -.22, .22)))

    def path_blocked(self, obstacles, ahead):
        if self.stages[self.index][0] != 'finish' or self.collision is None:
            return super().path_blocked(obstacles, ahead)
        if len(obstacles) >= 5:
            # Median-filter contiguous returns on surveyed walls. Keep
            # discontinuities and returns from the cylinders at full resolution.
            windows = np.stack([obstacles[i:i+len(obstacles)-4] for i in range(5)], axis=1)
            middle = windows[:,2]
            joined = (np.linalg.norm(np.diff(windows, axis=1), axis=2) <= .028).all(axis=1)
            near_wall = np.zeros(len(middle), dtype=bool)
            for (start, end), axis in zip(MAZE_WALLS, MAZE_AXES.repeat(2)):
                along = 1-axis
                near_wall |= ((abs(middle[:,axis]-start[axis]) < .028) &
                              (middle[:,along] >= start[along]) & (middle[:,along] <= end[along]))
            smooth = joined & near_wall
            obstacles = obstacles.copy()
            obstacles[2:-2][smooth] = np.median(windows[smooth], axis=1)
        # Use the simulated Burger's individual shapes in the narrow maze.
        poses = np.vstack((self.pose, ahead))
        relative = obstacles[:,None]-poses[None,:,:2]
        c, s = np.cos(poses[:,2]), np.sin(poses[:,2])
        x = relative[:,:,0]*c+relative[:,:,1]*s
        y = -relative[:,:,0]*s+relative[:,:,1]*c
        margin = .030
        for x0,y0,x1,y1 in self.collision:
            if np.any((x >= x0-margin) & (x <= x1+margin) & (y >= y0-margin) & (y <= y1+margin)):
                return True
        return False

    def update(self, odometry, scan, objects, clock, ready, lane=None, heading=None):
        zero = (0., 0.)
        result = self.observe(odometry, scan, clock, ready, heading)
        if result is None:
            return zero
        stationary, local, points, coverage, origin = result
        observed = {obj['type']:obj for obj in objects
                    if obj['type'] != 'BARRIER' or obj.get('red_sections', 0) >= 3}
        stage = self.stages[self.index][0]
        if stage == 'light':
            light = observed.get('TRAFFIC_LIGHT', {})
            if light.get('state') != 'green':
                self.green = 0
            elif light.get('stamp_ns') != self.light_stamp:
                self.light_stamp = light.get('stamp_ns')
                self.green += 1
            if self.green >= 3:
                self.next_stage()
            else:
                self.transition('WAITING_FOR_START', 'Ожидание свежего зелёного сигнала')
            return zero
        if stage in ('approach', 'direction'):
            signs = [key for key in ('LEFT','RIGHT') if key in observed]
            if len(signs) == 1 and np.linalg.norm(self.pose[:2]-[1.35,-.80]) < .8:
                self.direction = signs[0]
        if stage == 'direction':
            if self.direction:
                self.build_route(1)
                self.next_stage()
            else:
                self.transition('WAIT_DIRECTION', 'Нужен однозначный знак LEFT или RIGHT')
            return zero
        if stage in ('stop', 'exit') and 'STOP' in observed:
            self.seen_stop |= np.linalg.norm(self.pose[:2]-[-1.35,1.25]) < .75
        if stage in ('gate', 'tunnel') and 'TUNNEL' in observed:
            self.seen_tunnel = True
        if stage in ('construction', 'search') and 'PARKING' in observed:
            self.seen_parking |= np.linalg.norm(self.pose[:2]-[.74,1.95]) < .85
        self.correct_from_scan(stage, scan['stamp_ns'], local, points, 'TRAFFIC_LIGHT' in observed)
        points = world_points(local, self.pose)
        if stage == 'search' and not self.seen_parking:
            viewpoint = self.path[self.parking_view_cursor,:2]
            if np.linalg.norm(self.pose[:2]-viewpoint) > .035:
                return self.follow(self.parking_view_cursor, points)
            self.transition('WAIT_PARKING', 'Подтверждение знака с точки наблюдения')
            return self.look_at((.74,1.95), local)
        if stage == 'gate':
            barrier = observed.get('BARRIER', {}).get('state', 'unknown')
            if not self.gate_line_reached:
                if barrier in ('open','closed'):
                    self.barrier_state = barrier
                if np.linalg.norm(self.pose[:2]-self.path[self.gate_wait_cursor,:2]) > .025:
                    return self.follow(self.gate_wait_cursor, points)
                self.gate_line_reached = True
                self.cursor = self.gate_wait_cursor
            if barrier == 'open':
                self.crossing = True
                self.barrier_state = 'open'
            elif barrier == 'closed' and (not self.crossing or self.pose[0] <= -1.28):
                self.crossing = False
                self.barrier_state = 'closed'
            # The stock actor ends after raising its beam. Once committed,
            # the clear scan protects the short crossing as the beam leaves view.
            if not self.crossing:
                self.transition('WAIT_BARRIER', 'Ожидание открытой перекладины')
                return self.look_at((-.8,1.25), local)
        target = self.stops[stage]
        goal = self.path[target, :2]
        near = np.linalg.norm(self.pose[:2]-goal) <= .031
        if near and stage in ('park', 'stop'):
            self.dwell_goal = stage
        if stage == 'search' and near:
            if not self.seen_parking:
                self.transition('WAIT_PARKING', 'Ожидание подтверждения знака парковки')
                return self.look_at((.74, 1.95), local)
            origin = world_points([scan['transform']['translation'][:2]], self.pose)[0]
            if scan.get('clear_endpoints'):
                coverage = world_points(scan['clear_endpoints'], self.pose)
            self.bay_states = observed_bays(origin, points, coverage)
            if 'free' in self.bay_states:
                self.selected_bay = self.bay_states.index('free')+1
                self.build_route(self.selected_bay)
                self.cursor = target
                self.next_stage()
            else:
                self.transition('WAIT_PARKING', 'Лидар проверяет свободный карман')
            return zero
        if stage == 'park' and self.dwell_goal == stage:
            if not self.parking_spin:
                if not self.wait_stationary(stationary, clock, 3.35):return zero
                self.parking_spin = True
            error = angle(self.path[target,2]-self.pose[2])
            if abs(error) > .055:
                if np.any(np.linalg.norm(local, axis=1) < .145):
                    self.transition('BLOCKED', 'Препятствие в зоне разворота'); return zero
                self.transition('PARKING_TURN', 'Разворот в свободном кармане')
                return (0., float(np.clip(1.5*error,-.25,.25)))
            self.cursor = target
            self.next_stage(); return zero
        if near or self.dwell_goal == stage:
            if stage == 'stop':
                if not self.seen_stop:
                    self.transition('WAIT_STOP', 'Ожидание подтверждения знака STOP')
                    return self.look_at((-1.35,1.04), local)
                if not self.wait_stationary(stationary, clock, 1.35):return zero
            if stage == 'tunnel' and not self.seen_tunnel:
                self.transition('WAIT_TUNNEL', 'Ожидание подтверждения знака тоннеля')
                return self.look_at((-1.544,0.), local)
            if stage == 'finish':
                if stationary:self.stop('COMPLETE', 'Финиш штатного AutoRace 2020')
                return zero
            self.cursor = target
            self.next_stage(); return zero
        use_lane = stage in ('approach','branch','exit','stop')
        if use_lane:
            self.correct_from_lane(lane)
            points = world_points(local, self.pose)
        if stage == 'gate':
            return self.follow(target, points, clearance_samples=25)
        return self.follow(target, points)
