"""Route and sensor decisions for the project-owned teaching world."""
from collections import deque
import json
import math
from pathlib import Path

import numpy as np

from .landmark_localization import angle, compose, inverse


GEOMETRY = Path(__file__).resolve().parents[2]/'config/lab1_teaching_track.json'
STAGES = (
    ('light', 'Стартовый светофор', (0., 0.)),
    ('first', 'Первая дуга и подход к парковке', (.86, 1.4)),
    ('search', 'Выбор свободного кармана', (.86, 1.4)),
    ('park', 'Парковка и выдержка 3 с', (1.30, 1.78)),
    ('exit', 'Выезд на полосу', (.86, 2.08)),
    ('junction_1', 'Первый Т-перекрёсток', (-.8, 4.2)),
    ('stop', 'STOP и выдержка 1 с', (-1.29, 4.2)),
    ('gate', 'Ожидание и проезд шлагбаума', (-1.94, 4.2)),
    ('junction_2', 'Второй Т-перекрёсток', (-4.4, 1.85)),
    ('maze', 'Вход в лабиринт', (-3.77, 0.)),
    ('finish', 'Выход из лабиринта и возврат', (0., 0.)),
)


def surveyed_walls(config=None):
    config = config or json.loads(GEOMETRY.read_text())
    fence = [(-1.8, -1.3, 7.9, .06), (-1.8, 5.35, 7.9, .06),
             (-5.65, 2.05, .06, 6.65), (2.10, 2.05, .06, 6.65)]
    return wall_faces(config['maze_walls'][:2]+fence)


def wall_faces(walls):
    """Use the long faces of boxes for unambiguous range correspondences."""
    segments = []
    for x, y, width, height in walls:
        if width > height:
            segments.extend([((x-width/2, y+side*height/2), (x+width/2, y+side*height/2)) for side in (-1, 1)])
        else:
            segments.extend([((x+side*width/2, y-height/2), (x+side*width/2, y+height/2)) for side in (-1, 1)])
    return np.asarray(segments)


def world_points(points, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.asarray(points) @ np.array(((c, s), (-s, c))) + pose[:2]


def project_pose(predicted, local_points, walls):
    """Point-to-line alignment of nearby static ranges, with bounded updates."""
    pose = np.array(predicted, dtype=float)
    points = np.asarray(local_points).reshape((-1, 2))
    start, end = walls[:, 0], walls[:, 1]
    tangent = end-start
    length = np.linalg.norm(tangent, axis=1)
    tangent = tangent/length[:, None]
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    for _ in range(3):
        world = world_points(points, pose)
        relative = world[:, None, :]-start
        residual = np.einsum('ijk,jk->ij', relative, normal)
        along = np.einsum('ijk,jk->ij', relative, tangent)
        distance = np.where((along >= .035) & (along <= length-.035), abs(residual), np.inf)
        indices = distance.argmin(axis=1)
        selected = distance[np.arange(len(points)), indices] < .105
        if np.count_nonzero(selected) < 15:
            break
        normals = normal[indices[selected]]
        offset = world[selected]-pose[:2]
        jacobian = np.column_stack((normals, -normals[:, 0]*offset[:, 1]+normals[:, 1]*offset[:, 0]))
        error = residual[np.flatnonzero(selected), indices[selected]]
        weight = 1/np.maximum(1, abs(error)/.025)
        system = jacobian.T*weight
        update = np.linalg.solve(system @ jacobian + np.diag([3., 3., 8.]), -system @ error)
        pose += np.clip(update, [-.025, -.025, -.035], [.025, .025, .035])
    pose[2] = angle(pose[2])
    return pose


def parking_status(origin, endpoints, bays):
    """Require positive coverage through a bay before treating it as free."""
    endpoints = np.asarray(endpoints).reshape((-1, 2))
    states = []
    for x, y in bays:
        hits = (abs(endpoints[:, 0]-x) <= .195) & (abs(endpoints[:, 1]-y) <= .30)
        if np.count_nonzero(hits) >= 3:
            states.append('occupied')
            continue
        far = endpoints[endpoints[:, 0] >= x+.22]
        if len(far) == 0 or origin[0] >= x-.20:
            states.append('unknown')
            continue
        mid = origin[1]+(x-origin[0])*(far[:, 1]-origin[1])/(far[:, 0]-origin[0])-y
        cells = np.histogram(mid, [-.22, -.075, .075, .22])[0]
        states.append('free' if np.all(cells >= 2) and not hits.any() else 'unknown')
    return states


class TeachingMission:
    stages = STAGES
    maximum_speed = .04
    corridor_radius = .135

    def __init__(self, config=None, walls=None):
        self.config = config if config is not None else json.loads(GEOMETRY.read_text())
        self.walls = surveyed_walls(self.config) if walls is None else walls
        self.bays = self.config['occupied_bay_positions']
        self.sequence = 0
        self.log = deque(maxlen=150)
        self.trajectory = deque(maxlen=2200)
        self.reset(self.config['initial_robot'])
        self.enabled = False
        self.state = 'IDLE'

    def reset(self, pose):
        self.enabled, self.running = True, False
        self.pose = np.array(pose, dtype=float)
        self.raw = self.scan_stamp = self.clock = self.dwell = None
        self.previous_heading = None
        self.light_stamp = None
        self.green = 0
        self.seen_stop = self.seen_tunnel = False
        self.gate_closed = self.crossing = False
        self.barrier_state = 'unknown'
        self.parking_spin = False
        self.index = self.cursor = 0
        self.path_m = 0.
        self.bay_states = ['unknown', 'unknown']
        self.selected_bay = None
        self.log.clear()
        self.trajectory.clear()
        self.build_route(1)
        self.transition('INITIALIZING', 'Ожидание команды запуска')

    def transition(self, state, reason):
        if (state, reason, self.index) != (getattr(self, 'state', None), getattr(self, 'reason', None), getattr(self, '_reported_index', None)):
            self.sequence += 1
            self.log.append(dict(sequence=self.sequence, state=state, reason=reason, stage=self.stages[self.index][0], clock_ns=self.clock))
        self.state, self.reason, self._reported_index = state, reason, self.index

    def start(self):
        if self.enabled and self.state in ('INITIALIZING', 'PAUSED'):
            self.running = True
            self.transition('WAITING_FOR_START', 'Проверка свежих датчиков')
            return True
        return False

    def stop(self, state='IDLE', reason='Миссия остановлена оператором'):
        self.running = False
        self.enabled = state != 'IDLE'
        self.transition(state, reason)

    def build_route(self, bay):
        """Sample the surveyed straights and tangential radius transitions."""
        path = [(0., 0., 0.)]
        stops = {}

        def straight(x, y):
            px, py, h = path[-1]
            n = max(1, math.ceil(math.hypot(x-px, y-py)/.021))
            path.extend((px+(x-px)*i/n, py+(y-py)*i/n, h) for i in range(1, n+1))

        def arc(radius, rotation):
            x, y, heading = path[-1]
            r = math.copysign(radius, rotation)
            n = math.ceil(abs(radius*rotation)/.021)
            for theta in np.linspace(heading, heading+rotation, n+1)[1:]:
                path.append((x+r*(math.sin(theta)-math.sin(heading)), y+r*(math.cos(heading)-math.cos(theta)), theta))

        def checkpoint(key):
            stops[key] = len(path)-1

        _, y = self.bays[bay-1]
        straight(.26, 0.); arc(.60, math.pi/2)
        straight(.86, 1.38); checkpoint('first'); checkpoint('search')
        straight(.86, y-.30); arc(.30, -math.pi/2); straight(1.30, y); checkpoint('park')
        path.append((1.30, y, math.pi))
        straight(1.16, y); arc(.30, -math.pi/2); checkpoint('exit')
        straight(.86, 3.6); arc(.60, math.pi/2); straight(-.95, 4.2); checkpoint('junction_1')
        straight(-1.29, 4.2); checkpoint('stop')
        straight(-2.18, 4.2); checkpoint('gate')
        straight(-3.8, 4.2); arc(.60, math.pi/2); straight(-4.4, 1.7); checkpoint('junction_2')
        straight(-4.4, .60); arc(.60, math.pi/2); checkpoint('maze')
        straight(0., 0.); checkpoint('finish')
        self.path = np.asarray(path)
        self.stops = stops

    def diagnostic(self, light='unknown', trajectory=False):
        key, label, _ = self.stages[self.index]
        completed = len(self.stages) if self.state == 'COMPLETE' else self.index
        result = dict(state=self.state, stage_label=label, stage=key, stage_index=self.index,
                      progress=completed/len(self.stages), completed=[row[0] for row in self.stages[:completed]],
                      reason=self.reason, pose=self.pose.tolist(), light=light, barrier=self.barrier_state,
                      green_count=self.green, enabled=self.enabled, path_m=self.path_m,
                      parking=list(self.bay_states), selected_bay=self.selected_bay,
                      lidar_clear=self.state == 'FOLLOW_LANE', localization='Лидар и колёсная одометрия')
        stages = [dict(id=k, label=l, map_xy_m=self.path[self.stops[k], :2].tolist() if k in self.stops else p)
                  for k,l,p in self.stages]
        return dict(config={'teaching': True, 'stages': stages}, result=result, log=list(self.log),
                    trajectory=list(self.trajectory) if trajectory else [],
                    planned_path=self.path[:, :2].tolist() if trajectory else [])

    def next_stage(self):
        self.index += 1
        self.dwell = None
        self.transition('FOLLOW_LANE', self.stages[self.index][1])

    def observe(self, odometry, scan, clock, ready, heading=None):
        """Integrate confirmed odometry and project the current scan onto the map."""
        if not self.running:
            return None
        if self.clock is not None and clock is not None and clock < self.clock:
            self.stop('FAULT', 'Сброшено время симуляции'); return None
        self.clock = clock if clock is not None else self.clock
        if not ready or odometry is None or scan is None or scan['state'] != 'live':
            self.dwell = None
            self.transition('WAIT_SENSORS', 'Ожидание свежих часов, колёсной одометрии и скана'); return None
        raw, stationary = odometry
        if self.raw is not None:
            delta = compose(inverse(self.raw), raw)
            if math.hypot(*delta[:2]) > .12 or abs(delta[2]) > .55:
                self.stop('FAULT', 'Разрыв колёсной траектории'); return None
            if heading is not None and self.previous_heading is not None:
                turn = angle(heading-self.previous_heading)
                if abs(turn) > .55:
                    self.stop('FAULT', 'Разрыв показаний курса IMU'); return None
                delta = (delta[0], delta[1], turn)
            self.path_m += math.hypot(*delta[:2])
            self.pose = np.array(compose(self.pose, delta))
        self.raw = raw
        self.previous_heading = heading
        local = np.asarray(scan['safety_points']).reshape((-1, 2))
        if scan['stamp_ns'] != self.scan_stamp:
            self.scan_stamp = scan['stamp_ns']
            if len(self.walls):
                self.pose = project_pose(self.pose, local, self.walls)
            if not self.trajectory or math.dist(self.pose[:2], self.trajectory[-1]['pose'][:2]) >= .02:
                self.trajectory.append({'pose': self.pose.tolist(), 'stamp_ns': self.scan_stamp})
        points = world_points(local, self.pose)
        coverage = world_points(scan.get('clear_endpoints', []), self.pose) if scan.get('clear_endpoints') else np.empty((0, 2))
        origin = world_points([scan['transform']['translation'][:2]], self.pose)[0]
        return stationary, local, points, coverage, origin

    def update(self, odometry, scan, objects, clock, ready, lane=None):
        """Return a Twist pair. Uncertain observations yield zero this tick."""
        zero = (0., 0.)
        observed = self.observe(odometry, scan, clock, ready)
        if observed is None:
            return zero
        stationary, local, points, coverage, origin = observed
        heading = self.pose[2]
        visible = {item['type']:item for item in objects}
        key = self.stages[self.index][0]
        if key == 'light':
            light = visible.get('TRAFFIC_LIGHT', {})
            if light.get('state') != 'green':
                self.green = 0
            elif light.get('stamp_ns') != self.light_stamp:
                self.light_stamp = light.get('stamp_ns')
                self.green += 1
            if self.green >= 3:
                self.next_stage()
            else:
                self.transition('WAITING_FOR_START', 'Ожидание трёх свежих кадров зелёного')
            return zero
        if key in ('first', 'search'):
            self.bay_states = parking_status(origin, np.vstack((points, coverage)), self.bays)
            if key == 'search':
                if self.bay_states.count('free') == 1 and 'occupied' in self.bay_states:
                    self.selected_bay = self.bay_states.index('free')+1
                    self.build_route(self.selected_bay)
                    self.next_stage()
                else:
                    self.transition('WAIT_PARKING', 'Подтверждение свободного кармана по отражениям лидара')
                return zero
        if key in ('junction_1', 'stop'):
            self.seen_stop |= 'STOP' in visible
        if key in ('junction_2', 'maze'):
            self.seen_tunnel |= 'TUNNEL' in visible
        if key == 'gate' and not self.crossing:
            blocked = (abs(points[:, 0]+1.94) < .085) & (abs(points[:, 1]-4.2) < .24)
            endpoints = np.vstack((points, coverage))
            distant = endpoints[endpoints[:, 0] < -2.14]
            cross_y = origin[1]+(-1.94-origin[0])*(distant[:, 1]-origin[1])/(distant[:, 0]-origin[0])
            beyond = abs(cross_y-4.2) < .18
            self.gate_closed |= np.count_nonzero(blocked) >= 3
            self.crossing = self.gate_closed and not blocked.any() and np.count_nonzero(beyond) >= 3
            self.barrier_state = 'open' if self.crossing else 'closed' if blocked.any() else 'unknown'
            if not self.crossing:
                self.transition('WAIT_BARRIER', 'Ожидание открытия и отражений за шлагбаумом'); return zero
        target_index = self.stops[key]
        final = self.path[target_index]
        near = np.linalg.norm(self.pose[:2]-final[:2]) <= .037
        if key == 'park' and (near or self.parking_spin):
            if not self.parking_spin:
                if not self.wait_stationary(stationary, clock, 3.):
                    return zero
                self.parking_spin = True
            error = angle(math.pi-heading)
            if abs(error) > .045:
                if np.any(np.linalg.norm(local, axis=1) < .145):
                    self.transition('BLOCKED', 'Недостаточно места для разворота в кармане'); return zero
                self.transition('PARKING_TURN', 'Разворот для выезда из кармана')
                return (0., float(np.clip(error*1.5, -.28, .28)))
            self.cursor = target_index+1
            self.next_stage(); return zero
        if near:
            if key == 'stop' and (not self.seen_stop or not self.wait_stationary(stationary, clock, 1.)):
                if not self.seen_stop:self.transition('WAIT_STOP', 'Требуется наблюдение знака STOP')
                return zero
            if key == 'maze' and not self.seen_tunnel:
                self.transition('WAIT_TUNNEL', 'Требуется наблюдение знака тоннеля'); return zero
            if key == 'finish':
                if stationary:self.stop('COMPLETE', 'Миссия завершена, робот вернулся к выходу из лабиринта')
                return zero
            self.cursor = target_index
            self.next_stage(); return zero
        road = key not in ('park', 'exit', 'finish')
        return self.follow(target_index, points, lane if road else None)

    def wait_stationary(self, stationary, clock, seconds):
        self.transition('DWELL', f'Выдержка {seconds:g} с после остановки')
        if not stationary:
            self.dwell = None
            return False
        if self.dwell is None:
            self.dwell = clock
        return clock-self.dwell >= seconds*1e9

    def path_blocked(self, obstacles, ahead):
        return np.any(np.linalg.norm(obstacles[:,None]-ahead[None,:,:2], axis=2) < self.corridor_radius)

    def follow(self, target_index, obstacles, lane=None, *, clearance_samples=13):
        interval = self.path[self.cursor:min(self.cursor+18, target_index+1), :2]
        distances = np.linalg.norm(interval-self.pose[:2], axis=1)
        nearest = int(distances.argmin())
        if distances[nearest] > .11:
            self.transition('BLOCKED', 'Поза вне коридора маршрута'); return (0., 0.)
        self.cursor += nearest
        target = self.path[min(self.cursor+7, target_index), :2]
        ahead = self.path[self.cursor:min(self.cursor+clearance_samples, target_index+1)]
        if self.path_blocked(obstacles, ahead):
            self.transition('BLOCKED', 'Препятствие в коридоре движения'); return (0., 0.)
        delta = target-self.pose[:2]
        turn = angle(math.atan2(delta[1], delta[0])-self.pose[2])
        speed = min(self.maximum_speed, max(.009, np.linalg.norm(self.path[target_index, :2]-self.pose[:2])*.35))
        speed *= max(0., math.cos(turn)) if abs(turn) < .65 else 0.
        omega = float(np.clip(2*speed*math.sin(turn)/max(.06, np.linalg.norm(delta)) if speed else turn, -.29, .29))
        if (lane and lane.get('state') == 'detected' and lane.get('quality', 0.) >= .75 and
                lane.get('offset_px') is not None and lane.get('pixels_per_metre') and speed and abs(turn) < .18):
            visual_offset = -lane['offset_px']/lane['pixels_per_metre']
            if abs(visual_offset) <= .07:
                omega += float(np.clip(.8*visual_offset, -.025, .025))
        self.transition('FOLLOW_LANE', self.stages[self.index][1])
        return (float(speed), omega)
