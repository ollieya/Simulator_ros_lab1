"""Qt/ROS-independent fail-closed P + heading controller for short lane trials.

No integral term. Speeds are SI. Image geometry is accepted only by a validated
profile; no world/model coordinates or sign-based mission actions enter here.
"""
import copy
import json
import math
import pathlib

from .navigation_region import classify_region

DEFAULT_CONFIG = pathlib.Path(__file__).resolve().parents[2]/'config/lane_controller.json'
STATES = ('DISABLED', 'READY', 'FOLLOWING', 'PAUSED', 'LOST_LANE', 'FAULT', 'EMERGENCY_STOP')


class LaneControllerConfig:
    def __init__(self, data):
        self.data = copy.deepcopy(data)
        d = self.data
        if type(d['version']) is not int or d['version'] != 1: raise ValueError('Версия регулятора')
        bounds = {
            'kp_rad_s_per_m': (0, 10), 'heading_gain_s_inv': (0, 5), 'ki': (0, 0),
            'cruise_m_s': (.001, .04), 'maximum_linear_m_s': (.001, .04),
            'maximum_angular_rad_s': (.01, .3), 'linear_acceleration_m_s2': (.001, .1),
            'angular_acceleration_rad_s2': (.01, .5), 'turn_slowdown_rad_s': (.01, .3),
            'lateral_deadband_m': (0, .01), 'heading_deadband_deg': (0, 3),
            'minimum_quality': (.55, 1), 'maximum_lateral_error_m': (.005, .1),
            'maximum_heading_error_deg': (1, 30), 'camera_max_age_s': (.1, .8),
            'lidar_max_age_s': (.1, .8), 'encoder_max_age_s': (.1, .6),
            'lease_max_age_s': (.05, .4), 'maximum_run_path_m': (.02, 2),
            'maximum_run_sim_s': (1, 120)}
        for name, (low, high) in bounds.items():
            number(d[name], low, high, name)
        if d['cruise_m_s'] > d['maximum_linear_m_s']: raise ValueError('Крейсерская скорость выше предела')
        if type(d['minimum_good_frames']) is not int or not 2 <= d['minimum_good_frames'] <= 10: raise ValueError('Число кадров подтверждения')
        widths = d['lane_width_range_m']
        if len(widths) != 2 or not .1 <= widths[0] < widths[1] <= .6: raise ValueError('Ширина полосы, м')
        for key, value in d['region'].items(): number(value, .01, 45, key)
        l = d['lidar']
        for key, low, high in (('body_radius_m', .125, .16), ('margin_m', .02, .15),
            ('minimum_lookahead_m', .1, .5), ('reaction_s', .1, 1), ('braking_m_s2', .01, .1)):
            number(l[key], low, high, key)
        if type(l['minimum_valid_rays']) is not int or not 60 <= l['minimum_valid_rays'] <= 360: raise ValueError('Покрытие лидара')
        for camera in ('line', 'front'):
            for source in ('original', 'bev'):
                profile = d['profiles'][camera+'/'+source]
                if type(profile['drive_verified']) is not bool: raise ValueError('Разрешение профиля')
                if profile['drive_verified']:
                    if camera != 'line' or source != 'bev': raise ValueError('Непроверенный источник не может разрешить ход')
                    number(profile['pixels_per_metre'], 100, 2000, 'px/m')
                    number(profile['reference_x_px'], 0, 640, 'опорная ось')
                    if profile['image_size'] != [640, 480] or not isinstance(profile['calibration_id'], str): raise ValueError('Калибровка профиля')

    @classmethod
    def load(cls, path=DEFAULT_CONFIG):
        return cls(json.loads(pathlib.Path(path).read_text(encoding='utf-8')))


def number(value, low, high, name):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError('{}: требуется число в {}…{}'.format(name, low, high))
    return value


def desired_speeds(error_m, heading_deg, parameters):
    e = 0. if abs(error_m) <= parameters['lateral_deadband_m'] else error_m
    h = 0. if abs(heading_deg) <= parameters['heading_deadband_deg'] else math.radians(heading_deg)
    raw = parameters['kp_rad_s_per_m']*e+parameters['heading_gain_s_inv']*h
    omega = max(-parameters['maximum_angular_rad_s'], min(parameters['maximum_angular_rad_s'], raw))
    v = min(parameters['cruise_m_s'], parameters['maximum_linear_m_s'])/(1+abs(omega)/parameters['turn_slowdown_rad_s'])
    return raw, omega, v


def lidar_corridor(scan, now, clock_ns, v, omega, config):
    d, l = config.data, config.data['lidar']
    arrived, stamp = scan.get('arrived'), scan.get('stamp_ns')
    if (scan.get('state') != 'live' or arrived is None or now-arrived > d['lidar_max_age_s'] or
            stamp is None or clock_ns is None or not -200000000 <= clock_ns-stamp <= d['lidar_max_age_s']*1e9):
        return dict(clear=False, reason='Нет свежего лидара / TF', blocked_points=[])
    points = scan.get('safety_points', [])
    if len(points) < l['minimum_valid_rays']:
        return dict(clear=False, reason='Недостаточное покрытие лидара', blocked_points=[])
    travel = l['minimum_lookahead_m']+abs(v)*l['reaction_s']+v*v/(2*l['braking_m_s2'])
    radius = l['body_radius_m']+l['margin_m']
    centres = []
    for i in range(13):
        s = travel*i/12
        # Bound the horizon curvature by the actual prospective command.
        curvature = omega/max(abs(v), .005)
        if abs(curvature) < 1e-5: centres.append((s, 0.))
        else: centres.append((math.sin(curvature*s)/curvature, (1-math.cos(curvature*s))/curvature))
    blocked = []
    for point in points:
        x, y = point
        if not math.isfinite(x) or not math.isfinite(y):
            return dict(clear=False, reason='Повреждены точки защитного лидара', blocked_points=[])
        if any((x-cx)**2+(y-cy)**2 <= radius*radius for cx, cy in centres): blocked.append([x, y])
    return dict(clear=not blocked, reason='Коридор свободен' if not blocked else 'Препятствие в коридоре движения',
                blocked_points=blocked, radius_m=radius, lookahead_m=travel, centres=centres)


class LaneController:
    def __init__(self, config=None, path=DEFAULT_CONFIG):
        self.config, self.error = None, None
        try: self.config = config if config is not None else LaneControllerConfig.load(path)
        except Exception as error: self.error = 'Конфигурация навигации: {}'.format(error)
        self.enabled = self.requested = False
        self.camera, self.source = 'line', 'bev'
        self.state, self.reason = 'DISABLED', 'Следование выключено'
        self.linear = self.angular = 0.
        self.last_clock = self.last_stamp = None
        self.good_frames = 0
        self.start_path = self.start_clock = self.encoder_revision = None
        self.route_trial = None
        self.route_visual = None
        self.route_exit_bias = None
        self.route_stop_reason = None
        self.result = self._result()

    def _result(self, **extra):
        return dict(state=self.state, reason=self.reason, camera=self.camera, source=self.source,
            enabled=self.enabled, following=self.requested, v=self.linear, omega=self.angular,
            virtual_v=0., virtual_omega=0., lateral_error_m=None, heading_error_deg=None,
            offset_px=None, control_raw_rad_s=None, quality=0., region={'type':'UNKNOWN'},
            valid_until=0., can_start=False, **extra)

    def hold(self, state, reason):
        if self.route_trial is not None and self.requested:
            self.route_stop_reason = reason
        self.state, self.reason, self.requested = state, reason, False
        self.linear = self.angular = 0.
        self.start_path = self.start_clock = None
        self.last_clock = None
        self.good_frames = 0
        self.route_visual = None
        self.route_exit_bias = None
        self.result = dict(self.result, state=state, reason=reason, following=False, v=0., omega=0., valid_until=0., can_start=False,
                           camera=self.camera, source=self.source, enabled=self.enabled,
                           lateral_error_m=None, heading_error_deg=None, virtual_v=0., virtual_omega=0.,
                           control_raw_rad_s=None, route_stop_reason=self.route_stop_reason)
        if 'transition_status' in self.result:
            self.result.update(transition_status='blocked', transition_detail=self.route_stop_reason or reason)

    def configure(self, enabled, camera='line', source='bev'):
        if camera not in ('line', 'front') or source not in ('original', 'bev'): raise ValueError('Источник навигации')
        self.enabled, self.camera, self.source = bool(enabled), camera, source
        self.good_frames = 0
        self.last_stamp = self.last_clock = None
        self.encoder_revision = None
        self.route_trial = None
        self.route_stop_reason = None
        self.hold('PAUSED' if enabled else 'DISABLED', 'Проверка датчиков; нажмите Начать' if enabled else 'Следование выключено')
        self.result = self._result()

    def start(self, now=None):
        if not self.result['can_start'] or self.requested or self.state == 'EMERGENCY_STOP': return False
        if now is not None and now >= self.result['valid_until']: return False
        self.requested = True
        self.route_stop_reason = None
        self.state, self.reason = 'FOLLOWING', 'Следование по двум границам'
        self.linear = self.angular = 0.
        self.start_path = self.start_clock = None
        self.result = dict(self.result, state=self.state, reason=self.reason, following=True,
                           v=0., omega=0., can_start=False, route_stop_reason=None)
        return True

    def update(self, lane, encoder, scan, now, clock_ns, ready=True, estop=False, route_paint=None, route_signal_until=None,
               route_signal=None, route_landmark=None):
        try:
            return self._update(lane, encoder, scan, now, clock_ns, ready, estop, route_paint, route_signal_until,
                                route_signal, route_landmark)
        except Exception as error:
            self.hold('FAULT', 'Ошибка входных данных навигации: {}'.format(error))
            return self.result

    def _update(self, lane, encoder, scan, now, clock_ns, ready=True, estop=False, route_paint=None, route_signal_until=None,
                route_signal=None, route_landmark=None):
        if estop:
            self.hold('EMERGENCY_STOP', 'Аварийный стоп'); return self.result
        if not self.enabled:
            self.hold('DISABLED', 'Следование выключено'); return self.result
        if self.error:
            self.hold('FAULT', self.error); return self.result
        d = self.config.data
        if not ready:
            self.hold('PAUSED', 'Нет готовности ROS /clock / интерфейса'); return self.result
        if encoder.get('state') != 'active' or encoder.get('age_s', float('inf')) > d['encoder_max_age_s']:
            self.hold('FAULT', 'Недостоверна собственная одометрия'); return self.result
        if clock_ns is None or encoder.get('stamp_ns') is None or not -200000000 <= clock_ns-encoder['stamp_ns'] <= d['encoder_max_age_s']*1e9:
            self.hold('FAULT', 'Метка собственной одометрии недостоверна'); return self.result
        if self.encoder_revision is not None and encoder.get('revision') != self.encoder_revision:
            self.good_frames = 0
            self.hold('FAULT', 'Изменён отсчёт одометрии; нужен новый запуск')
            self.encoder_revision = encoder.get('revision')
            return self.result
        self.encoder_revision = encoder.get('revision')
        profile = d['profiles'][self.camera+'/'+self.source]
        if lane.get('camera') != self.camera or lane.get('source') != self.source:
            self.hold('LOST_LANE', 'Детектор переключён на другой источник'); return self.result
        if lane.get('state') in ('blocked', 'error'):
            self.hold('FAULT', lane.get('reason', 'Ошибка калибровки / детектора'))
            return self.result
        stamp, arrived = lane.get('stamp_ns'), lane.get('arrived')
        if (stamp is None or arrived is None or now-arrived > d['camera_max_age_s'] or
                not -200000000 <= clock_ns-stamp <= d['camera_max_age_s']*1e9):
            self.good_frames = 0
            self.hold('LOST_LANE', 'Нет свежего измерения разметки'); return self.result
        if self.last_stamp is not None and stamp < self.last_stamp:
            self.good_frames = 0
            self.hold('FAULT', 'Время камеры откатилось')
            self.last_stamp = stamp
            return self.result
        new_frame = stamp != self.last_stamp
        if new_frame: self.last_stamp = stamp
        region = classify_region(lane, encoder, d['region'])
        self.result = dict(self.result, quality=lane.get('quality', 0.), region=region,
            offset_px=lane.get('offset_px'), stamp_ns=stamp, arrived=arrived)
        number(lane.get('quality', 0.), 0., 1., 'Качество разметки')
        if self.route_trial is not None:
            return self._update_route(lane, encoder, scan, now, clock_ns, profile, new_frame, route_paint,
                                      route_signal_until, route_signal, route_landmark)
        if (lane.get('state') != 'detected' or any(lane.get(side, {}).get('state') != 'detected' for side in ('left', 'right')) or
                lane.get('quality', 0) < d['minimum_quality'] or lane.get('center') is None):
            self.good_frames = 0
            self.hold('LOST_LANE', 'Нет двух достоверных границ требуемого качества'); return self.result
        if not profile['drive_verified']:
            self.hold('PAUSED', 'Источник доступен для анализа, движение не проверено: '+profile['rationale']); return self.result
        if (lane.get('approximate') or lane.get('calibration_id') != profile['calibration_id'] or
                lane.get('image_size') != profile['image_size'] or
                abs(lane.get('pixels_per_metre', float('inf'))-profile['pixels_per_metre']) > .01 or
                not lane.get('display_geometry_matches') or
                abs(lane.get('reference', {}).get('x', float('inf'))-profile['reference_x_px']) > .1):
            self.hold('FAULT', 'Геометрия / опорная ось не соответствует профилю'); return self.result
        ppm = profile['pixels_per_metre']
        error = -float(lane['offset_px'])/ppm
        heading = -float(lane['direction_deg'])
        width = float(lane['width_px'])/ppm
        if not all(math.isfinite(value) for value in (error, heading, width)):
            self.hold('FAULT', 'Нечисловая ошибка разметки'); return self.result
        self.result.update(lateral_error_m=error, heading_error_deg=heading, width_m=width)
        if (abs(error) > d['maximum_lateral_error_m'] or abs(heading) > d['maximum_heading_error_deg'] or
                not d['lane_width_range_m'][0] <= width <= d['lane_width_range_m'][1] or
                region['type'] not in ('STRAIGHT', 'GENTLE_CURVE')):
            self.hold('LOST_LANE', 'Участок / ошибка вне проверенного диапазона'); return self.result
        raw, omega, v = desired_speeds(error, heading, d)
        safety = lidar_corridor(scan, now, clock_ns, v, omega, self.config)
        self.result.update(control_raw_rad_s=raw, virtual_v=v, virtual_omega=omega, lidar=safety)
        if not safety['clear']:
            self.hold('PAUSED', safety['reason']); return self.result
        if new_frame: self.good_frames += 1
        eligible = self.good_frames >= d['minimum_good_frames']
        if self.requested:
            if self.start_path is None:
                self.start_path, self.start_clock = encoder['path_m'], clock_ns
            if (encoder['path_m']-self.start_path > d['maximum_run_path_m'] or
                    (clock_ns-self.start_clock)*1e-9 > d['maximum_run_sim_s']):
                self.hold('PAUSED', 'Достигнут предел короткого заезда'); return self.result
            dt = 0. if self.last_clock is None else max(0., min(.2, (clock_ns-self.last_clock)*1e-9))
            self.linear += max(-d['linear_acceleration_m_s2']*dt, min(d['linear_acceleration_m_s2']*dt, v-self.linear))
            self.angular += max(-d['angular_acceleration_rad_s2']*dt, min(d['angular_acceleration_rad_s2']*dt, omega-self.angular))
            self.state, self.reason = 'FOLLOWING', 'Следование по двум границам'
        else:
            self.linear = self.angular = 0.
            # Recovery may become startable but NEVER resumes the last command.
            if self.state in ('DISABLED', 'READY') or self.reason.startswith('Проверка датчиков'):
                self.state = 'READY'
                self.reason = 'Датчики проверены; нажмите Начать' if eligible else 'Подтверждение нескольких кадров'
        self.last_clock = clock_ns
        expiry = min(arrived+d['camera_max_age_s'], scan['arrived']+d['lidar_max_age_s'],
                     encoder['arrived']+d['encoder_max_age_s'], now+d['lease_max_age_s'])
        self.result.update(state=self.state, reason=self.reason, enabled=True, following=self.requested,
            camera=self.camera, source=self.source, v=self.linear, omega=self.angular,
            can_start=eligible, valid_until=expiry, good_frames=self.good_frames)
        return self.result

    def _update_route(self, lane, encoder, scan, now, clock_ns, profile, new_frame, route_paint, route_signal_until,
                      route_signal, route_landmark):
        from .original_route import OriginalRoute, TRAFFIC_CHECKPOINT_M
        from .curve_safety import arbitrate_protection
        from .perspective_correction import PerspectiveCalibrations
        from .route_trial import corroborate_route_paint, observed_exit, visual_center

        if self.state == 'ROUTE_COMPLETE':
            return self.result
        route, d = self.route_trial, self.config.data
        stock = isinstance(route, OriginalRoute)
        continuous = stock and route.continuous
        waiting = continuous and route_signal in ('red','yellow','pending_green')
        if stock:
            self.result['route_signal'] = route_signal or ('green' if route_signal_until is not None else 'unknown')
        if stock and (route_signal_until is None or route_signal_until <= now):
            self.hold('PAUSED', 'Нет свежего подтверждённого зелёного сигнала')
            return self.result
        if (lane.get('calibration_id') != profile['calibration_id'] or lane.get('approximate') or
                lane.get('image_size') != profile['image_size'] or not lane.get('display_geometry_matches')):
            self.hold('FAULT', 'Профиль проекции испытательного маршрута недостоверен')
            return self.result
        x, y, heading = encoder['x'], encoder['y']+route.initial_y, math.radians(encoder['heading_deg'])
        progress, lateral, heading_error, goal, local = route.target(x, y, heading)
        if continuous:
            next_section, detail = route.transition(progress)
            self.result.update(route_section=route.section(progress), route_next_section=next_section,
                               transition_status='pending', transition_detail=detail, route_progress_m=progress,
                               own_pose_xy_rad=[x,y,heading], goal_xy=list(goal))
        bias = self.route_exit_bias
        guard_lateral, guard_heading = ((lateral+bias[0],heading_error+bias[1]) if bias is not None else
                                        (lateral,heading_error))
        if (not all(math.isfinite(a) for a in (progress, lateral, heading_error)) or local[0] <= 0 or
                abs(guard_lateral) > .045 or abs(guard_heading) > math.radians(25)):
            self.hold('LOST_LANE', 'Поза вышла за пределы испытательного коридора')
            return self.result
        if stock:
            used = abs(lateral)+.090+.102*abs(math.sin(heading_error))+.012
            if route.continuous and route.curve_start-.055 <= progress <= route.end_arc+.055:
                used += .010
            if used>=route.width/2 or not -.02<=progress<=route.max_path:
                self.hold('LOST_LANE', 'Штатный испытательный коридор не подтверждён')
                return self.result
        elif route.control_y is not None:
            # Enclose the six collision parts and allow 16 mm for curvature and 6 mm for paint.
            used = abs(guard_lateral)+.093*math.cos(guard_heading)+.102*abs(math.sin(guard_heading))+.022
            if used+.006 >= route.width/2:
                self.hold('LOST_LANE', 'Недостаточный боковой запас полного габарита')
                return self.result
        observed, source = visual_center(lane, route.width, profile['pixels_per_metre'], profile['reference_x_px'],
                                         d['minimum_quality'])
        # Compare camera offset to the mapped route at the actual BEV reference row.
        reference_row = (float(lane['reference']['y']) if 'reference' in lane else None)
        correction = 0.
        disagreement = None
        camera = getattr(self, '_route_camera', None)
        if camera is None:
            self._route_camera = camera = PerspectiveCalibrations().get('line')
        validate_exit = route.control_y is not None and (not stock or route.continuous)
        exit_width = (route.width-.02,route.width+.025) if stock else (.30,.40)
        exit_observation = (observed_exit(lane,camera,guard_lateral,guard_heading,tracking=bias is not None,
                                         width_range=exit_width)
                            if validate_exit and progress>=route.end_arc-.015 else None)
        if exit_observation is not None:
            intercept, visual_heading, slope = exit_observation
            update = (-intercept-lateral,visual_heading-heading_error)
            if abs(update[0])>.045 or abs(update[1])>math.radians(22):
                self.hold('LOST_LANE','Коррекция позы выхода превысила предел')
                return self.result
            used = abs(intercept)+.093*math.cos(visual_heading)+.102*abs(math.sin(visual_heading))+.028
            if used>=route.width/2:
                self.hold('LOST_LANE','Выходная разметка не подтверждает запас корпуса')
                return self.result
            lookahead = route.lookahead(progress)
            local = (lookahead,intercept+lookahead*slope)
            lateral,heading_error = -intercept,visual_heading
            disagreement,source = 0.,'exit_pair_heading'
            if new_frame:
                self.route_exit_bias = update if bias is None else tuple(.8*a+.2*b for a,b in zip(bias,update))
        elif bias is not None:
            self.hold('LOST_LANE','Потеря согласованной пары на выходной прямой')
            return self.result
        elif observed is not None and reference_row is not None:
            ahead = camera.far_m-reference_row/camera.ppm
            mx, my = route.point(progress+ahead)
            expected = -math.sin(heading)*(mx-x)+math.cos(heading)*(my-y)
            disagreement = observed-expected
            if abs(disagreement) > (.026 if stock else .055):
                self.hold('LOST_LANE', 'Камера противоречит ключевым точкам')
                return self.result
        elif self.requested and route_paint is not None:
            disagreement = corroborate_route_paint(route, progress, x, y, heading, route_paint, camera)
            if disagreement is not None:
                source = 'local_paint'
        if disagreement is not None:
            correction = max(-.006, min(.006, .20*disagreement))
            if new_frame:
                self.route_visual = (encoder['path_m'], clock_ns)
                self.good_frames += 1
        elif (not self.requested or self.route_visual is None or
              encoder['path_m']-self.route_visual[0] > (.02 if stock else .045) or
              clock_ns-self.route_visual[1] > (2000000000 if stock else 4000000000)):
            self.hold('LOST_LANE', 'Нет подтверждения разметки в пределах короткого окна')
            return self.result
        else:
            source = 'wheel_prediction'
        lateral_target = local[1]+correction
        v = route.speed if stock else .015
        if continuous and progress >= .21:
            v = min(v,.010)
        raw = 2*v*lateral_target/(local[0]**2+lateral_target**2)
        omega = max(-d['maximum_angular_rad_s'], min(d['maximum_angular_rad_s'], raw))
        legacy = lidar_corridor(scan, now, clock_ns, v, omega, self.config)
        use_sweep = continuous and route.uses_verified_sweep(progress)
        if use_sweep:
            safety = self._arbitrate_traffic(legacy, scan, now, clock_ns, v, omega,
                (x,y,heading), disagreement, route_landmark, route.width)
        else:
            safety = arbitrate_protection(legacy)
        if not safety['clear']:
            self.hold('PAUSED', safety['reason'])
            self.result['lidar'] = safety
            return self.result
        if continuous and not use_sweep and progress >= TRAFFIC_CHECKPOINT_M:
            if disagreement is None or self.linear > .010001:
                self.hold('PAUSED', 'Вход в участок B требует визуальной опоры и скорости не выше 0,010 м/с')
                return self.result
            sweep = self._traffic_sweep(scan, now, clock_ns, v, omega)
            if sweep['clear'] and self.linear > 0. and abs(self.angular-omega)>.0001:
                sweep = self._traffic_sweep(scan, now, clock_ns, v, self.angular)
            self.result['transition_sweep'] = sweep
            if not sweep['clear']:
                self.hold('PAUSED', 'Участок B: '+sweep['reason'])
                return self.result
        self.result['lidar'] = safety
        if self.requested:
            if self.start_path is None:
                self.start_path, self.start_clock = encoder['path_m'], clock_ns
            before_exit = stock and route.approach_end < route.end_arc
            if route.reached(progress, lateral, heading_error) and (before_exit or exit_observation is not None):
                reason = ('Граница проверенного подхода перед светофором; проезд не подтверждён'
                          if stock and route.continuous else 'Контрольная область достигнута; робот остановлен')
                self.hold('ROUTE_COMPLETE', reason)
                self.result.update(route_progress_m=progress, own_pose_xy_rad=[x,y,heading], lidar=safety)
                return self.result
            max_path, max_time = route.limits
            travelled = encoder['path_m'] if stock else encoder['path_m']-self.start_path
            if travelled >= max_path or clock_ns-self.start_clock >= max_time*1e9:
                self.hold('PAUSED', 'Достигнут предел испытательного маршрута')
                return self.result
        if waiting:
            self.state, self.reason = 'WAIT_SIGNAL','Ожидание подтверждённого зелёного сигнала'
            self.linear = self.angular = 0.
            self.last_clock = clock_ns
            self.result.update(state=self.state, reason=self.reason, following=False, v=0., omega=0.,
                               virtual_v=0., virtual_omega=0., valid_until=0., can_start=False,
                               transition_status='waiting_signal', transition_detail=self.reason)
            return self.result
        if self.requested:
            dt = 0. if self.last_clock is None else max(0., min(.2, (clock_ns-self.last_clock)*1e-9))
            for key, target, limit in (('linear', v, d['linear_acceleration_m_s2']),
                                       ('angular', omega, d['angular_acceleration_rad_s2'])):
                previous = getattr(self, key)
                setattr(self, key, previous+max(-limit*dt, min(limit*dt, target-previous)))
        self.last_clock = clock_ns
        state = 'FOLLOWING' if self.requested else 'READY'
        self.state, self.reason = state, 'Ключевые точки · колёсная одометрия и разметка'
        deadlines = dict(lane=lane['arrived']+d['camera_max_age_s'], lidar=scan['arrived']+d['lidar_max_age_s'],
                         encoder=encoder['arrived']+d['encoder_max_age_s'], command=now+d['lease_max_age_s'])
        if stock:
            deadlines['traffic_light'] = route_signal_until
        expiry_source = min(deadlines, key=deadlines.get)
        self.result.update(state=state, reason=self.reason, following=self.requested, enabled=True,
                           method='route_trial', visual_support=source, goal_xy=list(goal), route_progress_m=progress,
                           route_map=route.label if stock else 'Испытательная сцена',
                           route_section=route.section(progress) if stock else None,
                           route_limit_m=route.approach_end if stock else None,
                           route_preview=route.preview() if stock else [route.point(i*max(.65, route.limits[0])/26) for i in range(27)],
                           own_pose_xy_rad=[x,y,heading], lateral_error_m=lateral, heading_error_deg=math.degrees(heading_error),
                           exit_correction=self.route_exit_bias,
                           route_stop_reason=self.route_stop_reason,
                           virtual_v=v, virtual_omega=omega, control_raw_rad_s=raw, lidar=safety,
                           v=self.linear, omega=self.angular, can_start=self.good_frames >= d['minimum_good_frames'],
                           valid_until=deadlines[expiry_source], expiry_source=expiry_source)
        if continuous:
            self.result['transition_status'] = 'admitted' if self.requested else 'ready'
        return self.result

    def _traffic_sweep(self, scan, now, clock, speed, omega):
        from .curve_safety import swept_sector

        sample = scan.get('sweep_input')
        if sample is None or sample[0]['stamp_ns'] != scan.get('stamp_ns'):
            return dict(clear=False, reason='Нет полного синхронизированного LaserScan')
        rectangles = getattr(self, 'stock_collision', None)
        if rectangles is None:
            return dict(clear=False, reason='Нет collision-габарита робота')
        raw, transform = sample
        result = swept_sector(raw, transform, speed, omega/speed, now=now, clock_ns=clock,
                              gazebo_no_return=True, rectangles=rectangles, pose_allowance=.006)
        if not result['clear']:
            result['reason'] = 'Прогноз габарита: '+result['reason']
        return result

    def _arbitrate_traffic(self, legacy, scan, now, clock, speed, omega, pose, disagreement, landmark, width):
        from .curve_safety import arbitrate_protection, straight_static_clearance

        veto = None
        if (disagreement is None or abs(disagreement)>.008 or abs(pose[1])>.006 or
                abs(pose[2])>.035):
            veto = 'Участок B: поза и разметка не подтверждают боковой запас'
        elif self.linear>.010001 or speed>.01 or abs(omega)>.003 or abs(self.angular)>.003:
            veto = 'Участок B: превышена проверенная скорость или кривизна'
        if veto:
            return arbitrate_protection(legacy, verified=True, veto=veto)
        point = (landmark or {}).get('position_base_link_m')
        sigma = (landmark or {}).get('distance_uncertainty_m')
        if (not point or len(point)!=2 or not all(math.isfinite(t) for t in point) or
                sigma is None or not 0.<sigma<=.04 or not landmark.get('navigation_usable')):
            return arbitrate_protection(legacy, verified=True, veto='Участок B: нет метрического наблюдения светофора')
        if not hasattr(self,'_traffic_map'):
            path = pathlib.Path(__file__).resolve().parents[2]/'config/autorace_traffic_corridor.json'
            self._traffic_map = json.loads(path.read_text(encoding='utf-8'))
        traffic = self._traffic_map
        light = traffic['obstacles'][0]
        x,y,yaw = pose
        lx,ly,_ = light['sdf_pose_xy_yaw']
        ox,oy = traffic['axis_origin_world_m']
        c,s = math.cos(yaw),math.sin(yaw)
        vision_x,vision_y = ox+x+c*point[0]-s*point[1],oy+y+s*point[0]+c*point[1]
        if abs(vision_x-lx)>.07 or abs(vision_y-ly)>.06:
            return arbitrate_protection(legacy, verified=True, veto='Участок B: ориентир расходится с колёсной позой')
        boxes = [obstacle['bounds_route_xy_m'] for obstacle in traffic['obstacles']]
        target = self._traffic_sweep(scan,now,clock,speed,omega)
        if target['clear'] and abs(self.angular-omega)>.0001:
            target = self._traffic_sweep(scan,now,clock,speed,self.angular)
        if not target['clear']:
            return arbitrate_protection(legacy,target,verified=True)
        # Include age of the observation and the independently bounded command lease.
        horizon = .15 + speed*(.35+self.config.data['camera_max_age_s']) + speed*speed/(2*.03)
        envelope = traffic['coverage']
        if not (envelope['route_progress_m'][0]<=x<=envelope['route_progress_m'][1] and
                ox+x+horizon+.06+.04<=envelope['known_x_until_world_m']):
            return arbitrate_protection(legacy,verified=True,veto='Участок B: горизонт выходит за карту эксперимента')
        margins = [straight_static_clearance(self.stock_collision, pose, turn/speed, horizon, boxes,
                    width/2-.012, x_error=.04, y_error=.008) for turn in (omega,self.angular)]
        result = arbitrate_protection(legacy,target,verified=True,
                                     static_gap_m=min(min(m.values()) for m in margins))
        result['static_margins'] = margins
        return result
