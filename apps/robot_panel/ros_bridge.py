"""ROS callbacks buffer data; a worker converts images; Qt consumes one latest snapshot."""
import collections
import math
import os
import threading
import time
import xmlrpc.client
import cv2
from dataclasses import replace

import rospy
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image, Imu, JointState, LaserScan
from rosgraph_msgs.msg import Clock
from PyQt5.QtCore import QThread, pyqtSignal

from .telemetry import odometry_readings, quaternion_yaw, wheel_angles
from .control import ControlConfig, ManualControl
from .command_pump import CommandPump
from .encoder_odometry import EncoderOdometry, RelativeComparison
from .encoder_sync import EncoderSynchronizer
from .lidar_processing import LidarProcessor, GROUP_SIZES
from .lidar_ros import LidarTf
from .image_processing import ImageSettings
from .camera_pipeline import CameraPipeline
from .lane_detection import empty_result
from .original_route import OriginalRoute
from .route_trial import RouteTrial
from .object_detection import empty_objects
from .lane_controller import LaneController
from .landmark_localization import LandmarkLocalizer
from .autorace_mission import MissionController, confirmed_direction
from .teaching_mission import TeachingMission
from .stock_mission import StockMission
from .curve_safety import collision_rectangles

TOPICS = {"front": ("/camera/image", Image), "line": ("/camera_line/image", Image),
          "scan": ("/scan", LaserScan), "joints": ("/joint_states", JointState),
          "odom": ("/odom", Odometry)}
STALE_SECONDS = 3.0


def uses_route_worker(route):
    return isinstance(route, OriginalRoute) or isinstance(route, RouteTrial) and route.control_y is not None


class TimeoutTransport(xmlrpc.client.Transport):
    def make_connection(self, host):
        connection = super().make_connection(host)
        connection.timeout = 0.2
        return connection


def master_online():
    try:
        with xmlrpc.client.ServerProxy(os.environ.get("ROS_MASTER_URI", "http://localhost:11311"),
                                      transport=TimeoutTransport()) as proxy:
            return proxy.getPid("/robot_panel_probe")[0] == 1
    except Exception:
        return False


class RosBridge(QThread):
    event = pyqtSignal(str, str)

    def __init__(self, parent=None, control_config=None):
        super().__init__(parent)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._raw = {}
        self._times = {key: collections.deque(maxlen=120) for key in TOPICS}
        self._counts = collections.Counter()
        self._snapshot = None
        self._subscribers = []
        self._bridge = CvBridge()
        self.control = ManualControl(control_config or ControlConfig.load())
        self.command_pump = None
        self._master_ok = False
        self._master_checked = 0.0
        self._clock_stamp = None
        self._clock_progress = None
        self._gui_heartbeat = time.monotonic()
        self._estimator_lock = threading.RLock()
        self.encoder_odometry = EncoderOdometry()
        self.comparison = RelativeComparison()
        self.encoder_sync = EncoderSynchronizer(self.encoder_odometry)
        self._lidar_lock = threading.RLock()
        self.lidar_processor = LidarProcessor()
        self.lidar_tf = None
        self._lidar_group = 1
        self._lidar_version = 0
        self.clock_diagnostics = collections.deque(maxlen=20)
        self.encoder_timing_trace = collections.deque(maxlen=2400)
        self._last_clock_trace = 0.0
        self._image_settings = ImageSettings()
        self._camera_info = {}
        self.camera_pipeline = CameraPipeline(self._bridge)
        self._object_optics_problem = None
        self.navigation = LaneController()
        self.localization = LandmarkLocalizer()
        self.mission = MissionController()
        self.course_mission = None
        self._course_imu = None
        self._mission_objects = {}
        self._mission_lane = {}
        self._navigation_debug = False
        self._navigation_last_input = None
        self._navigation_publishers_ok = False
        self._navigation_publishers_checked = 0.
        self.loop_timings = collections.deque(maxlen=120)
        self.stock_timing = collections.deque(maxlen=4000)
        self.stock_camera_received = collections.deque(maxlen=4000)
        self.stock_front_arrived = None
        self._stock_signal = (None, None, None, 0)
        self._stock_display = {}

    def set_image_options(self, front_mode=0, line_mode=0, binary_threshold=127, show_text=False):
        with self._lock:
            self._image_settings = replace(self._image_settings, front_mode=front_mode, line_mode=line_mode,
                                           binary_threshold=binary_threshold, show_text=show_text)

    def set_localization_options(self, enabled=False, initial_pose=None):
        # Diagnostic-only; never writes odometry, TF or the command interface.
        self.localization.configure(enabled, initial_pose)
        if enabled:
            with self._lock:
                self._image_settings = replace(self._image_settings, object_enabled=True)

    def localization_snapshot(self):
        return self.localization.snapshot()

    def set_perspective_options(self, front=False, line=False):
        with self._lock:
            self._image_settings = replace(self._image_settings, front_perspective=front, line_perspective=line)

    def set_comparison_camera(self, camera=""):
        with self._lock:
            self._image_settings = replace(self._image_settings, comparison_camera=camera)

    def set_lane_options(self, enabled=False, camera="line", source="bev", overlay=True):
        with self._lock:
            self._image_settings = replace(self._image_settings, lane_enabled=enabled, lane_camera=camera,
                                           lane_source=source, lane_overlay=overlay)

    def set_lane_debug(self, mode=""):
        with self._lock:
            self._image_settings = replace(self._image_settings, lane_debug=mode)

    def set_object_options(self, enabled=False, boxes=True, positions=True, debug=False):
        with self._lock:
            self._image_settings = replace(self._image_settings, object_enabled=enabled,
                object_boxes=boxes, object_positions=positions, object_debug=debug)

    def set_navigation_options(self, enabled=False, camera='line', source='bev', debug=False):
        # All source/mode changes revoke the previous command atomically.
        with self.control.lock:
            if self.course_mission is not None and self.course_mission.enabled:
                return False
            if self.mission.enabled:
                self.mission.hold('PAUSED', 'Изменены настройки навигации; подготовьте миссию заново')
                self.navigation.hold('PAUSED',self.mission.reason)
                self.control.reset()
                if self.command_pump is not None: self.command_pump.zero_now()
                return False
            self.navigation.configure(enabled, camera, source)
            self.control.set_mode('autonomous' if enabled else 'manual')
            self._navigation_debug = debug
            if self.command_pump is not None: self.command_pump.zero_now()
        self.set_navigation_debug(debug)

    def set_navigation_debug(self, enabled):
        self._navigation_debug = bool(enabled)
        with self._lock:
            self._image_settings = replace(self._image_settings, navigation_debug=bool(enabled))

    def start_following(self):
        with self.control.lock:
            if self.mission.enabled: return False
            if self.control.mode != 'autonomous' or self.control.estop or not self.control.ready:
                return False
            return self.navigation.start(now=time.monotonic())

    def arm_isolated_route(self, route):
        if rospy.get_param('/navigation_fixture', False) is not True:
            return False
        if route.control_y is not None and rospy.get_param('/lab1_teaching_track', False) is not True:
            return False
        with self.control.lock:
            if (self.mission.enabled or self.navigation.requested or not self.navigation.enabled or
                    self.control.mode != 'autonomous' or self.control.estop or
                    (self.navigation.camera, self.navigation.source) != ('line', 'bev')):
                return False
            self.navigation.hold('PAUSED', 'Проверка датчиков испытательного маршрута')
            self.control.reset()
            self.navigation.route_trial = route
            self.command_pump.zero_now()
            return True

    def arm_original_route(self, stage='A'):
        try:
            if (rospy.get_param('/autorace_stock_route_start', False) is not True or
                    rospy.get_param('/navigation_fixture', True) or rospy.get_param('/lab1_teaching_track', True)):
                return False, 'Требуется штатный мир с исходной позой'
            route = OriginalRoute.load(stage)
            if stage=='swept_trial' and rospy.get_param('/autorace_static_sweep_trial', False) is not True:
                return False, 'Габаритный эксперимент требует отдельного запуска штатной сцены'
            if not route.enabled_for_trial:
                return False, 'Этап ещё не допущен к движению'
            if route.continuous:
                collision = collision_rectangles(rospy.get_param('/robot_description', ''))
                if len(collision) != 6:
                    return False, 'Collision-габарит штатного Burger не подтверждён'
        except (OSError, ValueError, KeyError, rospy.ROSException) as error:
            return False, 'Не удалось загрузить маршрут: {}'.format(error)
        encoder = self.encoder_snapshot()
        with self.control.lock:
            if self.mission.enabled or self.navigation.requested:
                return False, 'Сначала остановите текущую миссию или следование'
            # Preparation only publishes zero. The autonomous publisher check
            # starts after the mode switch and is required before Start.
            if self.command_pump is None or self.control.estop:
                return False, 'Проверьте подключение к ROS и состояние аварийного стопа'
            if self.control.mode!='autonomous' or (self.navigation.camera,self.navigation.source)!=('line','bev'):
                return False, 'Требуется автоматический режим и камера разметки / BEV'
            if (not encoder.get('stationary') or encoder.get('revision')!=0 or
                    encoder.get('path_m',1)>.01 or abs(encoder.get('heading_deg',90))>2):
                return False, 'Требуется неподвижный робот в исходной колёсной позе'
            if stage=='swept_trial':
                self.set_localization_options(True, (.8,-1.747,0.))
            self.navigation.hold('PAUSED','Проверка датчиков и светофора AutoRace 2020')
            self.control.reset()
            self.navigation.route_trial = route
            if route.continuous:
                self.navigation.stock_collision = collision
            self.stock_front_arrived = None
            self._stock_signal = (None, None, None, 0)
            pose = [encoder['x'], encoder['y']+route.initial_y, math.radians(encoder['heading_deg'])]
            progress, _, _, goal, _ = route.target(*pose)
            self.navigation.result.update(method='route_trial', route_map=route.label,
                own_pose_xy_rad=pose, route_progress_m=progress, goal_xy=goal, route_preview=route.preview(),
                route_section=route.section(progress), route_limit_m=route.approach_end,
                route_curve_start_m=route.curve_start, route_curve_end_m=route.end_arc)
            self.command_pump.zero_now()
            return True, route.label+' подготовлен. Пуск отдельной кнопкой.'

    def stop_following(self):
        with self.control.lock:
            if self.mission.enabled: self.mission.hold('PAUSED', 'Пауза оператором')
            self.navigation.hold('PAUSED', 'Остановлено оператором; для продолжения нажмите Начать')
            self.control.reset()
            if self.command_pump is not None: self.command_pump.zero_now()

    def release_emergency_stop(self):
        with self.control.lock:
            self.control.release_estop()
            if self.navigation.enabled:
                self.navigation.hold('PAUSED', 'Авария сброшена; нажмите Начать после проверки датчиков')

    def navigation_snapshot(self):
        with self.control.lock:
            result = dict(self.navigation.result)
            if 'route_curve_start_m' in result:
                result['front_arrived'] = self.stock_front_arrived
            return result

    def mission_snapshot(self, diagnostic=False, *, include_track=True):
        with self.control.lock:
            if self.course_mission is not None:
                now = time.monotonic()
                with self._lock:
                    clock = round(self._clock_stamp*1e9) if self._clock_stamp is not None else None
                items = self.mission._fresh_objects(self._mission_objects, now, clock)
                report = self.course_mission.diagnostic(self.mission._signal(items, 'TRAFFIC_LIGHT'), diagnostic and include_track)
                report['result']['can_prepare'] = self._course_stationary(now)
                return report if diagnostic else report['result']
            return self.mission.diagnostic() if diagnostic else self.mission.snapshot()

    def prepare_mission(self, initial_pose=None):
        encoder = self.encoder_snapshot()
        with self.control.lock:
            stationary = encoder.get('stationary') if self.course_mission is None else self._course_stationary(time.monotonic())
            if self.control.estop or not self.control.ready or not stationary:
                return False
            if isinstance(self.course_mission, StockMission):
                with self._lock:
                    wheel = self._raw.get('odom')
                reading = odometry_readings(wheel[1]) if wheel is not None else {}
                x, y, yaw = (reading.get(key) for key in ('x', 'y', 'heading_deg'))
                seed = initial_pose or self.course_mission.config['initial_robot']
                if (None in (x, y, yaw) or math.hypot(x, y) > .035 or abs(yaw) > 6. or
                        math.dist(seed[:2], self.course_mission.config['initial_robot'][:2]) > .035 or
                        abs(seed[2]) > math.radians(6.)):
                    self.course_mission.stop('FAULT', 'Требуется неподвижный робот на штатной стартовой позиции')
                    return False
            self.control.set_mode('autonomous')
            if self.course_mission is None:
                self.navigation.configure(True, 'line', 'bev')
                self.mission.prepare()
                seed = initial_pose or self.mission.config.data['initial_pose_m_rad']
            else:
                self.navigation.configure(False)
                seed = initial_pose or self.course_mission.config['initial_robot']
                self.course_mission.reset(seed)
            if self.command_pump is not None: self.command_pump.zero_now()
        self.set_lane_options(True, 'line', 'bev', True)
        self.set_perspective_options(line=True)
        self.set_object_options(True)
        self.set_localization_options(True, seed)
        return True

    def start_mission(self):
        with self.control.lock:
            if self.control.estop or not self.control.ready: return False
            return (self.course_mission or self.mission).start()

    def pause_mission(self):
        with self.control.lock:
            if self.course_mission is not None:
                self.course_mission.stop('PAUSED', 'Остановлено оператором')
            self.mission.hold('PAUSED', 'Пауза оператором; продолжение только отдельным запуском')
            self.navigation.hold('PAUSED', 'Пауза миссии')
            self.control.reset()
            if self.command_pump is not None: self.command_pump.zero_now()

    def stop_mission(self):
        with self.control.lock:
            if self.course_mission is not None:
                self.course_mission.stop()
            self.mission.stop(); self.navigation.configure(False)
            self.control.set_mode('manual')
            if self.command_pump is not None: self.command_pump.zero_now()

    def _object_geometry_error(self, info):
        detector = self.camera_pipeline.object_detector
        if detector.error:
            return detector.error
        if self._object_optics_problem:
            return self._object_optics_problem
        c = detector.config.data['calibration']
        if info is None or [info.width, info.height] != c['source_size'] or info.header.frame_id.lstrip('/') != c['reported_frame']:
            return 'Нет согласованного CameraInfo фронтальной камеры'
        try:
            actual = self.lidar_tf.buffer.lookup_transform('base_link', c['optical_frame'],
                rospy.Time(0), rospy.Duration(0)).transform
            t, q = actual.translation, actual.rotation
            if sum((a-b)**2 for a, b in zip((t.x, t.y, t.z), c['translation_base_link_m'])) > 1e-8:
                return 'Изменён TF камеры; нужна калибровка объектов'
            from tf.transformations import quaternion_from_euler
            expected = quaternion_from_euler(*c['optical_rpy_rad'])
            if abs(sum(a*b for a,b in zip((q.x, q.y, q.z, q.w), expected))) < 1-1e-6:
                return 'Изменена ориентация камеры TF'
        except Exception:
            return 'Нет TF камеры; положение объектов неизвестно'
        return None

    def _receive_camera_info(self, message, camera):
        with self._lock:
            self._camera_info[camera] = message

    def _camera_tf_error(self, key):
        try:
            calibration = self.camera_pipeline.calibrations.get(key)
        except ValueError:
            return None  # The pipeline reports the config error with its camera name.
        try:
            expected = calibration.tf
            actual = self.lidar_tf.buffer.lookup_transform(expected["parent"], expected["child"],
                                                          rospy.Time(0), rospy.Duration(0)).transform
            t, q = actual.translation, actual.rotation
            distance = sum((a-b)**2 for a,b in zip((t.x, t.y, t.z), expected["translation"]))**.5
            alignment = abs(sum(a*b for a,b in zip((q.x, q.y, q.z, q.w), expected["quaternion"])))
            if distance > 1e-5 or alignment < 1-1e-6:
                return "Изменено положение камеры TF; нужна новая калибровка"
        except Exception:
            return "Нет TF камеры; показана исходная геометрия"
        return None

    def image_options(self):
        with self._lock:
            return self._image_settings

    def set_lidar_group(self, size):
        if size not in GROUP_SIZES:
            raise ValueError(size)
        with self._lock:
            self._lidar_group = size

    def _lidar_snapshot(self, sample, online, rate, *, sweep=False):
        with self._lidar_lock:
            with self._lock:
                clock_ns = int(round(self._clock_stamp*1e9)) if self._clock_stamp is not None else None
                group = self._lidar_group
            if sample is not None:
                version, message, arrived = sample
                if version > self._lidar_version:
                    self.lidar_processor.ingest(message, arrived, clock_ns)
                    self._lidar_version = version
            transform, error = None, None
            data = self.lidar_processor.data
            if data is not None and self.lidar_tf is not None:
                transform, error = self.lidar_tf.lookup(data)
            result = self.lidar_processor.snapshot(time.monotonic(), clock_ns, group,
                                                  transform, error, online, rate)
            # Safety is independent of display grouping and 400x400 clipping.
            result['safety_points'] = [transform.xy(distance*math.cos(angle), distance*math.sin(angle))
                for _, distance, angle in data.valid_rays] if result['state'] == 'live' else []
            if (sweep and sample is not None and result['state']=='live' and
                    sample[1].header.stamp.to_nsec()==data.stamp_ns):
                result['sweep_input'] = (dict(result['metadata'], ranges=tuple(sample[1].ranges),
                    frame=data.frame_id, arrived=data.arrived, stamp_ns=data.stamp_ns), transform)
            return result

    def encoder_snapshot(self):
        with self._estimator_lock:
            now = time.monotonic()
            self.encoder_sync.expire(now)
            result = self.encoder_odometry.snapshot(now)
            result["comparison"] = self.comparison.snapshot(now)
            result["sync"] = self.encoder_sync.snapshot(now)
            if result["state"] != "error" and result["sync"]["pending"]:
                result["reason"] = "Ожидание подтверждения /clock: {} сообщений".format(result["sync"]["pending"])
        with self.control.lock:
            result["can_set_origin"] = (result["stationary"] and
                not result["sync"]["pending"] and self.control.command() == (0.0, 0.0) and not self._stop_event.is_set())
        return result

    def set_encoder_origin(self, x=0.0, y=0.0, heading_deg=0.0, zero=False):
        # Keep the command state locked through the stationary check and re-anchoring.
        with self.control.lock:
            if self.control.command() != (0.0, 0.0) or self._stop_event.is_set():
                accepted, reason = False, "Сначала остановите движение и вращение"
            else:
                with self._estimator_lock:
                    self.encoder_sync.expire(time.monotonic())
                    if self.encoder_sync.pending:
                        accepted, reason = False, "Сначала дождитесь подтверждения энкодеров через /clock"
                    else:
                        accepted, reason = self.encoder_odometry.set_origin(
                            x, y, heading_deg, time.monotonic(), zero=zero)
                    if accepted:
                        self.comparison.reset()
        self.event.emit(reason, "info" if accepted else "warning")
        return accepted

    def request_stop(self):
        self.control.set_ready(False, "Панель закрывается")
        if self.command_pump is not None:
            self.command_pump.stop()
        self._stop_event.set()

    def gui_heartbeat(self):
        with self._lock:
            self._gui_heartbeat = time.monotonic()

    def emergency_stop(self):
        with self.control.lock:
            if self.course_mission is not None and self.course_mission.enabled:
                self.course_mission.stop('EMERGENCY_STOP', 'Аварийный стоп')
            if self.mission.enabled: self.mission.hold('EMERGENCY_STOP', 'Аварийный стоп; требуется сброс и подготовка')
            self.control.emergency_stop()
            self.navigation.hold('EMERGENCY_STOP', 'Аварийный стоп')
            if self.command_pump is not None:
                self.command_pump.zero_now()
        self.event.emit("АВАРИЙНЫЙ СТОП: обе команды обнулены", "warning")

    def set_mode(self, mode):
        with self.control.lock:
            if mode == 'manual' and self.course_mission is not None and self.course_mission.enabled:
                self.course_mission.stop()
            if self.mission.enabled: self.mission.stop()
            self.control.set_mode(mode)
            if mode == 'manual': self.navigation.configure(False)
            else: self.navigation.hold('PAUSED', 'Выберите источник и включите следование')
            if self.command_pump is not None:
                self.command_pump.zero_now()

    def _clock(self, message):
        arrived = time.monotonic()
        stamp_ns = message.clock.to_nsec()
        # Update the clock and estimator epoch atomically with encoder callbacks.
        with self._estimator_lock:
            with self._lock:
                if self.encoder_sync.clock_ns is None or stamp_ns > self.encoder_sync.clock_ns:
                    self._clock_progress = arrived
                self._clock_stamp = stamp_ns*1e-9
            poses, reset = self.encoder_sync.on_clock(stamp_ns, arrived)
            if reset:
                self.comparison.reset()
            self._record_encoder_results(poses)
            if reset or arrived-self._last_clock_trace >= .02:
                self.encoder_timing_trace.append({"kind": "clock", "stamp_ns": stamp_ns,
                    "arrival_wall": arrived, "handled_wall": time.monotonic(), "reset": reset})
                self._last_clock_trace = arrived
        if reset:
            self.control.set_ready(False, "Время симуляции сброшено")
            with self._lidar_lock:
                self.lidar_processor.reset()
                with self._lock:
                    self._raw.pop("scan", None)
                    self._lidar_version = self._counts['scan']

    def _record_encoder_results(self, poses):
        for stamp, pose, processed_at in poses:
            self.comparison.add("encoder", stamp, pose, processed_at)
            self.localization.add_odometry(stamp, pose, self.encoder_odometry.revision)

    def _update_navigation_command(self, lane, encoder, lidar, clock_ns, measured_route=None, pipeline=None):
        """Same freshness/quality controller, also called before optional video.

        Re-reading a lane never confirms an extra frame. The controller checks
        both time domains and caps the lease at the actual source arrivals.
        """
        with self.control.lock:
            if self.course_mission is not None and self.course_mission.enabled:
                return dict(self.navigation.result)
            active = self.navigation.route_trial
            if (measured_route is None and uses_route_worker(active)) or (
                    measured_route is not None and active is not measured_route):
                return dict(self.navigation.result)
            now = time.monotonic()
            route = {}
            if active is not None:
                pipeline = pipeline if pipeline is not None else self.camera_pipeline
                cached = pipeline.lane_cache.get('line')
                if cached and cached[0] == (lane.get('source_version'), 'bev'):
                    route['route_paint'] = cached[1]
                if isinstance(measured_route, OriginalRoute):
                    objects = pipeline.objects
                    self.stock_front_arrived = objects.get('arrived')
                    candidates = [o for o in self.mission._fresh_objects(objects,now,clock_ns)
                                  if o.get('type')=='TRAFFIC_LIGHT']
                    self._stock_signal_args(measured_route, objects, candidates, route)
                    if measured_route.stage=='swept_trial' and len(candidates)==1:
                        route['route_landmark'] = candidates[0]
            result = self.navigation.update(lane,encoder,lidar,time.monotonic(),clock_ns,
                ready=self.control.ready and self._navigation_publishers_ok,estop=self.control.estop,**route)
            allow_mission = True
            if self.mission.enabled:
                decision = self.mission.update(result,encoder,self._mission_objects,self.localization_snapshot(),
                    now,clock_ns,self.control.ready and self._navigation_publishers_ok,self.control.estop)
                allow_mission = decision['intent']=='lane' and now < decision['valid_until']
                if allow_mission and not self.navigation.requested:
                    if self.navigation.start(now):
                        result = self.navigation.update(lane,encoder,lidar,now,clock_ns,
                            ready=self.control.ready and self._navigation_publishers_ok,estop=self.control.estop)
                    else:
                        self.mission.hold('PAUSED','Регулятор не принял запуск'); allow_mission=False
                if not allow_mission and self.navigation.requested:
                    self.navigation.hold('PAUSED', 'Миссия: '+self.mission.reason)
                    result = self.navigation.result
                    self.control.reset()
                    if self.command_pump is not None: self.command_pump.zero_now()
            if allow_mission and result['state']=='FOLLOWING' and self.control.mode=='autonomous':
                self.control.set_automatic(result['v'],result['omega'],result['valid_until'])
            elif self.control.mode=='autonomous':
                self.control.automatic_authorized=False
            return dict(result)

    def _stock_signal_args(self, stock_route, objects, candidates, route):
        if len(candidates)!=1:
            self._stock_signal = (objects.get('stamp_ns'), None, None, 0)
            return
        light = candidates[0]
        color = light.get('state')
        stamp, track = objects.get('stamp_ns'), light.get('track_id')
        old_stamp, old_track, old_color, count = self._stock_signal
        if stamp is None or (old_stamp is not None and stamp<old_stamp):
            self._stock_signal = (None, None, None, 0)
            return
        if stamp!=old_stamp:
            count = count+1 if color==old_color and track==old_track else 1
            self._stock_signal = (stamp, track, color, count)
        if stock_route.continuous and color in ('red','yellow','green'):
            route['route_signal'] = 'pending_green' if color=='green' and count<3 else color
            route['route_signal_until'] = objects['arrived']+self.mission.config.data['limits']['source_age_s']
        elif color=='green' and light.get('consecutive_frames',0)>=3:
            route['route_signal_until'] = objects['arrived']+self.mission.config.data['limits']['source_age_s']

    def _run_route_navigation(self):
        """Measure and decide for mapped routes outside the display loop."""
        route = None
        pipeline = None
        last_stamps = {}
        while not self._stop_event.is_set():
            started = time.monotonic()
            if self.course_mission is not None and self.course_mission.enabled:
                self._tick_course_mission()
                self._stop_event.wait(max(0., .08-(time.monotonic()-started)))
                continue
            with self.control.lock:
                active = self.navigation.route_trial
            if not uses_route_worker(active):
                route = None
                self._stop_event.wait(.04)
                continue
            if active is not route:
                route, last_stamps = active, {}
                pipeline = CameraPipeline(self._bridge)
            with self._lock:
                settings = self._image_settings
            try:
                if started-self._navigation_publishers_checked > .5:
                    self._check_navigation_publishers()
                for key in (('line', 'front') if isinstance(route, OriginalRoute) else ('line',)):
                    with self._lock:
                        sample, info = self._raw.get(key), self._camera_info.get(key)
                        clock_ns = round(self._clock_stamp*1e9) if self._clock_stamp is not None else None
                        online = self._master_ok
                    if sample is None:
                        continue
                    stamp = sample[1].header.stamp.to_nsec()
                    if stamp <= last_stamps.get(key, -1):
                        continue
                    last_stamps[key] = stamp
                    pipeline.process(key, sample, settings, time.monotonic(), online, camera_info=info,
                        tf_error=self._camera_tf_error(key) if key == 'line' else None,
                        object_geometry_error=self._object_geometry_error(info) if key == 'front' else None,
                        clock_ns=clock_ns, measurement_only=True)
                    timing = pipeline.measurement_timing.get(key)
                    if timing is not None and timing['version'] == sample[0]:
                        self.stock_timing.append(dict(timing))
                    if isinstance(route, OriginalRoute):
                        self._decide_route_navigation(route, pipeline)
                    with self._lock:
                        self._stock_display[key] = (route, sample, pipeline.measurement_cache(key))
                if isinstance(route, RouteTrial):
                    # Recheck newer scan and wheel data between camera frames. The
                    # original frame still caps the deadline and counts only once.
                    self._decide_route_navigation(route, pipeline)
            except Exception as error:
                with self.control.lock:
                    if self.navigation.route_trial is route:
                        self.navigation.hold('FAULT','Ошибка измерения маршрута: {}'.format(error))
                        self.control.reset()
            self._stop_event.wait(max(0., .035-(time.monotonic()-started)))

    def _tick_course_mission(self):
        now = time.monotonic()
        if now-self._navigation_publishers_checked > .5:
            self._check_navigation_publishers()
        with self._lock:
            raw_odom, raw_scan = self._raw.get('odom'), self._raw.get('scan')
            raw_imu = self._course_imu
            clock = round(self._clock_stamp*1e9) if self._clock_stamp is not None else None
            online = self._master_ok
        lidar = self._lidar_snapshot(raw_scan, online, 0., sweep=True)
        if lidar.get('sweep_input'):
            raw, transform = lidar['sweep_input']
            clear = []
            for index, distance in enumerate(raw['ranges']):
                if distance == math.inf:
                    bearing = raw['angle_min']+index*raw['angle_increment']
                    clear.append(transform.xy(raw['range_max']*math.cos(bearing), raw['range_max']*math.sin(bearing)))
            lidar['clear_endpoints'] = clear
        odometry = None
        if raw_odom is not None and now-raw_odom[2] <= .60 and clock is not None:
            _, message, _ = raw_odom
            if -200000000 <= clock-message.header.stamp.to_nsec() <= 600000000:
                reading = odometry_readings(message)
                if all(reading[key] is not None for key in ('x','y','heading_deg','linear','angular')):
                    odometry = ((reading['x'], reading['y'], math.radians(reading['heading_deg'])),
                                abs(reading['linear']) < .002 and abs(reading['angular']) < .008)
        with self.control.lock:
            if not self.course_mission.enabled:
                return
            ready = (self.control.ready and self._navigation_publishers_ok and not self.control.estop and clock is not None and
                     lidar.get('arrived') is not None and now-lidar['arrived'] <= .60 and
                     -200000000 <= clock-lidar['stamp_ns'] <= 600000000)
            objects = self.mission._fresh_objects(self._mission_objects, now, clock)
            options = {}
            if isinstance(self.course_mission, StockMission):
                heading = None
                if odometry is not None and raw_imu is not None and now-raw_imu[1] <= .30:
                    imu = raw_imu[0]
                    if (imu.orientation_covariance[0] >= 0. and
                            abs(imu.header.stamp.to_nsec()-raw_odom[1].header.stamp.to_nsec()) <= 250000000):
                        heading = quaternion_yaw(imu.orientation)
                ready = ready and heading is not None
                options['heading'] = heading
                source = self._mission_objects
                ttl = self.mission.config.data['limits']['source_age_s']
                direction = confirmed_direction(source, now, clock, ttl)
                if direction:
                    objects.append({'type': direction})
                arrived, stamp = source.get('arrived'), source.get('stamp_ns')
                if (clock is not None and stamp is not None and arrived is not None and
                        0 <= now-arrived <= ttl and -200000000 <= clock-stamp <= ttl*1e9):
                    objects.extend(obj for obj in source.get('objects', [])
                                   if obj['type'] in ('PARKING', 'STOP', 'TUNNEL', 'BARRIER') and
                                   obj.get('validity') == 'detected_position_unknown' and
                                   obj.get('consecutive_frames', 0) >= 2 and obj.get('quality', 0.) >= .72)
            lane = self._mission_lane
            if (lane.get('calibration_id') != 'autorace-ground-v1/line' or lane.get('arrived') is None or
                    not 0 <= now-lane['arrived'] <= .60 or clock is None or lane.get('stamp_ns') is None or
                    not -200000000 <= clock-lane['stamp_ns'] <= 600000000):
                lane = None
            try:
                linear, angular = self.course_mission.update(odometry, lidar, objects, clock, ready, lane, **options)
            except (ValueError, KeyError, RuntimeError) as error:
                self.course_mission.stop('FAULT', f'Ошибка обработки датчиков: {error}')
                linear, angular = 0., 0.
            if linear or angular:
                expires = min(time.monotonic()+.22, lidar['arrived']+.60, raw_odom[2]+.60)
                if raw_imu is not None and options:
                    expires = min(expires, raw_imu[1]+.30)
                self.control.set_automatic(linear, angular, expires)
            else:
                self.control.reset()

    def _course_stationary(self, now):
        with self._lock:
            sample = self._raw.get('odom')
        if sample is None or now-sample[2] > .6:
            return False
        twist = sample[1].twist.twist
        return abs(twist.linear.x) < .002 and abs(twist.angular.z) < .008

    def _decide_route_navigation(self, route, pipeline):
        lane = pipeline.lanes.get('line')
        if lane is None:
            return
        started = time.monotonic()
        with self._lock:
            scan = self._raw.get('scan')
            online = self._master_ok
        lidar = self._lidar_snapshot(scan, online, 0., sweep=isinstance(route, OriginalRoute) and route.continuous)
        encoder = self.encoder_snapshot()
        with self._lock:
            clock_ns = round(self._clock_stamp*1e9) if self._clock_stamp is not None else None
        evaluated = time.monotonic()
        result = self._update_navigation_command(lane, encoder, lidar, clock_ns, route, pipeline)
        self.stock_timing.append(dict(decision=time.monotonic(), evaluated=evaluated, started=started,
            clock_ns=clock_ns, scan_stamp_ns=lidar.get('stamp_ns'), encoder_stamp_ns=encoder.get('stamp_ns'),
            lane_stamp_ns=lane.get('stamp_ns'), lane_arrived=lane.get('arrived'),
            front_arrived=pipeline.objects.get('arrived'), scan_arrived=lidar.get('arrived'),
            encoder_arrived=encoder.get('arrived'), state=result['state'], reason=result['reason'],
            valid_until=result.get('valid_until'), expiry_source=result.get('expiry_source'),
            visual_support=result.get('visual_support')))

    def _basic_control_gate(self, connections):
        now = time.monotonic()
        with self._lock:
            master = self._master_ok
            master_checked = self._master_checked
            clock = self._clock_progress
            heartbeat = self._gui_heartbeat
            odom = self._raw.get("odom")
        config = self.control.config
        if self._stop_event.is_set():
            return False, "Панель закрывается"
        if not master or now-master_checked > 0.9:
            return False, "Нет связи с ROS Master"
        if not connections:
            return False, "Нет контроллера /cmd_vel"
        if now-heartbeat > config.gui_timeout_s:
            return False, "Интерфейс не отвечает"
        if clock is None or now-clock > config.clock_timeout_s:
            return False, "Симуляция на паузе / нет /clock"
        if odom is None or now-odom[2] > config.odometry_timeout_s:
            return False, "Нет свежей одометрии"
        return True, "Ручное управление готово"

    def _control_gate(self, connections):
        ready, reason = self._basic_control_gate(connections)
        if self.course_mission is not None and self.course_mission.enabled:
            if self.course_mission.running and (not self._navigation_publishers_ok or time.monotonic()-self._navigation_publishers_checked > 1.5):
                return False, 'Не подтверждён единственный издатель /cmd_vel'
            return ready, reason
        # The publisher rechecks live estimator/scan clocks independently of slow
        # camera work. Expired camera leases cannot revive without explicit Start.
        if self.control.mode == 'autonomous' and self.navigation.enabled:
            encoder = self.encoder_snapshot()
            now = time.monotonic()
            with self._lock:
                scan = self._raw.get('scan')
                camera = self._raw.get(self.navigation.camera)
                front = self._raw.get('front')
            if self.navigation.config:
                config = self.navigation.config.data
                if encoder['state'] != 'active' or encoder.get('age_s') is None or encoder['age_s'] > config['encoder_max_age_s']:
                    ready, reason = False, 'Недостоверна собственная одометрия'
                elif scan is None or now-scan[2] > config['lidar_max_age_s']:
                    ready, reason = False, 'Нет свежего лидара'
                elif camera is None or now-camera[2] > config['camera_max_age_s']:
                    ready, reason = False, 'Нет свежей камеры навигации'
                if self.mission.enabled and (front is None or now-front[2] > self.mission.config.data['limits']['source_age_s']):
                    ready, reason = False, 'Нет свежей фронтальной камеры миссии'
            with self.control.lock:
                if not self._navigation_publishers_ok or now-self._navigation_publishers_checked > 1.5:
                    ready, reason = False, 'Не подтверждён единственный издатель /cmd_vel'
                if not ready and self.mission.enabled and self.mission.pending_start:
                    self.mission.hold('FAULT' if encoder['state'] != 'active' else 'PAUSED',reason)
                if not ready and self.navigation.requested:
                    if self.mission.enabled: self.mission.hold('FAULT' if encoder['state'] != 'active' else 'PAUSED', reason)
                    self.navigation.hold('FAULT' if encoder['state'] != 'active' else 'PAUSED', reason)
                    self.control.reset()
                elif self.navigation.requested and self.control.automatic_authorized and now >= self.control.automatic_until:
                    if uses_route_worker(self.navigation.route_trial):
                        self.stock_timing.append(dict(expired=now, valid_until=self.control.automatic_until,
                            expiry_source=self.navigation.result.get('expiry_source')))
                    if self.mission.enabled: self.mission.hold('PAUSED','Истёк срок команды; нужен явный запуск')
                    self.navigation.hold('PAUSED', 'Истёк срок команды; нажмите Начать')
                    self.control.reset()
                if self.mission.enabled and self.mission.intent=='lane' and now>=self.mission.valid_until:
                    self.mission.hold('PAUSED','Истёк срок решения миссии; нужен явный запуск')
                    self.navigation.hold('PAUSED',self.mission.reason); self.control.reset()
        return ready, reason

    def _check_navigation_publishers(self):
        try:
            with xmlrpc.client.ServerProxy(os.environ.get('ROS_MASTER_URI','http://localhost:11311'),
                                          transport=TimeoutTransport()) as proxy:
                response = proxy.getSystemState(rospy.get_name())
            nodes = [node for topic, publishers in response[2][0] if topic == '/cmd_vel' for node in publishers]
            self._navigation_publishers_ok = response[0] == 1 and nodes == [rospy.get_name()]
        except Exception:
            self._navigation_publishers_ok = False
        self._navigation_publishers_checked = time.monotonic()

    def take_snapshot(self):
        # Only a pointer exchange under the mutex; no ROS calls or conversions in GUI.
        with self._lock:
            result, self._snapshot = self._snapshot, None
        return result

    def curve_observation_snapshot(self):
        """Copy inputs for the optional observer without changing any controller."""
        now = time.monotonic()
        with self._estimator_lock:
            clock, epoch = self.encoder_sync.clock_ns, self.encoder_sync.epochs
            encoder = self.encoder_odometry.snapshot(now)
            history = sorted(self.comparison.buffers["encoder"].items())
            encoder.update(epoch=epoch, history_revision=encoder["revision"])
            with self._lock:
                online = (self._master_ok and self._clock_progress is not None and
                          now-self._clock_progress <= .6)
                return dict(cameras={key: self._raw.get(key) for key in ("front", "line")},
                            info=dict(self._camera_info), clock_ns=clock, epoch=epoch, encoder=encoder,
                            history=history, online=online, front_problem=self._object_optics_problem,
                            tf=self.lidar_tf.buffer if self.lidar_tf else None)

    def _receive(self, message, key):
        now = time.monotonic()
        with self._lock:
            self._counts[key] += 1
            self._raw[key] = (self._counts[key], message, now)
            self._times[key].append(now)
            if key in ('line','front') and uses_route_worker(self.navigation.route_trial):
                self.stock_camera_received.append(dict(camera=key, version=self._counts[key],
                    stamp_ns=message.header.stamp.to_nsec(), arrived=now))
        # All wheel samples go through the bounded synchronizer, independently of video.
        if key in ("joints", "odom"):
            with self._estimator_lock:
                clock_ns = self.encoder_sync.clock_ns
                stamp = message.header.stamp.to_nsec()
                if key == "joints":
                    self.encoder_timing_trace.append({"kind": "joints", "stamp_ns": stamp,
                        "arrival_wall": now, "handled_wall": time.monotonic(), "clock_ns": clock_ns,
                        "ahead_ns": stamp-clock_ns if clock_ns is not None else None,
                        "names": tuple(message.name), "positions": tuple(message.position)})
                    if clock_ns is not None and stamp-clock_ns > 200000000:
                        try:
                            internal_clock = rospy.Time.now().to_nsec()
                        except rospy.exceptions.ROSInitException:
                            internal_clock = None
                        self.clock_diagnostics.append({"joint_ns": stamp, "callback_clock_ns": clock_ns, "arrival_wall": now,
                                                       "ros_clock_ns": internal_clock})
                    self._record_encoder_results(self.encoder_sync.submit(
                        message.name, message.position, stamp, now))
                else:
                    reading = odometry_readings(message)
                    pose = (reading["x"], reading["y"],
                            math.radians(reading["heading_deg"]) if reading["heading_deg"] is not None else None)
                    self.comparison.add("ros", stamp, pose, now)

    def _receive_course_imu(self, message):
        with self._lock:
            self._course_imu = (message, time.monotonic())

    def run(self):
        initialized = False
        processed = {}
        readings = {}
        health_previous = {}
        master_previous = None
        master = False
        next_probe = 0.0
        previous_control_gate = None
        previous_encoder_state = None
        previous_lidar_state = None
        previous_perspective = {}
        previous_lane = None
        previous_objects = None
        previous_navigation = None
        stock_worker = None
        last_stock_render = 0.
        try:
            # Small frames do not need a native OpenCV thread pool competing with ROS/Qt.
            cv2.setNumThreads(1)
            while not self._stop_event.is_set():
                now = time.monotonic()
                loop_started = now
                if now >= next_probe:
                    master = master_online()
                    with self._lock:
                        self._master_ok = master
                        self._master_checked = time.monotonic()
                    next_probe = now + 0.5
                    if master != master_previous:
                        self.event.emit("ROS Master доступен" if master else "Нет связи с ROS Master; ожидаю подключение",
                                        "info" if master else "warning")
                        master_previous = master
                if master and not initialized:
                    # init_node is deliberately outside the GUI thread and cannot own signals.
                    rospy.init_node("robot_instrument_panel", anonymous=True, disable_signals=True)
                    description = rospy.get_param('/robot_description', '')
                    if rospy.get_param('/lab1_teaching_track', False) is True:
                        self.localization = LandmarkLocalizer(teaching=True)
                        self.course_mission = TeachingMission()
                    elif (rospy.get_param('/autorace_full_route_trial', False) is True and
                          rospy.get_param('/autorace_stock_route_start', False) is True):
                        self.course_mission = StockMission(collision_rectangles(description))
                    # Establish the time reference before high-volume image subscriptions.
                    self._subscribers.append(rospy.Subscriber("/clock", Clock, self._clock,
                        queue_size=1, buff_size=1024, tcp_nodelay=True))
                    if isinstance(self.course_mission, StockMission):
                        self._subscribers.append(rospy.Subscriber("/imu", Imu, self._receive_course_imu,
                            queue_size=1, tcp_nodelay=True))
                    self.lidar_tf = LidarTf()
                    self._object_optics_problem = self.camera_pipeline.object_detector.check_description(description)
                    for key, topic in (("front", "/camera/camera_info"), ("line", "/camera_line/camera_info")):
                        self._subscribers.append(rospy.Subscriber(topic, CameraInfo, self._receive_camera_info,
                            callback_args=key, queue_size=1))
                    for key, (topic, kind) in TOPICS.items():
                        self._subscribers.append(rospy.Subscriber(topic, kind, self._receive,
                            callback_args=key, queue_size=64 if key == "joints" else 1,
                            buff_size=2**16 if key == "joints" else 2**23, tcp_nodelay=key == "joints"))
                    self.command_pump = CommandPump(self.control, self._control_gate)
                    self.command_pump.start()
                    stock_worker = threading.Thread(target=self._run_route_navigation, name='route-navigation', daemon=True)
                    stock_worker.start()
                    initialized = True
                    self.event.emit("ROS готов. Ручной издатель /cmd_vel запущен с нулевой командой.", "info")
                with self._lock:
                    raw = dict(self._raw)
                    times = {key: list(values) for key, values in self._times.items()}
                    counts = dict(self._counts)
                    image_settings = self._image_settings
                    camera_info = dict(self._camera_info)
                    camera_clock_ns = int(round(self._clock_stamp*1e9)) if self._clock_stamp is not None else None
                new_scan = None
                for key, (version, message, arrived) in raw.items():
                    if key in ("front", "line"):
                        continue
                    if processed.get(key) == version:
                        continue
                    processed[key] = version
                    if key == "joints":
                        readings["wheels"] = wheel_angles(message)
                    elif key == "odom":
                        readings["odom"] = odometry_readings(message)
                    elif key == "scan":
                        new_scan = (version, message, arrived)
                previous_images = {key: data["version"] for key,data in self.camera_pipeline.images.items()}
                display_route = self.navigation.route_trial
                stock_active = isinstance(display_route, OriginalRoute)
                route_worker_active = uses_route_worker(display_route)
                render_stock = route_worker_active and now-last_stock_render >= .25
                measure_marking = self.localization.marking_active()
                if render_stock:
                    last_stock_render = now
                # Make a fresh lane/safety decision BEFORE optional front-camera
                # object work. A second decision after it consumes new lidar and
                # encoder data. This bounds the command gap by each stage rather
                # than the SUM of two occasionally slow camera pipelines.
                order=(image_settings.lane_camera, 'front' if image_settings.lane_camera=='line' else 'line') if self.navigation.enabled else ('front','line')
                for key in order:
                    if route_worker_active and not render_stock:
                        break
                    reuse_route_measurement = route_worker_active and (stock_active or key == 'line')
                    with self._lock:
                        camera_sample=self._raw.get(key)
                        camera_clock_ns=int(round(self._clock_stamp*1e9)) if self._clock_stamp is not None else None
                        prepared = self._stock_display.get(key) if reuse_route_measurement else None
                    if reuse_route_measurement:
                        if prepared is None or prepared[0] is not display_route:
                            continue
                        _, camera_sample, cache = prepared
                        self.camera_pipeline.reuse_measurement(key, camera_sample[0], cache)
                    measure_ground = key == 'line' and measure_marking
                    tf_error = self._camera_tf_error(key) if (measure_ground or image_settings.perspective_for(key) or
                        image_settings.comparison_camera == key or (image_settings.lane_enabled and
                        image_settings.lane_camera == key and image_settings.lane_source == "bev")) and initialized else None
                    self.camera_pipeline.process(key, camera_sample, image_settings, time.monotonic(), master,
                        camera_info=camera_info.get(key), tf_error=tf_error,
                        object_geometry_error=self._object_geometry_error(camera_info.get(key))
                            if key == 'front' and image_settings.object_enabled and initialized else None,
                        clock_ns=camera_clock_ns, measure_ground=measure_ground)
                    if initialized and self.navigation.enabled and not route_worker_active and key==image_settings.lane_camera:
                        if time.monotonic()-self._navigation_publishers_checked>.5:self._check_navigation_publishers()
                        with self._lock:
                            fresh_scan=self._raw.get('scan')
                            early_clock=int(round(self._clock_stamp*1e9)) if self._clock_stamp is not None else None
                        early_sample=None
                        if fresh_scan is not None and (new_scan is not None or fresh_scan[0]!=processed.get('scan')):
                            early_sample=fresh_scan;processed['scan']=fresh_scan[0];new_scan=None
                        early_lidar=self._lidar_snapshot(early_sample,master,0.)
                        early_lane=self.camera_pipeline.lanes.get(image_settings.lane_camera,empty_result('waiting','Ожидание анализа',image_settings.lane_camera,image_settings.lane_source))
                        self._update_navigation_command(early_lane,self.encoder_snapshot(),early_lidar,early_clock)
                images = self.camera_pipeline.images
                for key, data in images.items():
                    status = data["perspective"]
                    state = (status["state"], status["reason"])
                    if previous_perspective.get(key) != state:
                        self.event.emit("{}: {}".format(key, status["reason"]),
                                        "warning" if status["state"] in ("error", "no_calibration") else "info")
                        previous_perspective[key] = state
                now = time.monotonic()
                health = {}
                for key, (topic, kind) in TOPICS.items():
                    age = now - raw[key][2] if key in raw else None
                    rate_samples = [t for t in times[key] if now-t <= 4]
                    rate = ((len(rate_samples)-1)/(rate_samples[-1]-rate_samples[0])
                            if len(rate_samples) > 1 and rate_samples[-1] > rate_samples[0] else 0.0)
                    state = "live" if master and age is not None and age < STALE_SECONDS else (
                            "waiting" if age is None else "stale")
                    if key in ("front", "line"):
                        state = self.camera_pipeline.states.get(key, {}).get("state", "waiting")
                    health[key] = {"state": state, "age": age, "rate_hz": rate,
                                   "topic": topic, "count": counts.get(key, 0), "type": kind._type}
                    if health_previous.get(key) != state:
                        text = {"live": "данные поступают", "waiting": "ожидание данных", "stale": "данные устарели",
                                "error": "ошибка изображения"}[state]
                        if state == "error":
                            text = self.camera_pipeline.states[key]["reason"]
                        self.event.emit("{} — {}".format(topic, text), "info" if state == "live" else "warning")
                        health_previous[key] = state
                payload = {"master": master, "initialized": initialized, "health": health,
                           "readings": dict(readings), "images": dict(images),
                           "changed_images": [key for key,data in images.items() if previous_images.get(key) != data["version"]],
                           "camera_states": dict(self.camera_pipeline.states), "image_settings": image_settings,
                           "comparisons": dict(self.camera_pipeline.comparisons),
                           "lane": self.camera_pipeline.lanes.get(image_settings.lane_camera,
                               empty_result("waiting" if image_settings.lane_enabled else "off",
                                   "Ожидание анализа" if image_settings.lane_enabled else "Детектор выключен",
                                   image_settings.lane_camera, image_settings.lane_source)),
                           "lane_debug": self.camera_pipeline.lane_debug_images.get(image_settings.lane_camera),
                           "objects": dict(self.camera_pipeline.objects),
                           "object_debug": self.camera_pipeline.object_debug,
                           "node": rospy.get_name() if initialized else None}
                lane_state = (payload["lane"]["camera"], payload["lane"]["source"], payload["lane"]["state"])
                if previous_lane != lane_state:
                    self.event.emit("Разметка: "+payload["lane"]["reason"],
                        "info" if lane_state[-1] in ("off", "detected") else "warning")
                    previous_lane = lane_state
                payload["control"] = self.control.snapshot()
                object_state = (payload['objects']['state'], tuple(sorted((o['type'], o['state'], o['validity']) for o in payload['objects']['objects'])))
                if object_state != previous_objects:
                    self.event.emit('Объекты: '+payload['objects']['reason'], 'warning' if object_state[0] in ('error', 'camera_error', 'stale') else 'info')
                    previous_objects = object_state
                if initialized and self.navigation.enabled and not route_worker_active and time.monotonic()-self._navigation_publishers_checked > .5:
                    self._check_navigation_publishers()
                # Scan callbacks continue during camera work. Consume the latest
                # scan here, rather than the one copied before that work, so a
                # valid safety decision does not inherit avoidable video latency.
                with self._lock:
                    latest_scan = self._raw.get('scan')
                if latest_scan is not None and (new_scan is not None or latest_scan[0] != processed.get('scan')):
                    new_scan = latest_scan
                    processed['scan'] = latest_scan[0]
                payload["lidar"] = self._lidar_snapshot(new_scan, master, health["scan"]["rate_hz"])
                payload["encoder"] = self.encoder_snapshot()
                # Camera work may take >200ms. Never compare the freshly updated
                # encoder against the clock captured BEFORE that work.
                with self._lock:
                    navigation_clock_ns = int(round(self._clock_stamp*1e9)) if self._clock_stamp is not None else None
                navigation = (self.navigation_snapshot() if route_worker_active else
                    self._update_navigation_command(payload['lane'], payload['encoder'], payload['lidar'], navigation_clock_ns))
                payload['navigation']=navigation
                # Independent pose representation, after command-critical work.
                # Image observations and synchronized wheel history.
                payload['localization'] = self.localization.update(payload['objects'], payload['encoder'],
                    time.monotonic(), navigation_clock_ns, self.camera_pipeline.ground_observation if measure_marking else None)
                with self.control.lock:
                    self._mission_objects = payload['objects']
                    self._mission_lane = payload['lane']
                    payload['mission'] = self.mission_snapshot()
                nav_state = (navigation['state'], navigation['reason'], navigation.get('region', {}).get('type'))
                if nav_state != previous_navigation:
                    self.event.emit('Навигация: {} · {}'.format(navigation['state'], navigation['reason']),
                        'info' if navigation['state'] in ('DISABLED', 'READY', 'FOLLOWING') else 'warning')
                    previous_navigation = nav_state
                lidar_state = payload["lidar"]["state"]
                if lidar_state != previous_lidar_state:
                    self.event.emit("Лидар: " + payload["lidar"]["reason"],
                                    "info" if lidar_state == "live" else "warning")
                    previous_lidar_state = lidar_state
                encoder_state = (payload["encoder"]["state"], payload["encoder"]["revision"])
                if encoder_state != previous_encoder_state:
                    self.event.emit("Собственная одометрия: " + payload["encoder"]["reason"],
                                    "info" if encoder_state[0] == "active" else "warning")
                    previous_encoder_state = encoder_state
                current_gate = (payload["control"]["ready"], payload["control"]["reason"])
                if current_gate != previous_control_gate:
                    self.event.emit("Управление: " + current_gate[1], "info" if current_gate[0] else "warning")
                    previous_control_gate = current_gate
                with self._lock:
                    # Coalesce snapshots: a slow UI never accumulates a queue of old frames.
                    self._snapshot = payload
                if initialized and rospy.is_shutdown():
                    break
                elapsed = time.monotonic()-loop_started
                self.loop_timings.append(elapsed)
                # Ten-Hz budget includes camera work. Adding 100ms AFTER a heavy
                # frame unnecessarily consumed the command's safety lease.
                self._stop_event.wait(max(0., .1-elapsed))
        except Exception as error:
            self.event.emit("Ошибка ROS-потока: {}".format(error), "error")
        finally:
            self._stop_event.set()
            if self.command_pump is not None:
                self.command_pump.stop()
                self.command_pump.join(timeout=1.5)
            if stock_worker is not None:
                stock_worker.join(timeout=1.5)
            for subscriber in self._subscribers:
                subscriber.unregister()
            if self.lidar_tf is not None:
                self.lidar_tf.close()
            if initialized and not rospy.is_shutdown():
                rospy.signal_shutdown("Instrument panel closed")
