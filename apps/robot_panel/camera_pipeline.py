"""Bounded camera state. Each instance is owned by one worker."""
import collections
import time

import numpy as np

from .image_processing import CAMERA_NAMES, MAX_PIXELS, DiagnosticTextBuffer, process_rgb, validate_rgb, display_rgb
from .image_rendering import render_image
from .perspective_correction import PerspectiveCalibrations, CalibrationError, mark_unavailable
from .lane_detection import LaneDetector, empty_result, draw_lane_overlay, LANE_STALE_SECONDS
from .object_detection import ObjectDetector, empty_objects
from .object_rendering import draw_objects, debug_image
from .navigation_rendering import draw_navigation

CAMERA_STALE_SECONDS = 3.0


class CameraPipeline:
    def __init__(self, cv_bridge, calibrations=None, lane_detector=None, object_detector=None):
        self.bridge = cv_bridge
        self.text = DiagnosticTextBuffer()
        self.cache = {}
        self.images = {}
        self.states = {}
        self.signatures = {}
        self.render_counts = collections.Counter()
        self.timings = {key: collections.deque(maxlen=120) for key in CAMERA_NAMES}
        self.measurement_timing = {}
        self.calibrations = calibrations if calibrations is not None else PerspectiveCalibrations()
        self.geometry = {}
        self.ground_observation = None
        self.comparisons = {}
        self.warp_counts = collections.Counter()
        self.lane_detector = lane_detector if lane_detector is not None else LaneDetector()
        self.lane_cache = {}
        self.lanes = {}
        self.lane_debug_images = {}
        self.detection_counts = collections.Counter()
        self.object_detector = object_detector if object_detector is not None else ObjectDetector()
        self.object_cache = None
        self.objects = empty_objects()
        self.object_debug = None
        self.object_detection_count = 0

    def _clear_objects(self, state, reason, sample=None):
        self.object_cache = self.object_debug = None
        self.object_detector.reset()
        self.objects = empty_objects(state, reason)
        if sample:
            self.objects.update(arrived=sample[2], source_version=sample[0])

    def measurement_cache(self, camera):
        return (self.cache.get(camera), self.geometry.get(camera), self.lane_cache.get(camera),
                self.object_cache if camera == 'front' else None)

    def reuse_measurement(self, camera, version, cache):
        """Share completed frame data without repeating image analysis for the display."""
        rgb, geometry, lane, objects = cache
        if rgb is not None and rgb[0] == version:
            self.cache[camera] = rgb
        if geometry is not None and geometry[0] == version:
            self.geometry[camera] = geometry
        if lane is not None and lane[0][0] == version:
            self.lane_cache[camera] = lane
        if objects is not None and objects[0][0] == version:
            self.object_cache = ((version, objects[0][1], id(self.object_detector)), objects[1])

    def process(self, camera, sample, settings, now, online=True, camera_info=None, tf_error=None,
                object_geometry_error=None, clock_ns=None, measurement_only=False, measure_ground=False):
        if camera not in CAMERA_NAMES:
            raise ValueError(camera)
        analyzing = settings.lane_enabled and settings.lane_camera == camera
        objects_enabled = settings.object_enabled and camera == 'front'
        if camera == 'front' and not objects_enabled:
            self._clear_objects('off', 'Распознавание выключено')
        stale_limit = min(LANE_STALE_SECONDS if analyzing else CAMERA_STALE_SECONDS,
                          self.object_detector.stale_seconds if objects_enabled else CAMERA_STALE_SECONDS)
        ros_stale = False
        if objects_enabled and sample and clock_ns is not None:
            delta = clock_ns-sample[1].header.stamp.to_nsec()
            ros_stale = delta > int(stale_limit*1e9) or delta < -200000000
        if not analyzing:
            self.lane_cache.pop(camera, None)
            self.lanes.pop(camera, None)
            self.lane_debug_images.pop(camera, None)
        if sample is None or not online or now-sample[2] > stale_limit or ros_stale:
            if camera == 'line':
                self.ground_observation = None
            if objects_enabled:
                self._clear_objects('waiting' if sample is None else 'stale',
                    'Нет данных камеры' if sample is None else 'Данные камеры устарели / нет связи', sample)
            self.images.pop(camera, None)
            self.cache.pop(camera, None)
            self.signatures.pop(camera, None)
            self.geometry.pop(camera, None)
            self.comparisons.pop(camera, None)
            self.lane_cache.pop(camera, None)
            self.lane_debug_images.pop(camera, None)
            if analyzing:
                self.lanes[camera] = dict(empty_result("stale" if sample else "waiting", "Нет свежих данных камеры", camera, settings.lane_source),
                                          arrived=sample[2] if sample else None)
            self.states[camera] = {"state": "waiting" if sample is None else "stale",
                "reason": "Ожидание камеры" if sample is None else "Нет свежих кадров / связи с ROS"}
            return
        version, message, arrived = sample
        mode = settings.mode_for(camera)
        requested = settings.perspective_for(camera)
        comparing = settings.comparison_camera == camera
        if not comparing:
            self.comparisons.pop(camera, None)
        info_key = None if camera_info is None else (camera_info.width, camera_info.height,
            camera_info.header.frame_id, camera_info.distortion_model, tuple(camera_info.K),
            tuple(camera_info.D), tuple(camera_info.P), tuple(camera_info.R))
        signature = (version, mode, settings.binary_threshold, settings.show_text, requested, comparing, info_key, tf_error, measure_ground,
                     analyzing, settings.lane_source if analyzing else None, settings.lane_overlay,
                     settings.lane_debug if analyzing else "", objects_enabled, settings.object_boxes,
                     settings.object_positions, settings.object_debug, object_geometry_error, settings.navigation_debug)
        if self.signatures.get(camera) == signature:
            return
        self.signatures[camera] = signature
        if camera == 'line':
            self.ground_observation = None
        started = time.monotonic()
        timing = dict(camera=camera, version=version, stamp_ns=message.header.stamp.to_nsec(),
                      arrived=arrived, started=started)
        self.measurement_timing[camera] = timing
        try:
            if self.cache.get(camera, (None,))[0] != version:
                if (message.width <= 0 or message.height <= 0 or message.width*message.height > MAX_PIXELS
                        or message.step <= 0 or len(message.data) < message.step*message.height):
                    raise ValueError("Неверные размеры/step или короткий буфер ROS Image")
                dtype, channels = self.bridge.encoding_to_dtype_with_channels(message.encoding)
                if message.step < message.width*channels*np.dtype(dtype).itemsize:
                    raise ValueError("Шаг строки меньше размера пикселей ROS Image")
                decoded = self.bridge.imgmsg_to_cv2(message, desired_encoding="rgb8")
                validate_rgb(decoded)
                if decoded.shape[:2] != (message.height, message.width):
                    raise ValueError("Размер декодированного кадра не соответствует ROS Image")
                rgb = np.array(decoded, copy=True, order="C")
                rgb.setflags(write=False)
                self.cache[camera] = (version, rgb)
                self.geometry.pop(camera, None)
                self.lane_cache.pop(camera, None)
            rgb = self.cache[camera][1]
            timing["decoded"] = time.monotonic()
            object_frame = None
            if objects_enabled:
                try:
                    if self.object_detector.error:
                        raise ValueError(self.object_detector.error)
                    object_signature = (version, object_geometry_error, id(self.object_detector))
                    if self.object_cache is None or self.object_cache[0] != object_signature:
                        object_frame = self.object_detector.detect(rgb, message.header.stamp.to_nsec(),
                            arrived, version, object_geometry_error)
                        self.object_cache = (object_signature, object_frame)
                        self.object_detection_count += 1
                    object_frame = self.object_cache[1]
                    self.objects = dict(object_frame.result, overlay_suppressed_bev=requested)
                    self.object_debug = dict(image=debug_image(rgb, object_frame), result=self.objects,
                        candidates=object_frame.candidates) if settings.object_debug and not measurement_only else None
                except Exception as error:
                    self._clear_objects('error', 'Ошибка распознавания объектов: {}'.format(error), sample)
            perspective = {"requested": requested, "applied": False, "state": "off",
                           "reason": "Коррекция выключена", "calibration_id": None,
                           "approximate": False, "valid_fraction": None}
            corrected, mask = None, None
            if measure_ground or requested or comparing or (analyzing and settings.lane_source == "bev"):
                try:
                    calibration = self.calibrations.get(camera)
                    calibration.check_info(camera_info)
                    if tf_error:
                        raise CalibrationError(tf_error)
                    if self.geometry.get(camera, (None,))[0] != version:
                        corrected, mask = calibration.warp(rgb)
                        self.geometry[camera] = (version, corrected, mask)
                        self.warp_counts[camera] += 1
                    _, corrected, mask = self.geometry[camera]
                    if measure_ground:
                        self.ground_observation = dict(source='/camera_line/image', calibration_id=calibration.identifier,
                            stamp_ns=message.header.stamp.to_nsec(), arrived=arrived, source_version=version,
                            ground=(corrected, mask, calibration))
                    perspective.update(calibration_id=calibration.identifier,
                        approximate=calibration.approximate, valid_fraction=float(mask.mean()))
                    if requested:
                        perspective.update(applied=True, state="on", reason=(
                            "Коррекция включена · приближённый BEV" if calibration.approximate else "Коррекция включена · плоскость дороги"))
                except CalibrationError as error:
                    perspective.update(state="no_calibration", reason=str(error)+"; исходная геометрия")
                except Exception as error:
                    perspective.update(state="error", reason="Ошибка преобразования: {}; исходная геометрия".format(error))
            base = corrected if perspective["applied"] else rgb
            if objects_enabled and object_frame is not None:
                self.objects = dict(object_frame.result, overlay_suppressed_bev=perspective['applied'])
            timing["projected"] = time.monotonic()
            lane_metadata = None
            if analyzing:
                analysis_rgb = corrected if settings.lane_source == "bev" else rgb
                frame = None
                try:
                    if analysis_rgb is None:
                        raise ValueError(perspective["reason"])
                    if self.lane_detector.error:
                        raise ValueError(self.lane_detector.error)
                    lane_signature = (version, settings.lane_source)
                    if self.lane_cache.get(camera, (None,))[0] != lane_signature:
                        frame = self.lane_detector.detect(analysis_rgb, camera, settings.lane_source,
                            mask if settings.lane_source == "bev" else None,
                            self.calibrations.get(camera).reference_x if settings.lane_source == "bev" else None,
                            timing=timing if measurement_only else None)
                        self.lane_cache[camera] = (lane_signature, frame)
                        self.detection_counts[camera] += 1
                    frame = self.lane_cache[camera][1]
                    coordinates_match = (settings.lane_source == "bev") == perspective["applied"]
                    overlay = settings.lane_overlay and coordinates_match
                    lane_metadata = dict(frame.result, source_version=version, arrived=arrived,
                        stamp_ns=message.header.stamp.to_nsec(),
                        pixels_per_metre=getattr(self.calibrations.get(camera), 'ppm', None) if settings.lane_source == 'bev' else None,
                        ground_far_m=getattr(self.calibrations.get(camera), 'far_m', None) if settings.lane_source == 'bev' else None,
                        calibration_id=perspective["calibration_id"] if settings.lane_source == "bev" else None,
                        approximate=camera == "front", overlay_on_main=overlay,
                        display_geometry_matches=coordinates_match)
                    if settings.lane_debug and not measurement_only:
                        if settings.lane_debug in ("yellow", "white"):
                            debug = getattr(frame, settings.lane_debug+"_mask")
                        elif settings.lane_debug == "roi":
                            debug = draw_lane_overlay(display_rgb(process_rgb(analysis_rgb, mode, settings.binary_threshold)), frame, True, False)
                        else:
                            debug = draw_lane_overlay(analysis_rgb, frame, False, settings.lane_debug == "result")
                        debug = display_rgb(debug)
                        if settings.lane_source == "bev":
                            debug = mark_unavailable(debug, mask)
                        self.lane_debug_images[camera] = {"image": render_image(debug, (), False),
                            "mode": settings.lane_debug, "arrived": arrived, "source_version": version,
                            "result": lane_metadata}
                    else:
                        self.lane_debug_images.pop(camera, None)
                except Exception as error:
                    self.lane_cache.pop(camera, None)
                    self.lane_debug_images.pop(camera, None)
                    lane_metadata = dict(empty_result("blocked", "Анализ недоступен: {}".format(error), camera,
                                                       settings.lane_source), arrived=arrived, source_version=version)
                self.lanes[camera] = lane_metadata
            timing["measured"] = time.monotonic()
            if measurement_only:
                return
            processed = process_rgb(base, mode, settings.binary_threshold)
            rendered = processed
            cached = self.lane_cache.get(camera)
            if cached and lane_metadata and lane_metadata.get('display_geometry_matches') and (
                    settings.lane_overlay or settings.navigation_debug):
                rendered = draw_lane_overlay(display_rgb(processed), cached[1])
            rendered = mark_unavailable(display_rgb(rendered), mask) if perspective["applied"] else rendered
            stamp_ns = message.header.stamp.to_nsec()
            # Stage 1 prepares a text-only buffer; stage 2 reads it while rendering.
            self.text.prepare(camera, mode, message.width, message.height, version,
                              stamp_ns, settings.binary_threshold)
            diagnostic_text = self.text.read(camera)
            if perspective["applied"]:
                diagnostic_text += ("BEV: "+perspective["calibration_id"], "Штриховка: нет исходных данных")
            image = render_image(rendered, diagnostic_text, settings.show_text)
            if settings.navigation_debug and lane_metadata and lane_metadata.get('display_geometry_matches'):
                image = draw_navigation(image, lane_metadata)
            if objects_enabled and object_frame is not None and not perspective['applied']:
                image = draw_objects(image, self.objects, settings.object_boxes, settings.object_positions, settings.show_text)
            if comparing:
                self.comparisons[camera] = {"before": render_image(rgb, (), False),
                    "after": render_image(mark_unavailable(corrected, mask), (), False) if corrected is not None else None,
                    "source_version": version, "arrived": arrived, "perspective": dict(perspective),
                    "calibration_id": perspective["calibration_id"], "camera": camera}
            elapsed_ms = (time.monotonic()-started)*1000
            timing["rendered"] = time.monotonic()
            self.timings[camera].append(elapsed_ms)
            self.render_counts[camera] += 1
            self.images[camera] = {"image": image, "stamp": stamp_ns*1e-9, "arrived": arrived,
                "width": image.width(), "height": image.height(), "version": self.render_counts[camera],
                "source_version": version, "source_encoding": message.encoding, "mode": mode,
                "threshold": settings.binary_threshold, "show_text": settings.show_text,
                "diagnostic_text": diagnostic_text, "processed_channels": 1 if processed.ndim == 2 else 3,
                "processing_ms": elapsed_ms, "perspective": perspective, "lane": lane_metadata,
                "objects": self.objects if objects_enabled else None}
            self.states[camera] = {"state": "live", "reason": "Кадры обрабатываются", "arrived": arrived}
        except Exception as error:
            if objects_enabled:
                self._clear_objects('camera_error', 'Ошибка камеры: {}'.format(error), sample)
            # A bad frame from one camera must not stop the other camera or the ROS worker.
            self.images.pop(camera, None)
            self.cache.pop(camera, None)
            self.geometry.pop(camera, None)
            self.comparisons.pop(camera, None)
            self.lane_cache.pop(camera, None)
            self.lane_debug_images.pop(camera, None)
            if analyzing:
                self.lanes[camera] = dict(empty_result("error", "Ошибка данных камеры: {}".format(error), camera,
                                                     settings.lane_source), arrived=arrived, source_version=version)
            self.states[camera] = {"state": "error", "reason": "Ошибка изображения: {}".format(error), "arrived": arrived}
