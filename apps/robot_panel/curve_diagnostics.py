"""Opt-in Qt observer. It reads the panel's sensors and never arbitrates motion."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
import rospy
from cv_bridge import CvBridge
from PyQt5.QtCore import QPointF, QTimer
from PyQt5.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import QDialog, QLabel, QVBoxLayout, QWidget

from .curve_sensor_fusion import CurveFusion, lower_observation
from .front_lane_detection import FrontGroundProjection, detect_front_lane
from .lane_controller import LaneControllerConfig, lidar_corridor
from .lane_detection import LaneDetector
from .perspective_correction import PerspectiveCalibrations


class CurveObserver:
    def __init__(self):
        self.calibrations = PerspectiveCalibrations()
        self.bridge = CvBridge()
        self.detector = LaneDetector()
        self.fusion = CurveFusion()
        self.projection = None
        self.projection_key = None
        self.lidar_config = LaneControllerConfig.load()

    def _camera(self, camera, sample, info, buffer, clock_ns, epoch, timings, paint):
        if sample is None or info is None or buffer is None:
            return None
        _, message, arrived = sample
        stamp = message.header.stamp.to_nsec()
        metadata = dict(stamp_ns=stamp, arrived=arrived, epoch=epoch)
        now = time.monotonic()
        if clock_ns is None or not 0 <= now-arrived <= .6 or not 0 <= clock_ns-stamp <= 600000000:
            return dict(metadata, state="unavailable", reason="Нет свежего кадра")
        calibration = self.calibrations.get(camera)
        try:
            calibration.check_info(info)
            tf = calibration.tf
            measured = buffer.lookup_transform(tf["parent"], tf["child"], rospy.Time(0), rospy.Duration(0)).transform
            t, q = measured.translation, measured.rotation
            translation = (t.x, t.y, t.z)
            quaternion = (q.x, q.y, q.z, q.w)
            if camera == "front":
                key = translation, quaternion
                if self.projection is None or key != self.projection_key:
                    self.projection = FrontGroundProjection(info, dict(frame=tf["child"], translation=translation,
                                                                     quaternion=quaternion), calibration)
                    self.projection_key = key
                started = time.perf_counter()
                rgb = self.bridge.imgmsg_to_cv2(message, "rgb8")
                timings["front_decode_ms"] = (time.perf_counter()-started)*1000
                return detect_front_lane(rgb, self.projection, **metadata, clock_ns=clock_ns, now=now,
                                         lane_config=self.detector.config, diagnostics=False, profile=timings).result
            if (np.linalg.norm(np.asarray(translation)-tf["translation"]) > 1e-5 or
                    abs(np.dot(quaternion, tf["quaternion"])) < 1-1e-6):
                raise ValueError("TF нижней камеры отличается от калибровки")
        except Exception as error:
            return dict(metadata, state="unavailable", reason=str(error), tf_ok=False)
        started = time.perf_counter()
        rgb = self.bridge.imgmsg_to_cv2(message, "rgb8")
        timings["line_decode_ms"] = (time.perf_counter()-started)*1000
        started = time.perf_counter()
        bev, valid = calibration.warp(rgb)
        frame = self.detector.detect(bev, "line", "bev", valid, calibration.reference_x)
        timings["line_warp_detection_ms"] = (time.perf_counter()-started)*1000
        paint.append((dict(yellow=frame.yellow_mask, white=frame.white_mask), frame.roi_mask,
                      calibration.ppm, calibration.far_m, calibration.reference_x))
        return lower_observation(frame.result, ppm=calibration.ppm, far=calibration.far_m,
                                 reference_x=calibration.reference_x, tf_ok=True, **metadata)

    def analyze(self, snapshot, cameras):
        started = time.monotonic()
        cpu_started = time.thread_time()
        clock, epoch = snapshot["clock_ns"], snapshot["epoch"]
        if not snapshot["online"]:
            return dict(front=None, line=None, fusion=dict(state="unavailable", reason="Нет ROS или /clock"),
                        lidar=dict(clear=False, reason="Нет свежего лидара"), obstacle_points=[])
        timings = {"worker_wait_ms": (started-snapshot["submitted"])*1000}
        paint = []
        for name, sample in cameras.items():
            if sample:
                timings[name+"_arrival_to_start_ms"] = (started-sample[2])*1000
        front = None if snapshot["front_problem"] else self._camera(
            "front", cameras["front"], snapshot["info"].get("front"), snapshot["tf"], clock, epoch, timings, paint)
        line = self._camera("line", cameras["line"], snapshot["info"].get("line"), snapshot["tf"], clock, epoch, timings, paint)
        prefer_lower = bool(line and line.get("state") == "paired" and abs(line["curvature_m_inv"]) <= .8)
        fused = self.fusion.update(front, line, snapshot["encoder"], snapshot["history"], now=time.monotonic(),
                                   clock_ns=clock, epoch=epoch, prefer_lower=prefer_lower,
                                   lower_paint=paint[0] if paint else None)
        if snapshot["front_problem"]:
            fused["reason"] = snapshot["front_problem"]
        scan = snapshot["lidar"]
        lidar = lidar_corridor(scan, time.monotonic(), clock, 0., 0., self.lidar_config)
        scan_fresh = (scan.get("state") == "live" and scan.get("arrived") is not None and
                      time.monotonic()-scan["arrived"] <= .6)
        ready = time.monotonic()
        timings["worker_thread_cpu_ms"] = (time.thread_time()-cpu_started)*1000
        return dict(front=front, line=line, fusion=fused, lidar=lidar, timings=timings, ready=ready,
                    ready_clock_ns=rospy.Time.now().to_nsec(),
                    obstacle_points=scan.get("safety_points", []) if scan_fresh else [],
                    duration_ms=(ready-started)*1000)


class CurvePlot(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(560, 390)
        self.data = {}
        self.paint_ms = deque(maxlen=512)

    def paintEvent(self, event):
        began = time.perf_counter()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#121c28"))
        scale = min(self.width()/.90, self.height()/.82)

        def screen(x, y):
            return QPointF(self.width()/2-y*scale, self.height()*.92-x*scale)

        p.setPen(QPen(QColor("#364757"), 1))
        for x in (.0, .1, .2, .3, .4, .5, .6, .7):
            p.drawLine(screen(x, -.42), screen(x, .42))
            p.drawText(screen(x, .40), f"{x:.1f} м")
        for y in (-.4, -.3, -.2, -.1, 0, .1, .2, .3, .4):
            p.drawLine(screen(0., y), screen(.7, y))
        p.setPen(QPen(QColor("#dae2e8"), 2))
        p.drawEllipse(screen(0, 0), 4, 4)
        for key, color in (("front", "#f9b754"), ("line", "#6bc8fd"), ("fusion", "#85e7ba")):
            observation = self.data.get(key) or {}
            for name in (("center_m",) if key == "fusion" else ("left_m", "right_m")):
                xy = observation.get(name, [])
                p.setPen(QPen(QColor(color), 3 if key == "fusion" else 2))
                if key == "line":
                    for x, y in xy:
                        p.drawPoint(screen(x, y))
                elif xy:
                    p.drawPolyline(QPolygonF([screen(x, y) for x, y in xy]))
        p.setPen(QPen(QColor("#ff7981"), 3))
        for x, y in self.data.get("obstacle_points", []):
            if 0 <= x <= .7 and abs(y) <= .42:
                p.drawPoint(screen(x, y))
        p.end()
        self.paint_ms.append((time.perf_counter()-began)*1000)


class CurveAnalysisDialog(QDialog):
    def __init__(self, bridge, parent=None):
        super().__init__(parent)
        self.bridge = bridge
        self.setWindowTitle("Анализ тесного поворота")
        self.resize(790, 650)
        self.observer = None
        self.executor = None
        self.future = None
        self.recent = deque(maxlen=4)
        self.last_pair = None
        self.latest = {}
        self.last_shown = 0.
        layout = QVBoxLayout(self)
        self.status = QLabel("Ожидание датчиков · CURVE_BLOCKED")
        self.status.setWordWrap(True)
        self.detail = QLabel("Режим наблюдения")
        self.detail.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addWidget(self.detail)
        layout.addWidget(QLabel("Янтарный — фронт · голубой — нижняя · зелёный — согласованный центр · красный — лидар"))
        self.plot = CurvePlot(self)
        layout.addWidget(self.plot)
        self.timer = QTimer(self)
        self.timer.setInterval(80)
        self.timer.timeout.connect(self.refresh)

    def showEvent(self, event):
        if self.executor is None:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="curve-observer")
            self.observer = CurveObserver()
        self.timer.start()
        super().showEvent(event)

    def closeEvent(self, event):
        self.timer.stop()
        self.recent.clear()
        self.last_pair = None
        super().closeEvent(event)

    def dispose(self):
        self.close()
        if self.executor is not None:
            self.executor.shutdown(wait=False)
            self.executor = None

    def refresh(self):
        snapshot = self.bridge.curve_observation_snapshot()
        now = time.monotonic()
        clock = snapshot["clock_ns"]

        def fresh(stamp, arrived):
            return clock is not None and 0 <= clock-stamp <= 600000000 and 0 <= now-arrived <= .6

        if self.future is not None and self.future.done():
            try:
                candidate = self.future.result()
                fused = candidate.get("fusion", {})
                views = [candidate.get(key) for key in ("front", "line")]
                current = all(item is None or fresh(item["stamp_ns"], item["arrived"]) for item in views)
                if snapshot["online"] and fused.get("epoch") == snapshot["epoch"] and current:
                    self.latest = candidate
                    self._display(candidate)
                    self.last_shown = time.monotonic()
            except Exception as error:
                self._display(dict(fusion=dict(reason=str(error))))
            self.future = None
        obsolete = self.latest and (
            self.latest.get("fusion", {}).get("epoch") != snapshot["epoch"] or
            any(not fresh(item["stamp_ns"], item["arrived"])
                for item in (self.latest.get("front"), self.latest.get("line")) if item))
        if not snapshot["online"] or obsolete or now-self.last_shown > .6:
            self.latest = {}
            self._display(dict(fusion=dict(reason="Нет свежего результата наблюдения")))
        if not snapshot["online"]:
            return
        snapshot["lidar"] = (self.parent().last_snapshot or {}).get("lidar", {})
        cameras = {name: sample if sample and fresh(sample[1].header.stamp.to_nsec(), sample[2]) else None
                   for name, sample in snapshot["cameras"].items()}
        self.recent.append((snapshot["epoch"], cameras))
        if self.future is not None or not any(cameras.values()):
            return
        history = snapshot["history"]
        paired = all(cameras.values()) and bool(history) and snapshot["encoder"]["state"] == "active"
        choices = reversed(self.recent) if paired else [(snapshot["epoch"], cameras)]
        for epoch, inputs in choices:
            if epoch != snapshot["epoch"] or any(sample and not fresh(sample[1].header.stamp.to_nsec(), sample[2])
                                                  for sample in inputs.values()):
                continue
            key = tuple(inputs[name][0] if inputs[name] else -1 for name in ("front", "line"))
            old = self.last_pair[1] if self.last_pair and self.last_pair[0] == epoch else (-1, -1)
            if any(a >= 0 and a <= b for a, b in zip(key, old)):
                continue
            if paired:
                stamps = [sample[1].header.stamp.to_nsec() for sample in inputs.values() if sample]
                if len(stamps) != 2 or max(stamps) > history[-1][0]:
                    continue
            self.last_pair = (epoch, tuple(max(a, b) for a, b in zip(key, old)))
            snapshot["submitted"] = time.monotonic()
            self.future = self.executor.submit(self.observer.analyze, snapshot, inputs)
            break

    def _display(self, data):
        fusion = data.get("fusion", {})
        reasons = {"observed": "Камеры согласованы", "conflict": "Противоречие камер"}
        observed = reasons.get(fusion.get("state"), fusion.get("diagnostic_status") or "Недостоверно")
        self.status.setText(f"{observed} · CURVE_BLOCKED\n{fusion.get('reason', 'Нет данных')}")
        rows = []
        for key, name in (("front", "Фронтальная"), ("line", "Нижняя")):
            item = data.get(key) or {}
            arrived = item.get("arrived")
            age = "—" if arrived is None else f"{1000*(time.monotonic()-arrived):.0f} мс"
            rows.append(f"{name} · {item.get('state', 'нет данных')} · {age}")
        if fusion.get("state") == "observed":
            rows.append(f"Парный участок {fusion['observed_length_m']:.3f} м · "
                        f"κ {fusion['curvature_m_inv']:+.2f} м⁻¹ · Q {fusion['quality']:.2f}")
        fitted = (data.get("front") or {}).get("uncertainty", {}).get("fit_rms_m")
        residuals = fusion.get("discrepancy_m", {})
        if fitted is not None or residuals:
            fit_label = "—" if fitted is None else f"{fitted*1000:.1f} мм"
            gap_label = "—" if not residuals else f"{max(residuals.values())*1000:.1f} мм"
            rows.append(f"Остаток fit {fit_label} · расхождение камер {gap_label}")
        rows.append("Лидар · "+data.get("lidar", {}).get("reason", "нет данных"))
        rows.append("База расчёта дуги +14 мм · динамическая неопределённость и остаток не подтверждены")
        self.detail.setText("\n".join(rows))
        self.plot.data = data
        self.plot.update()
