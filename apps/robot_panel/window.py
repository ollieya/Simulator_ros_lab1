import datetime
import time
import math

from PyQt5.QtCore import Qt, QTimer, QSize
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QMainWindow,
                            QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy,
                            QVBoxLayout, QWidget, QComboBox, QToolButton)

from .ros_bridge import RosBridge, TOPICS
from .theme import STYLE
from .odometry_widget import OdometryCard
from .lidar_widget import LidarView
from .lidar_processing import STALE_SECONDS as LIDAR_STALE_SECONDS
from .image_processing import MODE_NAMES
from .image_controls import ImageProcessingCard
from .camera_pipeline import CAMERA_STALE_SECONDS
from .image_comparison import ImageComparison
from .lane_controls import LaneAnalysisCard, LaneDebugDialog
from .lane_detection import empty_result, LANE_STALE_SECONDS
from .object_controls import ObjectCard, ObjectDebugDialog
from .object_detection import empty_objects
from .navigation_controls import NavigationCard
from .localization_controls import LocalizationCard, LocalizationDialog
from .mission_controls import MissionCard, MissionDialog
from .curve_diagnostics import CurveAnalysisDialog


def label(text, name=None):
    item = QLabel(text)
    if name:
        item.setObjectName(name)
    return item


def card(title, subtitle=None):
    frame = QFrame()
    frame.setObjectName("Card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(15, 14, 15, 14)
    layout.setSpacing(9)
    layout.setAlignment(Qt.AlignTop)
    layout.addWidget(label(title, "Section"))
    if subtitle:
        detail = label(subtitle, "Muted")
        detail.setWordWrap(True)
        layout.addWidget(detail)
    return frame, layout


class CollapsibleSection(QWidget):
    """Keep task controls available without filling the operator's screen."""
    def __init__(self, title, content, expanded=False):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        self.toggle = QToolButton()
        self.toggle.setText(title)
        self.toggle.setObjectName('SectionToggle')
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(expanded)
        layout.addWidget(self.toggle)
        layout.addWidget(content)
        self.content = content
        self.toggle.toggled.connect(self.set_expanded)
        self.set_expanded(expanded)

    def set_expanded(self, expanded):
        self.content.setVisible(expanded)
        self.toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)


class CameraView(QLabel):
    def __init__(self):
        super().__init__("Ожидание изображения…")
        self.setObjectName("Video")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(220, 160)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._image = None
        self.rendered_version = 0
        self.rendered_stamp = None
        self.render_count = 0

    def sizeHint(self):
        return QSize(320, 240)

    def set_image(self, data):
        if self.rendered_version == data["version"]:
            return
        self._image = data["image"]
        self.rendered_version = data["version"]
        self.rendered_stamp = data["stamp"]
        self.render_count += 1
        self.setText("")
        self._fit_height()
        self._scale_image()

    def invalidate(self, reason):
        self._image = None
        self.rendered_version = 0
        self.clear()
        self.setText(reason)
        self.setWordWrap(True)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_height()
        self._scale_image()

    def _fit_height(self):
        ratio = self._image.height()/self._image.width() if self._image is not None else 3/4
        target_height = max(160, round(self.width()*ratio))
        if self.height() != target_height:
            self.setFixedHeight(target_height)
            self.updateGeometry()

    def _scale_image(self):
        if self._image is not None:
            # QPixmap is created only in the GUI thread. Letterboxing preserves geometry.
            self.setPixmap(QPixmap.fromImage(self._image).scaled(
                self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


class PanelWindow(QMainWindow):
    def __init__(self, start_ros=True, control_config=None):
        super().__init__()
        self.setWindowTitle("Панель приборов")
        self.setMinimumSize(900, 680)
        self.resize(1360, 900)
        self.setStyleSheet(STYLE)
        self.last_snapshot = None
        self.refresh_count = 0
        self._closing = False
        self._mode = None
        self.values = {}
        self.camera_views = {}
        self.camera_details = {}
        self.status_labels = {}
        self.control_buttons = []

        root = QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(14, 12, 14, 10)
        outer.setSpacing(8)
        heading = QHBoxLayout()
        words = QVBoxLayout()
        words.setSpacing(4)
        words.addWidget(label("Панель приборов", "Title"))
        heading.addLayout(words, 1)
        self.ros_status = label("● ROS · ожидание", "Badge")
        safety_header = QVBoxLayout()
        safety_header.addWidget(self.ros_status, 0, Qt.AlignRight)
        self.estop_button = QPushButton("АВАРИЙНЫЙ СТОП")
        self.estop_button.setObjectName("Emergency")
        self.estop_button.setMinimumSize(205, 42)
        self.estop_button.clicked.connect(self._emergency_stop)
        safety_header.addWidget(self.estop_button)
        heading.addLayout(safety_header)
        outer.addLayout(heading)

        strip = QHBoxLayout()
        names = {"front": "Фронтальная", "line": "Разметка", "scan": "Лидар",
                 "joints": "Энкодеры", "odom": "Одометрия"}
        for key in TOPICS:
            badge = label("● {} · ожидание".format(names[key]), "Badge")
            badge.setToolTip(TOPICS[key][0])
            self.status_labels[key] = (badge, names[key])
            strip.addWidget(badge, 1)
        outer.addLayout(strip)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.body = QWidget()
        self.grid = QGridLayout(self.body)
        self.grid.setContentsMargins(0, 0, 4, 0)
        self.grid.setHorizontalSpacing(10)
        self.grid.setVerticalSpacing(8)
        self.grid.setAlignment(Qt.AlignTop)
        self.scroll.setWidget(self.body)
        workspace = QHBoxLayout()
        workspace.setSpacing(12)
        workspace.addWidget(self.scroll, 1)
        self.motion_scroll = QScrollArea()
        self.motion_scroll.setWidgetResizable(True)
        self.motion_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.motion_scroll.setMinimumWidth(360)
        self.motion_scroll.setMaximumWidth(440)
        self.motion_body = QWidget()
        self.motion_layout = QVBoxLayout(self.motion_body)
        self.motion_layout.setContentsMargins(0, 0, 4, 0)
        self.motion_layout.setSpacing(8)
        self.motion_layout.setAlignment(Qt.AlignTop)
        self.motion_layout.addWidget(label("Управление движением", "Section"))
        self.motion_scroll.setWidget(self.motion_body)
        workspace.addWidget(self.motion_scroll)
        outer.addLayout(workspace, 1)

        self.cameras = QWidget()
        cameras_layout = QHBoxLayout(self.cameras)
        cameras_layout.setContentsMargins(0, 0, 0, 0)
        cameras_layout.setSpacing(14)
        for key, title in (("front", "Фронтальная камера"), ("line", "Камера разметки")):
            frame, layout = card(title)
            frame.setToolTip(TOPICS[key][0])
            view = CameraView()
            self.camera_views[key] = view
            layout.addWidget(view, 1)
            detail = label("Нет кадров · без обработки", "Muted")
            detail.setWordWrap(True)
            self.camera_details[key] = detail
            layout.addWidget(detail)
            cameras_layout.addWidget(frame, 1)
        self.image_controls = ImageProcessingCard()
        self.lane_card = LaneAnalysisCard()
        self.object_card = ObjectCard()
        self.navigation_card = NavigationCard()
        self.bridge = RosBridge(self, control_config=control_config)
        initial = self.bridge.localization.map.data['initial_pose_m_rad'] if self.bridge.localization.map else [0,0,0]
        self.localization_card = LocalizationCard(initial)
        self._localization_map = self.bridge.localization.map
        self.mission_card = MissionCard()
        self.mission_dialog = MissionDialog(self.bridge,self)
        self.curve_dialog = CurveAnalysisDialog(self.bridge, self)
        self.mission_card.curve_analysis.clicked.connect(self.curve_dialog.show)
        self.navigation_card.experimental_layout.addWidget(self.mission_card.curve_analysis)
        self.mission_card.curve_analysis.show()
        self.mission_card.prepare_requested.connect(self._prepare_mission)
        self.mission_card.start_requested.connect(self.bridge.start_mission)
        self.mission_card.pause_requested.connect(self.bridge.pause_mission)
        self.mission_card.stop_requested.connect(self._stop_mission)
        self.mission_card.map_requested.connect(self.mission_dialog.show)
        self.localization_dialog = LocalizationDialog(self.bridge,self)
        self.localization_card.changed.connect(self._localization_changed)
        self.localization_card.diagnostic_requested.connect(self.localization_dialog.show)

        self.telemetry, telemetry_layout = card("Телеметрия", "Углы колёс: /joint_states. Штатная одометрия ROS: /odom.")
        metrics = QGridLayout()
        metrics.setSpacing(9)
        fields = [("left", "Левый энкодер", "рад"), ("right", "Правый энкодер", "рад"),
                  ("x", "X · ROS", "м"), ("y", "Y · ROS", "м"),
                  ("heading_deg", "Курс · ROS", "°"), ("linear", "Линейная скорость", "м/с"),
                  ("angular", "Угловая скорость", "рад/с")]
        for index, (key, title, unit) in enumerate(fields):
            widget = QFrame()
            widget.setStyleSheet("QFrame { background: #0e1827; border-radius: 9px; }")
            box = QVBoxLayout(widget)
            box.setContentsMargins(11, 9, 11, 9)
            box.setSpacing(3)
            box.addWidget(label(title, "Muted"))
            value = label("—", "Value")
            value.setObjectName("Value")
            self.values[key] = value
            box.addWidget(value)
            box.addWidget(label(unit, "Unit"))
            metrics.addWidget(widget, index//4, index%4)
        telemetry_layout.addLayout(metrics)
        self.encoder_card = OdometryCard()

        self.lidar_card, lidar_layout = card("2D-лидар", "/scan · локальные координаты робота")
        self.lidar_group_selector = QComboBox()
        self.lidar_group_selector.addItems(["Все точки", "Группировка 5", "Группировка 10"])
        lidar_layout.addWidget(self.lidar_group_selector)
        self.lidar_status = label("Ожидание /scan", "Muted")
        self.lidar_status.setWordWrap(True)
        lidar_layout.addWidget(self.lidar_status)
        self.lidar = LidarView()
        self.lidar.setToolTip("Вид сверху в base_link. Нос робота — вверх; жёлтая стрелка — команда хода, дуга — команда вращения.")
        lidar_layout.addWidget(self.lidar, 0, Qt.AlignHCenter)
        self.lidar_statistics = label("Корректных: — · На карте: —\nМин. дальность сканера: — · Частота: —", "Muted")
        self.lidar_statistics.setWordWrap(True)
        lidar_layout.addWidget(self.lidar_statistics)
        self.lidar_frame = label("TF: ожидание", "Muted")
        self.lidar_frame.setWordWrap(True)
        lidar_layout.addWidget(self.lidar_frame)
        self.lidar_card.setMinimumWidth(432)

        self.controls, controls_layout = card("Управление движением")
        self.mode_selector = QComboBox()
        self.mode_selector.addItems(["Ручное управление", "Следование по полосе"])
        self.mode_selector.currentIndexChanged.connect(self._change_mode)
        controls_layout.addWidget(self.mode_selector)
        self.command_display = label("v = 0.000 м/с   ·   ω = 0.000 рад/с", "Section")
        self.command_display.setWordWrap(True)
        controls_layout.addWidget(self.command_display)
        self.motion_display = label("stop / straight", "Muted")
        self.motion_display.setWordWrap(True)
        controls_layout.addWidget(self.motion_display)
        buttons = QGridLayout()
        self.motion_buttons, self.turn_buttons = {}, {}
        specs = [("↑ Вперёд", "motion", "forward"), ("↶ Влево", "turn", "left"),
                 ("■ Стоп", "motion", "stop"), ("Стоп вращения", "turn", "straight"),
                 ("↓ Назад", "motion", "backward"), ("↷ Вправо", "turn", "right")]
        for index, (title, group, state) in enumerate(specs):
            button = QPushButton(title)
            button.setEnabled(False)
            button.setCheckable(True)
            button.setToolTip("Состояние сохраняется после нажатия; компоненты v и ω независимы")
            button.clicked.connect(lambda checked=False, g=group, s=state: self._command(g, s))
            (self.motion_buttons if group == "motion" else self.turn_buttons)[state] = button
            self.control_buttons.append(button)
            buttons.addWidget(button, index//2, index%2)
        controls_layout.addLayout(buttons)
        self.control_status = label("Ожидание подключения", "Muted")
        self.control_status.setWordWrap(True)
        controls_layout.addWidget(self.control_status)
        self.release_estop_button = QPushButton("Сброс аварии")
        self.release_estop_button.setToolTip("Снимает блокировку без возобновления движения")
        self.release_estop_button.clicked.connect(self._release_estop)
        controls_layout.addWidget(self.release_estop_button)
        self.events_card, events_layout = card("Журнал событий")
        self.events = QPlainTextEdit()
        self.events.setReadOnly(True)
        self.events.document().setMaximumBlockCount(200)
        self.events.setMinimumHeight(110)
        self.events.setMaximumHeight(160)
        events_layout.addWidget(self.events)
        self.footer = label("Ожидание ROS и /scan. Лидар отображается в base_link.", "Muted")
        self.footer.setWordWrap(True)
        outer.addWidget(self.footer)
        self.sections = {}
        specs = [
            ('cameras', '№1–2 · Камеры робота', self.cameras, True),
            ('telemetry', '№2 · Показания датчиков', self.telemetry, False),
            ('encoder', '№4 · Собственная одометрия по энкодерам', self.encoder_card, False),
            ('lidar', '№5 · Локальная карта лидара', self.lidar_card, False),
            ('images', '№6–7 · Обработка изображений и перспектива', self.image_controls, False),
            ('lanes', '№8 · Распознавание разметки', self.lane_card, False),
            ('objects', '№9 · Дорожные знаки и объекты', self.object_card, False),
            ('localization', '№11 · Уточнение положения', self.localization_card, False),
            ('events', 'Журнал событий', self.events_card, False),
        ]
        for key, title, content, expanded in specs:
            self.sections[key] = CollapsibleSection(title, content, expanded)
        for key, title, content, expanded in (
                ('controls', '№3 · Ручное управление', self.controls, True),
                ('navigation', '№10 · Следование по полосе', self.navigation_card, False),
                ('mission', '№12 · Автономная миссия', self.mission_card, True)):
            self.sections[key] = CollapsibleSection(title, content, expanded)
            self.motion_layout.addWidget(self.sections[key])
        # Accordion headings already identify these cards; keep the camera names.
        for key, section in self.sections.items():
            if key != 'cameras' and section.content.layout():
                item = section.content.layout().itemAt(0)
                if item and isinstance(item.widget(), QLabel) and item.widget().objectName() == 'Section':
                    item.widget().hide()
        self._arrange()
        self.comparison_dialog = ImageComparison(self)
        self.lane_dialog = LaneDebugDialog(self)
        self.object_dialog = ObjectDebugDialog(self)
        self.object_dialog.finished.connect(lambda _: self.object_card.debug.setChecked(False))
        self.object_card.options_changed.connect(self._object_options_changed)
        self.navigation_card.options_changed.connect(self._navigation_options_changed)
        self.navigation_card.debug_changed.connect(self.bridge.set_navigation_debug)
        self.navigation_card.start_requested.connect(self.bridge.start_following)
        self.navigation_card.stop_requested.connect(self.bridge.stop_following)
        self.navigation_card.original_arm.clicked.connect(self._prepare_original_route)
        self.lane_dialog.finished.connect(lambda _: self.bridge.set_lane_debug(""))
        self.comparison_dialog.finished.connect(lambda _: self.bridge.set_comparison_camera(""))
        self.image_controls.options_changed.connect(self.bridge.set_image_options)
        self.image_controls.perspective_changed.connect(self._perspective_changed)
        self.image_controls.comparison_requested.connect(self._show_comparison)
        self.lane_card.options_changed.connect(self._lane_options_changed)
        self.lane_card.debug_requested.connect(self._show_lane_debug)
        self.lane_card.debug_button.setEnabled(False)
        self.lidar_group_selector.currentIndexChanged.connect(
            lambda index: self.bridge.set_lidar_group((1, 5, 10)[index]))
        self.encoder_card.origin_requested.connect(self.bridge.set_encoder_origin)
        self.bridge.event.connect(self.add_event, Qt.QueuedConnection)
        self.bridge.finished.connect(self._worker_finished, Qt.QueuedConnection)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(100)
        self.add_event("Панель открыта с нулевыми командами. Управление включится после проверки ROS и /clock.", "info")
        if start_ros:
            self.bridge.start()

    def _arrange(self):
        if not hasattr(self, "sections"):
            return
        for index, key in enumerate(('cameras', 'telemetry', 'encoder', 'lidar',
                                     'images', 'lanes', 'objects', 'localization', 'events')):
            self.grid.addWidget(self.sections[key], index, 0, alignment=Qt.AlignTop)
            self.grid.setRowStretch(index, 0)
        self.grid.setRowStretch(9, 1)
        # Stack cameras on smaller screens, without shrinking their images to thumbnails.
        self.cameras.layout().setDirection(
            QVBoxLayout.TopToBottom if self.width() < 1180 else QHBoxLayout.LeftToRight)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "grid"):
            self._arrange()

    def add_event(self, text, level="info"):
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        prefix = {"info": "INFO", "warning": "WAIT", "error": "ERROR"}.get(level, level)
        self.events.appendPlainText("{}  {}  {}".format(stamp, prefix, text))

    def refresh(self):
        self.refresh_count += 1
        self.bridge.gui_heartbeat()
        self._sync_control()
        self.encoder_card.update_reading(self.bridge.encoder_snapshot(), self._closing)
        localization_map = self.bridge.localization.map
        if localization_map is not self._localization_map:
            self._localization_map = localization_map
            self.localization_card.enable.setChecked(False)
            if localization_map:
                x, y, yaw = localization_map.data['initial_pose_m_rad']
                for field, value in zip(self.localization_card.initial, (x, y, math.degrees(yaw))):
                    field.setValue(value)
        self.localization_card.update_result(self.bridge.localization_snapshot())
        snapshot = self.bridge.take_snapshot()
        if snapshot is None:
            if self.last_snapshot is not None:
                self._sync_lidar(self.last_snapshot["lidar"])
                self._sync_cameras(self.last_snapshot)
                self._sync_lane(self.last_snapshot)
                self._sync_objects(self.last_snapshot)
            return
        self.last_snapshot = snapshot
        online = snapshot["master"]
        self.ros_status.setText("● ROS · {}".format("подключён" if online else "нет связи"))
        self.ros_status.setStyleSheet("color: {};".format("#64dec5" if online else "#f7b567"))
        for key, (badge, title) in self.status_labels.items():
            health = snapshot["health"][key]
            live = health["state"] == "live"
            detail = "{:.1f} Гц".format(health["rate_hz"]) if live else (
                     "ожидание" if health["state"] == "waiting" else "нет данных")
            badge.setText("● {} · {}".format(title, detail))
            badge.setStyleSheet("color: {};".format("#64dec5" if live else "#f7b567"))
            age = "—" if health["age"] is None else "{:.1f} с".format(health["age"])
            badge.setToolTip("{}\n{}\nПолучено: {} · возраст: {}".format(
                health["topic"], health["type"], health["count"], age))
        readings = snapshot["readings"]
        wheels = readings.get("wheels", {})
        current = {"left": wheels.get("wheel_left_joint"), "right": wheels.get("wheel_right_joint")}
        current.update(readings.get("odom", {}))
        for key, widget in self.values.items():
            value = current.get(key)
            digits = 6 if key in ("left", "right") else (3 if key == "heading_deg" else 5)
            widget.setText("—" if value is None else "{: .{}f}".format(value, digits).strip())
            source = "joints" if key in ("left", "right") else "odom"
            stale = snapshot["health"][source]["state"] != "live"
            widget.setStyleSheet("color: {};".format("#71849e" if stale else "#edf6ff"))
            widget.setToolTip("Последнее значение; данные устарели" if stale else "Текущие данные ROS")
        self._sync_cameras(snapshot)
        self._sync_lane(snapshot)
        self._sync_objects(snapshot)
        self.footer.setText("{}  •  Частоты по реальному времени ПК  •  /odom: штатная одометрия ROS".format(
            snapshot["node"] or "Ожидание ROS Master"))
        self._sync_lidar(snapshot["lidar"])

    def _localization_changed(self, enabled, initial_pose):
        if enabled:self.object_card.enable.setChecked(True)
        self.bridge.set_localization_options(enabled,initial_pose)

    def _prepare_mission(self):
        if self.bridge.mission_snapshot()['enabled']: self.bridge.stop_mission()
        if self.bridge.course_mission is None:
            self.navigation_card.camera.setCurrentIndex(0)
            self.navigation_card.source.setCurrentIndex(0)
            self.navigation_card.enable.setChecked(True)
            self._navigation_options_changed(True,'line','bev')
        self.object_card.enable.setChecked(True)
        self.localization_card.enable.setChecked(True)
        boxes=self.localization_card.initial
        seed=[boxes[0].value(),boxes[1].value(),math.radians(boxes[2].value())]
        accepted=self.bridge.prepare_mission(seed)
        self.add_event('Миссия подготовлена; запуск ждёт зелёный' if accepted else 'Подготовка заблокирована: нужен покой, ROS и сброшенная авария',
            'info' if accepted else 'warning')

    def _stop_mission(self):
        self.bridge.stop_mission()
        self.navigation_card.enable.setChecked(False)
        self.mode_selector.setCurrentIndex(0)

    def _sync_cameras(self, snapshot):
        for key, view in self.camera_views.items():
            data = snapshot["images"].get(key)
            state = snapshot["camera_states"][key]
            ttl = data['objects'].get('stale_seconds', 1.5) if data and data.get('objects') else (
                LANE_STALE_SECONDS if data and data.get('lane') else CAMERA_STALE_SECONDS)
            if data is None or time.monotonic()-data["arrived"] > ttl:
                reason = state["reason"] if data is None else "Нет свежих кадров"
                view.invalidate(reason)
                self.camera_details[key].setText(reason)
                if state["state"] == "error":
                    self.status_labels[key][0].setText("● Камера · ошибка кадра")
                self.image_controls.perspective_status[key].setText(reason)
                continue
            view.set_image(data)
            perspective = data["perspective"]
            self.image_controls.perspective_status[key].setText(perspective["reason"])
            self.image_controls.perspective_status[key].setStyleSheet("color: {};".format(
                "#f7b567" if perspective["state"] in ("error", "no_calibration") else "#9bafc8"))
            self.image_controls.perspective_status[key].setToolTip(perspective["calibration_id"] or "")
            self.camera_details[key].setText("{} × {} · {} — {}\nRGB · {:.1f} Гц · {:.1f} мс/кадр{}".format(
                data["width"], data["height"], data["mode"], MODE_NAMES[data["mode"]],
                snapshot["health"][key]["rate_hz"], data["processing_ms"],
                " · текст включён" if data["show_text"] else ""))
        if self.comparison_dialog.isVisible():
            self.comparison_dialog.update_pair(snapshot.get("comparisons", {}).get(self.comparison_dialog.camera))

    def _show_comparison(self, camera):
        self.comparison_dialog.select_camera(camera)
        self.bridge.set_comparison_camera(camera)
        self.comparison_dialog.show()
        self.comparison_dialog.raise_()

    def _lane_options_changed(self, enabled, camera, source, overlay):
        self.bridge.set_lane_options(enabled, camera, source, overlay)
        self.lane_card.debug_button.setEnabled(enabled)
        if enabled:
            self.image_controls.perspective_checks[camera].setChecked(source == "bev")
        else:
            self.lane_dialog.close()
        self.lane_card.update_result(empty_result("waiting", "Ожидание анализа", camera, source))

    def _perspective_changed(self, front, line):
        self.bridge.set_perspective_options(front, line)
        if self.lane_card.enable.isChecked():
            source = "bev" if self.image_controls.perspective_checks[self.lane_card.camera.currentData()].isChecked() else "original"
            self.lane_card.source.setCurrentIndex(self.lane_card.source.findData(source))

    def _show_lane_debug(self, mode):
        if mode.startswith("change:"):
            if not self.lane_dialog.isVisible():
                return
            mode = mode.split(":", 1)[1]
        if not self.lane_card.enable.isChecked():
            return
        self.bridge.set_lane_debug(mode)
        self.lane_dialog.show()
        self.lane_dialog.raise_()

    def _sync_lane(self, snapshot):
        self.lane_card.update_result(snapshot.get("lane", empty_result()))
        if self.lane_dialog.isVisible():
            data = snapshot.get("lane_debug")
            if data is not None and (data["result"]["camera"] != self.lane_card.camera.currentData() or
                                     data["result"]["source"] != self.lane_card.source.currentData()):
                data = None
            self.lane_dialog.update_image(data)

    def _sync_lidar(self, reading):
        if reading.get("arrived") is not None and time.monotonic()-reading["arrived"] > LIDAR_STALE_SECONDS:
            reading = dict(reading, state="stale", points=[], displayed_count=0, reason="Нет свежих сообщений /scan (>1 с)")
        control = self.bridge.control.snapshot()
        self.lidar.set_reading(reading, control["linear"], control["angular"])

        live = reading["state"] == "live"
        self.lidar_status.setText(reading["reason"])
        self.lidar_status.setStyleSheet("color: {};".format("#64dec5" if live else "#f7b567"))
        minimum = "{:.3f} м".format(reading["minimum_m"]) if live and reading["minimum_m"] is not None else "—"
        self.lidar_statistics.setText("Корректных: {} · На карте: {}\nМин. дальность сканера: {} · /scan: {:.1f} Гц".format(
            reading["valid_count"], reading["displayed_count"], minimum, reading["rate_hz"]))
        self.lidar_frame.setText("{} → base_link · {}".format(reading["frame_id"] or "неизвестный frame",
            {1: "Все точки", 5: "Группировка 5", 10: "Группировка 10"}[reading["group_size"]]))
        if not live:
            self.status_labels["scan"][0].setText("● Лидар · предупреждение")
            self.status_labels["scan"][0].setStyleSheet("color: #f7b567;")

    def _object_options_changed(self, enabled, boxes, positions, debug):
        self.bridge.set_object_options(enabled, boxes, positions, debug)
        if enabled and debug:
            self.object_dialog.show()
        else:
            self.object_dialog.hide()
        self.object_card.update_result(empty_objects('waiting', 'Ожидание свежего кадра'))
        self.lidar.set_objects(empty_objects())

    def _sync_objects(self, snapshot):
        result = snapshot.get('objects', empty_objects())
        self.object_card.update_result(result)
        self.lidar.set_objects(self.object_card.last_result)
        if self.object_dialog.isVisible():
            self.object_dialog.update_image(snapshot.get('object_debug'))

    def _command(self, group, state):
        method = self.bridge.control.select_motion if group == "motion" else self.bridge.control.select_turn
        accepted = method(state)
        self.add_event("{}: {}{}".format(group, state, "" if accepted else " — заблокировано"),
                       "info" if accepted else "warning")
        self._sync_control()

    def _change_mode(self, index):
        if hasattr(self, "bridge"):
            if self.navigation_card.enable.isChecked() != bool(index):
                self.navigation_card.enable.setChecked(bool(index))
            else:
                self.bridge.set_mode("manual" if index == 0 else "autonomous")
            self.add_event("Режим: {}. Обе команды сброшены.".format(self.mode_selector.currentText()), "info")
            self._sync_control()

    def _prepare_original_route(self):
        if self.bridge.mission_snapshot()['enabled'] or self.bridge.navigation_snapshot()['following']:
            self.add_event('Сначала остановите текущую миссию или следование','warning')
            return
        self.navigation_card.camera.setCurrentIndex(0)
        self.navigation_card.source.setCurrentIndex(0)
        self.navigation_card.enable.setChecked(True)
        self.object_card.enable.setChecked(True)
        armed, reason = self.bridge.arm_original_route(self.navigation_card.original_stage.currentData())
        if not armed:
            self.navigation_card.enable.setChecked(False)
        self.add_event(reason, 'info' if armed else 'warning')

    def _navigation_options_changed(self, enabled, camera, source):
        # Selecting a navigation source configures the existing single lane
        # pipeline, without adding subscribers, decoders or command publishers.
        if enabled:
            self.lane_card.camera.setCurrentIndex(self.lane_card.camera.findData(camera))
            self.lane_card.source.setCurrentIndex(self.lane_card.source.findData(source))
            self.lane_card.enable.setChecked(True)
            self._lane_options_changed(True, camera, source, self.lane_card.overlay.isChecked())
        self.bridge.set_navigation_options(enabled, camera, source, self.navigation_card.debug.isChecked())
        blocked = self.mode_selector.blockSignals(True)
        self.mode_selector.setCurrentIndex(1 if enabled else 0)
        self.mode_selector.blockSignals(blocked)
        self.add_event('Следование: '+('проверка датчиков, запуск отдельной кнопкой' if enabled else 'выключено; команды сброшены'))

    def _emergency_stop(self):
        if hasattr(self, "bridge"):
            self.bridge.emergency_stop()
            self._sync_control()

    def _release_estop(self):
        self.bridge.release_emergency_stop()
        self.add_event("Аварийный стоп сброшен. Для движения нужна новая команда.", "info")
        self._sync_control()

    def _sync_control(self):
        state = self.bridge.control.snapshot()
        self.command_display.setText("Задано: v = {:.3f} м/с  ·  ω = {:.3f} рад/с".format(state["linear"], state["angular"]))
        motion_text = {"forward": "вперёд", "stop": "стоп", "backward": "назад"}[state["motion"]]
        turn_text = {"left": "влево", "straight": "без вращения", "right": "вправо"}[state["turn"]]
        self.motion_display.setText("Движение: {}   |   Поворот: {}".format(motion_text, turn_text))
        for name, button in self.motion_buttons.items():
            button.setEnabled(state["enabled"])
            button.setChecked(name == state["motion"])
        for name, button in self.turn_buttons.items():
            button.setEnabled(state["enabled"])
            button.setChecked(name == state["turn"])
        text = "АВАРИЙНЫЙ СТОП ЗАФИКСИРОВАН" if state["estop"] else (
            self.bridge.navigation_snapshot()['reason'] if state["mode"] == "autonomous" else state["reason"])
        self.navigation_card.update_result(self.bridge.navigation_snapshot(), state)
        mission=self.bridge.mission_snapshot(True, include_track=False)
        self.mission_card.update_result(mission,state,self.bridge.encoder_snapshot())
        for widget in (self.navigation_card.enable,self.navigation_card.camera,self.navigation_card.source,self.navigation_card.start):
            if mission['result']['enabled']: widget.setEnabled(False)
            elif widget is not self.navigation_card.start: widget.setEnabled(True)
        self.control_status.setText(text)
        self.control_status.setStyleSheet("color: {};".format("#ff8b98" if state["estop"] else "#9bafc8"))
        self.release_estop_button.setEnabled(state["estop"] and not self._closing)
        self.estop_button.setText("СТОП ЗАФИКСИРОВАН" if state["estop"] else "АВАРИЙНЫЙ СТОП")

    def _worker_finished(self):
        if self._closing:
            self.close()
        else:
            self.add_event("ROS-поток завершён. Перезапустите панель для повторного подключения.", "warning")

    def closeEvent(self, event):
        self.curve_dialog.dispose()
        self.mission_dialog.close()
        self.localization_dialog.close()
        self.object_dialog.close()
        self.comparison_dialog.close()
        self.lane_dialog.close()
        if self.bridge.isRunning():
            self._closing = True
            self.mode_selector.setEnabled(False)
            self.release_estop_button.setEnabled(False)
            for button in self.control_buttons:
                button.setEnabled(False)
            self.bridge.request_stop()
            self.footer.setText("Закрытие панели: завершаются подписки ROS…")
            event.ignore()
            return
        self.timer.stop()
        event.accept()
