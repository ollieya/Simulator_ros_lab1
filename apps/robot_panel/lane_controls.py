"""Small lane-analysis card and one on-demand debug window; no OpenCV or ROS calls."""
import time

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDialog, QFrame, QGridLayout,
                            QHBoxLayout, QLabel, QPushButton, QVBoxLayout)

from .image_comparison import ComparisonImage
from .image_processing import CAMERA_NAMES
from .lane_detection import empty_result, LANE_STALE_SECONDS

DEBUG_MODES = (("result", "Итог: линии и центр"), ("original", "Исходник с линиями"),
               ("yellow", "Маска жёлтого"), ("white", "Маска белого"), ("roi", "Обработка и ROI"))


class LaneAnalysisCard(QFrame):
    options_changed = pyqtSignal(bool, str, str, bool)
    debug_requested = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("Card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 14, 15, 14)
        title = QLabel("Анализ дорожной разметки")
        title.setObjectName("Section")
        layout.addWidget(title)
        self.enable = QCheckBox("Детектирование дорожной разметки")
        self.enable.toggled.connect(self._emit)
        layout.addWidget(self.enable)
        selectors = QHBoxLayout()
        self.camera = QComboBox()
        for key in ("line", "front"):
            self.camera.addItem(CAMERA_NAMES[key], key)
        self.source = QComboBox()
        self.source.addItem("BEV · вид сверху", "bev")
        self.source.addItem("Исходная перспектива", "original")
        for selector in (self.camera, self.source):
            selector.currentIndexChanged.connect(self._emit)
            selectors.addWidget(selector, 1)
        layout.addLayout(selectors)
        hint = QLabel("Источник анализа задаёт геометрию видео выбранной камеры.")
        hint.setWordWrap(True)
        hint.setObjectName("Muted")
        layout.addWidget(hint)
        self.overlay = QCheckBox("Показывать линии поверх видео")
        self.overlay.setChecked(True)
        self.overlay.toggled.connect(self._emit)
        layout.addWidget(self.overlay)
        self.status = QLabel("Детектор выключен")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        grid = QGridLayout()
        self.values = {}
        names = (("left", "Жёлтая · слева"), ("right", "Белая · справа"), ("center", "Центр / ширина"),
                 ("offset", "Смещение"), ("direction", "Направление"), ("quality", "Качество / возраст"))
        for row, (key, title) in enumerate(names):
            caption, value = QLabel(title), QLabel("—")
            caption.setObjectName("Muted")
            value.setWordWrap(True)
            grid.addWidget(caption, row, 0)
            grid.addWidget(value, row, 1)
            self.values[key] = value
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)
        self.reference = QLabel("Все координаты в пикселях выбранного изображения")
        self.reference.setObjectName("Muted")
        self.reference.setWordWrap(True)
        layout.addWidget(self.reference)
        debug = QHBoxLayout()
        self.debug_mode = QComboBox()
        for key, caption in DEBUG_MODES:
            self.debug_mode.addItem(caption, key)
        self.debug_mode.currentIndexChanged.connect(self._debug_change)
        self.debug_button = QPushButton("Диагностика")
        self.debug_button.clicked.connect(lambda: self.debug_requested.emit(self.debug_mode.currentData()))
        debug.addWidget(self.debug_mode, 1)
        debug.addWidget(self.debug_button)
        layout.addLayout(debug)
        self.last_result = empty_result()

    def _emit(self, *_):
        self.options_changed.emit(self.enable.isChecked(), self.camera.currentData(),
                                  self.source.currentData(), self.overlay.isChecked())

    def _debug_change(self, *_):
        self.debug_requested.emit("change:"+self.debug_mode.currentData())

    def update_result(self, result):
        now = time.monotonic()
        age = None if result.get("arrived") is None else max(0, now-result["arrived"])
        if not self.enable.isChecked():
            result = empty_result()
            age = None
        elif result["camera"] != self.camera.currentData() or result["source"] != self.source.currentData():
            result = empty_result("waiting", "Ожидание выбранного источника")
            age = None
        elif age is not None and age > LANE_STALE_SECONDS:
            result = empty_result("stale", "Результат устарел; координаты очищены", result["camera"], result["source"])
        self.last_result = result
        self.status.setText(result["reason"])
        self.status.setStyleSheet("color: {};".format("#64dec5" if result["state"] == "detected" else "#f7b567"))
        state_names = {"detected": "Обнаружена", "missing": "Не обнаружена", "unreliable": "Недостоверна", "unavailable": "Нет данных"}
        for name in ("left", "right"):
            boundary = result[name]
            text = state_names[boundary["state"]]
            if boundary["state"] == "detected":
                text += " · x={:.1f}, Δ={:+.1f} px · {:.1f}° · Q={:.0%}".format(boundary["position_x"], boundary["offset_px"], boundary["direction_deg"], boundary["quality"])
            self.values[name].setText(text)
        self.values["center"].setText("—" if result["center"] is None else "({:.1f}, {:.0f}) · {:.1f} px".format(*result["center"], result["width_px"]))
        self.values["offset"].setText("—" if result["offset_px"] is None else "{:+.1f} px · вправо положительно".format(result["offset_px"]))
        self.values["direction"].setText("—" if result["direction_deg"] is None else "{:+.1f}° от верха изображения".format(result["direction_deg"]))
        self.values["quality"].setText("Q={:.0%} · {}".format(result["quality"], "нет кадра" if age is None else "{:.2f} с".format(age)))
        reference = result.get("reference")
        self.reference.setText(("{}: u={:.1f}, строка v={} · {}".format(reference["kind"], reference["x"], reference["y"],
            result["coordinate_system"]) if reference else "Все координаты в пикселях выбранного изображения")+
            ("\nШирокоугольная камера: геометрия приближённая" if result.get("approximate") else "")+
            "\nQ — эвристическая оценка, не вероятность. Метры не вычисляются.")


class LaneDebugDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Дорожная разметка · Диагностика")
        self.resize(800, 700)
        self.setMinimumSize(480, 420)
        layout = QVBoxLayout(self)
        self.title = QLabel("Ожидание анализа")
        self.title.setWordWrap(True)
        layout.addWidget(self.title)
        self.view = ComparisonImage()
        layout.addWidget(self.view, 1)
        self.detail = QLabel("Голубая линия — центр полосы; пурпурная штриховка — нет исходных данных.")
        self.detail.setWordWrap(True)
        layout.addWidget(self.detail)

    def update_image(self, data):
        if data is None or time.monotonic()-data["arrived"] > LANE_STALE_SECONDS:
            self.title.setText("Нет свежего результата анализа")
            self.view.display(None, "Нет свежего результата анализа")
            return
        result = data["result"]
        source = "BEV" if result["source"] == "bev" else "Оригинал"
        caption = dict(DEBUG_MODES)[data["mode"]]
        self.title.setText("{} · {} · {}\nКадр #{} · {}".format(CAMERA_NAMES[result["camera"]], source,
            caption, data["source_version"], result["reason"]))
        self.view.display(data["image"])
