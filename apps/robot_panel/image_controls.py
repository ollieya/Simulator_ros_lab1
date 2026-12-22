"""Settings widgets only; all OpenCV work remains in the ROS worker."""
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout

from .image_processing import MODE_NAMES


class ImageProcessingCard(QFrame):
    options_changed = pyqtSignal(int, int, int, bool)
    perspective_changed = pyqtSignal(bool, bool)
    comparison_requested = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("Card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 14, 15, 14)
        title = QLabel("Обработка изображений")
        title.setObjectName("Section")
        layout.addWidget(title)
        grid = QGridLayout()
        self.camera_modes = {}
        self.perspective_checks = {}
        self.perspective_status = {}
        self.comparison_buttons = {}
        for col, (key, title) in enumerate((("front", "Фронтальная камера"), ("line", "Камера разметки"))):
            grid.addWidget(QLabel(title), 0, col)
            selector = QComboBox()
            selector.addItems(["{} — {}".format(i, name) for i,name in enumerate(MODE_NAMES)])
            selector.currentIndexChanged.connect(self._emit)
            grid.addWidget(selector, 1, col)
            self.camera_modes[key] = selector
            check = QCheckBox("Коррекция перспективы:\n"+title.lower())
            check.toggled.connect(self._emit_perspective)
            grid.addWidget(check, 2, col)
            self.perspective_checks[key] = check
            status = QLabel("Коррекция выключена")
            status.setWordWrap(True)
            status.setObjectName("Muted")
            grid.addWidget(status, 3, col)
            self.perspective_status[key] = status
            compare = QPushButton("До / После")
            compare.clicked.connect(lambda _, camera=key: self.comparison_requested.emit(camera))
            grid.addWidget(compare, 4, col)
            self.comparison_buttons[key] = compare
        layout.addLayout(grid)
        settings = QHBoxLayout()
        settings.addWidget(QLabel("Порог бинаризации:"))
        self.threshold_input = QSpinBox()
        self.threshold_input.setRange(0, 255)
        self.threshold_input.setValue(127)
        self.threshold_input.setKeyboardTracking(False)
        self.threshold_input.valueChanged.connect(self._emit)
        settings.addWidget(self.threshold_input)
        settings.addStretch(1)
        self.show_text = QCheckBox("Показывать текст поверх изображения")
        self.show_text.toggled.connect(self._emit)
        settings.addWidget(self.show_text)
        layout.addLayout(settings)
        self.reset_button = QPushButton("Сбросить настройки обработки")
        self.reset_button.clicked.connect(self.reset)
        layout.addWidget(self.reset_button)

    def _emit(self, *_):
        self.options_changed.emit(self.camera_modes["front"].currentIndex(),
            self.camera_modes["line"].currentIndex(), self.threshold_input.value(), self.show_text.isChecked())

    def _emit_perspective(self, *_):
        self.perspective_changed.emit(self.perspective_checks["front"].isChecked(),
                                      self.perspective_checks["line"].isChecked())

    def reset(self):
        widgets = list(self.camera_modes.values())+list(self.perspective_checks.values())+[self.threshold_input, self.show_text]
        for widget in widgets:
            widget.blockSignals(True)
        try:
            for selector in self.camera_modes.values():
                selector.setCurrentIndex(0)
            self.threshold_input.setValue(127)
            self.show_text.setChecked(False)
            for check in self.perspective_checks.values():
                check.setChecked(False)
        finally:
            for widget in widgets:
                widget.blockSignals(False)
        self._emit()
        self._emit_perspective()
