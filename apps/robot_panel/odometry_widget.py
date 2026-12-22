"""Qt-only presentation and explicit local reference controls for task 4."""
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QDoubleSpinBox, QFrame, QGridLayout, QLabel, QPushButton, QVBoxLayout


class OdometryCard(QFrame):
    origin_requested = pyqtSignal(float, float, float, bool)

    def __init__(self):
        super().__init__()
        self.setObjectName("Card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(15, 14, 15, 14)
        title = QLabel("Собственная одометрия (энкодеры)")
        title.setObjectName("Section")
        layout.addWidget(title)
        self.status = QLabel("Ожидание данных /joint_states")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.values = {}
        grid = QGridLayout()
        specs = [("x", "X, м"), ("y", "Y, м"), ("heading_deg", "Курс, °"),
                 ("path_m", "Путь, м"), ("displacement_m", "Смещение, м")]
        for i, (key, name) in enumerate(specs):
            box = QVBoxLayout()
            caption = QLabel(name)
            caption.setObjectName("Muted")
            value = QLabel("—")
            value.setStyleSheet("font-family: 'DejaVu Sans Mono'; font-size: 18px; font-weight: 700;")
            box.addWidget(caption)
            box.addWidget(value)
            self.values[key] = value
            grid.addLayout(box, i//3, i%3)
        layout.addLayout(grid)
        self.reference = QLabel("Начальный отсчёт: (0, 0, 0°)")
        self.reference.setObjectName("Muted")
        self.reference.setWordWrap(True)
        layout.addWidget(self.reference)
        form = QGridLayout()
        self.inputs = {}
        for i, (key, caption, unit, limit) in enumerate([
                ("x", "Начальный X", " м", 10000), ("y", "Начальный Y", " м", 10000),
                ("heading_deg", "Начальный курс", "°", 180)]):
            widget = QDoubleSpinBox()
            widget.setRange(-limit, limit)
            widget.setDecimals(3 if key != "heading_deg" else 1)
            widget.setSuffix(unit)
            widget.setKeyboardTracking(False)
            widget.setMinimumWidth(80)
            self.inputs[key] = widget
            form.addWidget(QLabel(caption), 0, i)
            form.addWidget(widget, 1, i)
        layout.addLayout(form)
        self.set_button = QPushButton("Установить начальную позицию")
        self.reset_button = QPushButton("Сбросить смещение")
        self.set_button.clicked.connect(self._set_origin)
        self.reset_button.clicked.connect(lambda: self.origin_requested.emit(0, 0, 0, True))
        for button in (self.set_button, self.reset_button):
            button.setEnabled(False)
            layout.addWidget(button)
        self.stationary = QLabel("Изменение отсчёта разрешено только после полной остановки")
        self.stationary.setObjectName("Muted")
        self.stationary.setWordWrap(True)
        layout.addWidget(self.stationary)
        compare_title = QLabel("Относительное сравнение с /odom")
        compare_title.setObjectName("Section")
        layout.addWidget(compare_title)
        hint = QLabel("Каждый источник — в осях своей начальной позы. /odom не корректирует расчёт.")
        hint.setObjectName("Muted")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        table = QGridLayout()
        self.comparison_values = {}
        for col, title in enumerate(("", "Энкодеры", "ROS", "Разность")):
            table.addWidget(QLabel(title), 0, col)
        for row, name in enumerate(("ΔX, м", "ΔY, м", "Δкурс, °"), 1):
            table.addWidget(QLabel(name), row, 0)
            for col, key in enumerate(("encoder", "ros", "difference"), 1):
                value = QLabel("—")
                value.setStyleSheet("font-family: 'DejaVu Sans Mono'; font-size: 12px;")
                self.comparison_values[key, row-1] = value
                table.addWidget(value, row, col)
        layout.addLayout(table)
        self.comparison_status = QLabel("Ожидание пары сообщений с близкими метками")
        self.comparison_status.setObjectName("Muted")
        self.comparison_status.setWordWrap(True)
        layout.addWidget(self.comparison_status)

    def _set_origin(self):
        self.origin_requested.emit(*(self.inputs[key].value() for key in ("x", "y", "heading_deg")), False)

    def update_reading(self, reading, closing=False):
        state = reading["state"]
        names = {"active": "Активен", "waiting": "Ожидание данных", "error": "Ошибка / требуется новый отсчёт"}
        self.status.setText(names[state] + ": " + reading["reason"])
        self.status.setStyleSheet("color: {};".format("#64dec5" if state == "active" else "#f7b567"))
        for key, value in self.values.items():
            value.setText("{:.3f}".format(reading[key]) if reading["stamp_ns"] is not None else "—")
            value.setStyleSheet("font-family: 'DejaVu Sans Mono'; font-size: 18px; color: {};".format(
                "#edf6ff" if state == "active" else "#93a6bf"))
        origin = reading["origin"]
        self.reference.setText("{}\nТочка отсчёта: X={:.3f} м; Y={:.3f} м; курс={:.1f}°".format(
            reading["reference"], *origin))
        enabled = reading["can_set_origin"] and not closing
        for button in (self.set_button, self.reset_button):
            button.setEnabled(enabled)
        self.stationary.setText("Остановка подтверждена энкодерами; отсчёт можно изменить" if enabled else
                                "Нужны нулевая команда и неподвижность ≥0.5 с при свежих энкодерах")
        comparison = reading["comparison"]
        valid = state == "active" and comparison["state"] == "active"
        for (key, axis), value in self.comparison_values.items():
            value.setText("{:.4f}".format(comparison[key][axis]) if valid else "—")
        self.comparison_status.setText("Парные метки: расхождение {:.1f} мс".format(comparison["stamp_skew_ms"])
                                       if valid else "Сравнение ожидает достоверные парные сообщения")
