"""Object controls and one reusable diagnostic window. No image analysis in Qt UI."""
import time
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QCheckBox, QDialog, QFrame, QHBoxLayout, QLabel, QPlainTextEdit, QVBoxLayout

from .image_comparison import ComparisonImage
from .object_detection import NAMES, STATES, current_objects, empty_objects


class ObjectCard(QFrame):
    options_changed = pyqtSignal(bool, bool, bool, bool)

    def __init__(self):
        super().__init__()
        self.setObjectName('Card')
        layout = QVBoxLayout(self)
        title = QLabel('Распознавание дорожных объектов')
        title.setObjectName('Section')
        layout.addWidget(title)
        self.enable = QCheckBox('Включить распознавание объектов')
        self.boxes = QCheckBox('Показывать рамки объектов')
        self.positions = QCheckBox('Показывать расчёт положения')
        self.debug = QCheckBox('Отладочный режим')
        self.boxes.setChecked(True)
        self.positions.setChecked(True)
        row = QHBoxLayout()
        layout.addWidget(self.enable)
        for checkbox in (self.boxes, self.positions, self.debug): row.addWidget(checkbox)
        layout.addLayout(row)
        for checkbox in (self.enable, self.boxes, self.positions, self.debug):
            checkbox.toggled.connect(self._emit)
        self.status = QLabel('Распознавание выключено')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        title = QLabel('Обнаруженные дорожные объекты')
        title.setObjectName('Section')
        layout.addWidget(title)
        self.values = QPlainTextEdit()
        self.values.setReadOnly(True)
        self.values.setMinimumHeight(100)
        self.values.setMaximumHeight(180)
        layout.addWidget(self.values)
        hint = QLabel('Угол: + влево, − вправо · расстояние в base_link до видимой части объекта.\n'
                      'Q — эвристика. На карте: голубой вектор — визуальная оценка; пунктир — только направление.')
        hint.setObjectName('Muted')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.last_result = empty_objects()

    def _emit(self, *_):
        self.options_changed.emit(self.enable.isChecked(), self.boxes.isChecked(), self.positions.isChecked(), self.debug.isChecked())

    def update_result(self, result):
        result = current_objects(result, time.monotonic()) if self.enable.isChecked() else empty_objects()
        self.last_result = result
        self.status.setText(result['reason']+(' · рамки скрыты в BEV, исходник доступен в отладке' if result.get('overlay_suppressed_bev') else ''))
        lines = []
        for obj in result['objects']:
            direction = 'неизвестно' if obj['bearing_deg'] is None else '{:+.1f}°'.format(obj['bearing_deg'])
            distance = 'Нет достоверной оценки' if obj['distance_m'] is None else '{:.2f} ± {:.2f} м'.format(obj['distance_m'], obj['distance_uncertainty_m'])
            validity = {'detected': 'обнаружен', 'ambiguous': 'неоднозначно', 'detected_position_unknown': 'положение неизвестно'}[obj['validity']]
            lines.append('#{} {} {} · {}\n  {} · {} · Q={:.2f} · ROS t={:.3f} с\n  {}'.format(
                obj['track_id'], NAMES[obj['type']], STATES[obj['state']], validity, direction, distance,
                obj['quality'], obj['stamp_ns']/1e9, obj['position_reason']))
        text = '\n\n'.join(lines) if lines else result['reason']
        if self.values.toPlainText() != text:
            self.values.setPlainText(text)


class ObjectDebugDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Дорожные объекты · Диагностика')
        self.resize(1020, 760)
        layout = QVBoxLayout(self)
        self.title = QLabel('Ожидание кадра')
        self.title.setWordWrap(True)
        layout.addWidget(self.title)
        self.view = ComparisonImage()
        layout.addWidget(self.view, 1)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setMaximumHeight(130)
        layout.addWidget(self.detail)

    def update_image(self, data):
        if data is None or current_objects(data['result'], time.monotonic())['state'] == 'stale':
            self.view.display(None, 'Нет свежих данных камеры')
            self.title.setText('Нет свежих данных камеры')
            self.detail.clear()
            return
        result = data['result']
        self.title.setText('/camera/image · исходная геометрия · кадр #{} · {:.1f} мс\n{}'.format(
            result['source_version'], result.get('processing_ms', 0), result['reason']))
        self.view.display(data['image'])
        self.detail.setPlainText('\n'.join(str(item) for item in data['candidates'])+'\n'+
            '\n'.join('{}: {}; {}'.format(o['type'], o['features'], o['position_reason']) for o in result['objects']))
