"""A single optional comparison dialog; consumes worker snapshots, no ROS subscriptions."""
import time

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QDialog, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout

from .image_processing import CAMERA_NAMES
from .camera_pipeline import CAMERA_STALE_SECONDS


class ComparisonImage(QLabel):
    def __init__(self):
        super().__init__("Ожидание кадра")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(220, 165)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.setStyleSheet("background: #0b1320; border-radius: 6px;")
        self.image = None

    def display(self, image, reason="Нет данных"):
        self.image = image
        if image is None:
            self.clear()
            self.setText(reason)
            self.setWordWrap(True)
        else:
            self._fit()

    def _fit(self):
        if self.image is not None:
            self.setPixmap(QPixmap.fromImage(self.image).scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()


class ImageComparison(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Коррекция перспективы · До / После")
        self.resize(1000, 620)
        self.setMinimumSize(600, 400)
        self.camera = "front"
        layout = QVBoxLayout(self)
        self.title = QLabel()
        self.title.setWordWrap(True)
        layout.addWidget(self.title)
        row = QHBoxLayout()
        self.views = {}
        for key, caption in (("before", "До · исходный RGB"), ("after", "После · перспектива")):
            column = QVBoxLayout()
            column.addWidget(QLabel(caption))
            view = ComparisonImage()
            self.views[key] = view
            column.addWidget(view, 1)
            row.addLayout(column, 1)
        layout.addLayout(row, 1)
        self.detail = QLabel("Оба изображения одного кадра; режимы OpenCV и текст здесь отключены.\n"
                             "Штриховка — нет исходных данных. BEV корректен только для плоской дороги.")
        self.detail.setWordWrap(True)
        layout.addWidget(self.detail)

    def select_camera(self, camera):
        self.camera = camera
        self.title.setText(CAMERA_NAMES[camera]+" · ожидание пары изображений")
        for view in self.views.values():
            view.display(None)

    def update_pair(self, pair):
        if pair is None or time.monotonic()-pair["arrived"] > CAMERA_STALE_SECONDS:
            for view in self.views.values():
                view.display(None, "Нет свежих кадров")
            return
        perspective = pair["perspective"]
        title = "{} · {} · кадр #{}".format(CAMERA_NAMES[self.camera], pair["calibration_id"] or "Нет калибровки",
                                           pair["source_version"])
        if perspective["approximate"]:
            title += "\nПриближённый BEV широкоугольной камеры; дисторсия сохранена"
        self.title.setText(title)
        self.views["before"].display(pair["before"])
        self.views["after"].display(pair["after"], perspective["reason"])
