"""Qt paints a prepared latest local scan; no ROS access or scan filtering here."""
import time

from PyQt5.QtCore import Qt, QPointF, QRectF
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import QWidget

from .lidar_processing import SIZE, CENTER, PIXELS_PER_METER, STALE_SECONDS
from .object_detection import empty_objects, map_objects


class LidarView(QWidget):
    PIXELS_PER_METER = PIXELS_PER_METER

    def __init__(self):
        super().__init__()
        self.setFixedSize(SIZE, SIZE)
        self.setObjectName("LidarView")
        self.reading = {"state": "waiting", "points": []}
        self.linear = self.angular = 0.0
        self.paint_count = 0
        self.drawn_count = 0
        self.objects = empty_objects()
        self.object_marker_count = 0

    def set_objects(self, result):
        self.objects = result
        self.update()

    def set_reading(self, reading, linear=0.0, angular=0.0):
        self.reading = reading
        self.linear, self.angular = linear, angular
        self.update()

    def paintEvent(self, event):
        self.paint_count += 1
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setClipRect(self.rect())
        painter.fillRect(self.rect(), QColor("#0b1522"))
        painter.setPen(QPen(QColor("#263d53"), 1))
        for radius in (50, 100, 150):
            painter.drawEllipse(CENTER-radius, CENTER-radius, 2*radius, 2*radius)
        painter.drawLine(CENTER, 24, CENTER, 376)
        painter.drawLine(14, CENTER, 386, CENTER)
        painter.setFont(QFont("DejaVu Sans", 8))
        painter.setPen(QColor("#8ca6c0"))
        for meters in (1, 2, 3):
            painter.drawText(205, CENTER-meters*50+12, "{} м".format(meters))
        live = self.reading["state"] == "live" and time.monotonic()-self.reading.get("arrived", 0) <= STALE_SECONDS
        self.drawn_count = 0
        if live:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("#62efcc"))
            for point in self.reading["points"]:
                painter.drawRect(QRectF(point["screen_x"]-1.5, point["screen_y"]-1.5, 3, 3))
                self.drawn_count += 1
        painter.setPen(QPen(QColor("#a8bdd4"), 1))
        markers = map_objects(self.objects, time.monotonic())
        self.object_marker_count = len(markers)
        for index, marker in enumerate(markers):
            point = QPointF(marker['screen_x'], marker['screen_y'])
            dashed = not marker['metric'] or marker['outside'] or marker['ambiguous']
            painter.setPen(QPen(QColor('#ffbd59' if marker['ambiguous'] else '#7bbdff'), 1.5,
                                Qt.DashLine if dashed else Qt.SolidLine))
            painter.drawLine(QPointF(CENTER, CENTER), point)
            painter.setBrush(Qt.NoBrush)
            if marker['metric'] and not marker['outside']:
                painter.drawEllipse(point, 4, 4)
            caption = marker['label']+(' ↗ вне карты' if marker['outside'] else (' · направление' if not marker['metric'] else ' · камера'))
            painter.drawText(QRectF(max(3, min(260, point.x()+5)), max(24, min(340, point.y()+index*13)), 140, 30),
                             Qt.TextWordWrap, caption)
        painter.setPen(QPen(QColor("#a8bdd4"), 1))
        painter.setBrush(QColor("#2f6076"))
        painter.drawPolygon(QPolygonF([QPointF(200, 189), QPointF(192, 208), QPointF(208, 208)]))
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(QPointF(200, 200), 2, 2)
        painter.setPen(QPen(QColor("#f5c675" if abs(self.linear) > 1e-6 else "#71849e"), 2))
        direction = 1 if self.linear < -1e-6 else -1
        tip_y = 200+direction*32
        painter.drawLine(200, 200+direction*14, 200, tip_y)
        painter.drawLine(200, tip_y, 196, tip_y-direction*6)
        painter.drawLine(200, tip_y, 204, tip_y-direction*6)
        if abs(self.angular) > 1e-6:
            painter.setPen(QPen(QColor("#f5c675"), 2))
            painter.drawArc(178, 178, 44, 44, 0, (240 if self.angular > 0 else -240)*16)
        painter.setPen(QColor("#a8bdd4"))
        painter.drawText(QRectF(80, 5, 240, 18), Qt.AlignCenter, "ВПЕРЁД · +X")
        painter.drawText(QRectF(80, 360, 240, 18), Qt.AlignCenter, "НАЗАД · −X")
        painter.drawText(8, 192, "ЛЕВО · +Y")
        painter.drawText(320, 192, "ПРАВО · −Y")
        painter.setPen(QColor("#7e96b1"))
        painter.drawText(QRectF(0, 381, 400, 17), Qt.AlignCenter, "base_link · 400×400 · 50 px/м")
        if not live:
            painter.fillRect(QRectF(25, 260, 350, 55), QColor(11, 21, 34, 235))
            painter.setPen(QColor("#f7b567"))
            painter.drawText(QRectF(30, 265, 340, 45), Qt.AlignCenter | Qt.TextWordWrap,
                             "Нет актуальной карты\nПроверьте /scan и TF")
