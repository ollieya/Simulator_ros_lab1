"""Owned QImage creation and optional Unicode text; callable in the existing worker."""
from PyQt5.QtCore import Qt, QRectF
from PyQt5.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter

from .image_processing import display_rgb


def render_image(processed, text_buffer, show_text):
    rgb = display_rgb(processed)
    image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
    if not show_text:
        return image
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.TextAntialiasing)
        font = QFont("DejaVu Sans")
        font.setPixelSize(max(9, min(18, image.width()//28)))
        painter.setFont(font)
        metrics = QFontMetrics(font)
        line_height = metrics.height()+2
        box_height = min(image.height(), line_height*len(text_buffer)+10)
        painter.fillRect(QRectF(0, 0, image.width(), box_height), QColor(0, 0, 0, 205))
        painter.setPen(QColor("white"))
        for index, line in enumerate(text_buffer):
            baseline = 5+metrics.ascent()+index*line_height
            if baseline > image.height():
                break
            painter.drawText(5, baseline, metrics.elidedText(line, Qt.ElideRight, max(1, image.width()-10)))
    finally:
        painter.end()
    return image
