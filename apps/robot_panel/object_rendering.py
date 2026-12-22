"""Owned QImage object annotations, independent of the stage 6 text buffer."""
from PyQt5.QtCore import Qt, QPointF, QRectF
from PyQt5.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QImage

from .image_rendering import render_image
from .object_detection import NAMES, STATES


def draw_objects(image, result, boxes=True, positions=True, text_reserved=False):
    image = image.copy()
    if not boxes and not positions:
        return image
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.TextAntialiasing)
        font = QFont('DejaVu Sans')
        font.setPixelSize(9)
        painter.setFont(font)
        metrics = QFontMetrics(font, image)
        occupied = []
        for obj in result['objects']:
            x, y, w, h = obj['bbox']
            colour = QColor('#ffbd59' if obj['validity'] == 'ambiguous' else '#4df4cb')
            painter.setPen(QPen(colour, 1, Qt.DashLine if obj['validity'] == 'ambiguous' else Qt.SolidLine))
            if boxes:
                painter.drawRect(QRectF(x-.5, y-.5, w, h))
            lines = []
            if boxes:
                lines.append('#{} {} {}'.format(obj['track_id'], NAMES[obj['type']], STATES[obj['state']]).strip())
                lines.append('Q={:.2f}'.format(obj['quality']))
                if obj['validity'] == 'ambiguous': lines.append('Неоднозначно')
            if positions:
                direction = 'угол ?' if obj['bearing_deg'] is None else '{:+.1f}°'.format(obj['bearing_deg'])
                distance = 'Нет достоверной оценки' if obj['distance_m'] is None else '{:.2f} м ±{:.2f}'.format(obj['distance_m'], obj['distance_uncertainty_m'])
                lines.append(direction)
                lines.append(distance)
            width = min(image.width()-4, max(metrics.horizontalAdvance(line) for line in lines)+14)
            height = len(lines)*(metrics.height()+1)+4
            preferred_x = x+w+3 if x+w+3+width < image.width() else x-width-3
            lx = max(2, min(image.width()-width-2, preferred_x))
            ly = max(76 if text_reserved else 2, min(image.height()-height-2, y))
            box = QRectF(lx, ly, width, height)
            for _ in range(15):
                if not any(box.intersects(other) for other in occupied): break
                ly = ly+height+2 if ly+2*height+2 < image.height() else max(2, ly-height-2)
                box.moveTop(ly)
            occupied.append(box)
            painter.fillRect(box, QColor(0, 0, 0, 225))
            painter.drawLine(QPointF(x+w/2, y+h/2), QPointF(lx, ly+height/2))
            for index, line in enumerate(lines):
                painter.drawText(int(lx+3), int(ly+2+metrics.ascent()+index*(metrics.height()+1)), line)
    finally:
        painter.end()
    return image


def debug_image(rgb, frame):
    original = render_image(rgb, (), False)
    tiles = [('Исходный кадр', original), ('Красная маска', render_image(frame.masks['red'], (), False)),
             ('Синяя маска', render_image(frame.masks['blue'], (), False)),
             ('Жёлтая / зелёная маска', render_image(frame.masks['yellow'] | frame.masks['green'], (), False)),
             ('Тёмный корпус', render_image(frame.masks['dark'], (), False)),
             ('Итог / кандидаты', draw_objects(original, frame.result))]
    output = QImage(960, 520, QImage.Format_RGB888)
    output.fill(QColor('#101b28'))
    painter = QPainter(output)
    try:
        painter.setFont(QFont('DejaVu Sans', 9))
        for index, (title, image) in enumerate(tiles):
            x, y = (index % 3)*320, (index//3)*260
            painter.setPen(QColor('white'))
            painter.drawText(x+5, y+15, title)
            painter.drawImage(x, y+20, image)
        painter.setPen(QPen(QColor('#ff8ca0'), 1, Qt.DotLine))
        for item in frame.candidates:
            x, y, w, h = item['box']
            painter.drawRect(QRectF(640+x, 280+y, w, h))
    finally:
        painter.end()
    return output
