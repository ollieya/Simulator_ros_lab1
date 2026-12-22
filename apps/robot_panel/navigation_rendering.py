"""Independent navigation debug on the SAME frame as the lane observation."""
from PyQt5.QtCore import QPointF
from PyQt5.QtGui import QColor, QFont, QPainter, QPen
from .lane_controller import LaneControllerConfig, desired_speeds

try:
    PARAMETERS = LaneControllerConfig.load().data
except Exception:
    PARAMETERS = None


def draw_navigation(image, lane):
    result = image.copy()
    reference, centre = lane.get('reference'), lane.get('center')
    if not reference: return result
    painter = QPainter(result)
    try:
        painter.setPen(QPen(QColor('#ff76e8'), 2))
        x = reference['x']
        painter.drawLine(QPointF(x, 0), QPointF(x, result.height()-1))
        font=QFont('DejaVu Sans');font.setPixelSize(max(9,min(12,result.width()//55)));painter.setFont(font)
        if centre is not None:
            u, v = centre
            painter.setPen(QPen(QColor('#5af5e3'), 2))
            painter.drawEllipse(QPointF(u, v), 6, 6)
            painter.drawLine(QPointF(x, v), QPointF(u, v))
            direction = -1 if u < x else 1
            painter.drawLine(QPointF(u, v), QPointF(u-direction*8, v-5))
            painter.drawLine(QPointF(u, v), QPointF(u-direction*8, v+5))
        painter.fillRect(0, result.height()-60, result.width(), 60, QColor(0,0,0,215))
        painter.setPen(QColor('white'))
        error, heading = lane.get('offset_px'), lane.get('direction_deg')
        painter.drawText(6, result.height()-43, 'Навигация · ось робота / контрольное сечение')
        painter.drawText(6, result.height()-26, 'Нет двух линий: остановка' if error is None else
            'Δ={:+.1f} px · цель {} · направление={:+.1f}°'.format(error, 'влево' if error<0 else 'вправо', -heading))
        text='Расчёт управления: нет проверенной геометрии'
        profile=PARAMETERS['profiles'].get(lane.get('camera','')+'/'+lane.get('source',''),{}) if PARAMETERS else {}
        if error is not None and profile.get('drive_verified') and lane.get('calibration_id')==profile['calibration_id']:
            raw,omega,v=desired_speeds(-error/profile['pixels_per_metre'],-heading,PARAMETERS)
            text='Расчёт ω={:+.3f} рад/с · коррекция {} · v={:.3f} м/с'.format(omega,'влево' if omega>0 else ('вправо' if omega<0 else 'нет'),v)
        painter.drawText(6,result.height()-9,text)
    finally: painter.end()
    return result
