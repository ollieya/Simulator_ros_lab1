"""Diagnostic map view, separate from the local lidar and command controls."""
import math
from PyQt5.QtCore import Qt,pyqtSignal,QTimer,QPointF,QRectF
from PyQt5.QtGui import QPainter,QColor,QPen,QFont
from PyQt5.QtWidgets import QFrame,QVBoxLayout,QHBoxLayout,QGridLayout,QLabel,QCheckBox,QDoubleSpinBox,QPushButton,QDialog,QWidget

def pose_text(p):return '—' if not p else 'X={:+.3f} м   Y={:+.3f} м   θ={:+.2f}°'.format(p[0],p[1],math.degrees(p[2]))
class LocalizationCard(QFrame):
 changed=pyqtSignal(bool,object)
 diagnostic_requested=pyqtSignal()
 def __init__(self,initial_pose):
  super().__init__();self.setObjectName('Card');layout=QVBoxLayout(self);layout.setContentsMargins(15,14,15,14)
  title=QLabel('Коррекция координат по ориентирам');title.setObjectName('Section');title.setWordWrap(True);layout.addWidget(title)
  note=QLabel('Оценка map ← own_odom; начальную привязку задаёт оператор. Миссия проверяет достоверность оценки; руление использует полосу.');note.setWordWrap(True);layout.addWidget(note)
  row=QHBoxLayout();self.enable=QCheckBox('Включить / переинициализировать');row.addWidget(self.enable)
  self.open_button=QPushButton('Карта коррекции');row.addWidget(self.open_button);layout.addLayout(row)
  seed=QHBoxLayout();self.initial=[]
  for name,value in zip(('X map, м','Y map, м','θ map, °'),(initial_pose[0],initial_pose[1],math.degrees(initial_pose[2]))):
   seed.addWidget(QLabel(name));box=QDoubleSpinBox();box.setRange(-100,100) if name[0]!='θ' else box.setRange(-180,180)
   box.setDecimals(3);box.setValue(value);box.setMaximumWidth(95);seed.addWidget(box);self.initial.append(box)
  layout.addLayout(seed);self.values={};grid=QGridLayout()
  for i,(key,label) in enumerate((('state','Состояние'),('zone','Зона'),('landmarks','ID ориентира'),('quality','Q / неопределённость'),('count','Коррекции / ROS-время'),('raw','Собственная одометрия · own_odom'),('raw_map','Одометрия с начальной привязкой · map'),('corrected','Скорректированная оценка · map'),('delta','Поправка к начальной привязке · map'),('innovation','Невязка перед обновлением'),('reason','Причина'))):
   grid.addWidget(QLabel(label),i,0);value=QLabel('—');value.setWordWrap(True);grid.addWidget(value,i,1);self.values[key]=value
  grid.setColumnStretch(1,1);layout.addLayout(grid);self.last_result={}
  self.enable.toggled.connect(self._change);self.open_button.clicked.connect(self.diagnostic_requested)
 def _change(self,enabled):
  for box in self.initial:box.setEnabled(not enabled)
  self.changed.emit(enabled,[self.initial[0].value(),self.initial[1].value(),math.radians(self.initial[2].value())])
 def update_result(self,r):
  self.last_result=r
  self.values['state'].setText(r.get('state','DISABLED')+' · только диагностика')
  self.values['zone'].setText(r.get('zone') or 'Вне зон / ожидание')
  correction=r.get('last_correction') or {}
  landmarks=', '.join(r.get('landmark_ids',[]))
  previous=', '.join(correction.get('landmark_ids',[]))
  self.values['landmarks'].setText(landmarks or ('Последняя поправка: '+previous if previous else '—'))
  self.values['quality'].setText('Q={} · σXY≈{} м · σθ≈{}° (эвристика)'.format('—' if r.get('quality') is None else '{:.2f}'.format(r['quality']),
    '—' if r.get('position_sigma_m') is None else '{:.3f}'.format(r['position_sigma_m']),'—' if r.get('heading_sigma_deg') is None else '{:.2f}'.format(r['heading_sigma_deg'])))
  self.values['count'].setText('{} · {}'.format(r.get('success_count',0),'—' if not r.get('last_correction_ns') else '{:.3f} с'.format(r['last_correction_ns']*1e-9)))
  for key,field in [('raw','raw_pose'),('raw_map','raw_map_pose'),('corrected','corrected_pose'),('delta','delta')]:self.values[key].setText(pose_text(r.get(field)))
  axes=', '.join(correction.get('observed_axes',[]))
  self.values['innovation'].setText('—' if r.get('innovation_m') is None else '{:.3f} м · поправка: {}'.format(r['innovation_m'],axes or '—'))
  self.values['reason'].setText(r.get('reason',''))

class GlobalMap(QWidget):
 def __init__(self):super().__init__();self.data={};self.setMinimumSize(650,480)
 def paintEvent(self,event):
  p=QPainter(self);p.fillRect(self.rect(),QColor('#0e1827'));p.setRenderHint(QPainter.Antialiasing);d=self.data;config=d.get('map')
  if not config:p.setPen(Qt.white);p.drawText(20,30,'Нет карты');return
  zones=config['zones'];bounds=[z['bounds_xy_m'] for z in zones];xs=[v for b in bounds for v in (b[0],b[2])];ys=[v for b in bounds for v in (b[1],b[3])]
  x0,x1,y0,y1=min(xs)-.2,max(xs)+.2,min(ys)-.2,max(ys)+.2;scale=min((self.width()-70)/(x1-x0),(self.height()-80)/(y1-y0))
  def point(x,y):return QPointF(35+(x-x0)*scale,self.height()-40-(y-y0)*scale)
  p.setFont(QFont('DejaVu Sans',9));p.setPen(QColor('#71849e'))
  for z in zones:
   p.setPen(QColor('#71849e'));x,y,X,Y=z['bounds_xy_m'];p.drawRect(QRectF(point(x,Y),point(X,y)));p.drawText(point(x,Y)+QPointF(4,15),z['id'])
   marking=z.get('marking')
   if marking:
    p.setPen(QPen(QColor('#ece25e'),2));p.drawLine(point(marking['solid_x'],y),point(marking['solid_x'],Y))
    if 'crossing_y' in marking:
     crossing=marking['crossing_y'];p.setPen(QPen(Qt.white,2));p.drawLine(point(1.04,crossing),point(1.56,crossing))
  for name,color in [('raw_in_map','#f1b45d'),('corrected','#58decb')]:
   track=[t[name] for t in d.get('trajectory',[]) if t.get(name)];p.setPen(QPen(QColor(color),2))
   for a,b in zip(track,track[1:]):p.drawLine(point(*a[:2]),point(*b[:2]))
  for lm in config['landmarks']:
   q=point(*lm['position_xy_m']);p.setPen(QColor('#b49af9'));p.setBrush(QColor('#b49af9'));p.drawEllipse(q,4,4);p.drawText(q+QPointF(7,-7),lm['id'])
  p.setPen(QColor('#68dfff'));p.setBrush(Qt.NoBrush)
  for c in d.get('corrections',[]):p.drawEllipse(point(*c['after'][:2]),5,5)
  r=d.get('result',{});pose=r.get('corrected_pose')
  if pose:
   q=point(*pose[:2]);p.setPen(QPen(QColor('#f3f6ff'),2));p.drawEllipse(q,5,5);p.drawLine(q,point(pose[0]+.15*math.cos(pose[2]),pose[1]+.15*math.sin(pose[2])))
  p.setPen(Qt.white);p.drawText(15,20,'Глобальная map · жёлтая: одометрия с начальной привязкой · зелёная: коррекция')
  p.drawText(15,37,'{} · {} · только диагностика'.format(r.get('state','DISABLED'),r.get('zone') or 'вне зон'))
  p.drawText(15,self.height()-12,'X вправо, Y вверх · м · круги: выполненные коррекции · локальный лидар показан отдельно')
class LocalizationDialog(QDialog):
 def __init__(self,bridge,parent=None):
  super().__init__(parent);self.bridge=bridge;self.setWindowTitle('Зоны коррекции · глобальная карта');layout=QVBoxLayout(self);self.view=GlobalMap();layout.addWidget(self.view);self.resize(900,650)
  self.timer=QTimer(self);self.timer.timeout.connect(self.refresh);self.timer.start(300)
 def refresh(self):
  if self.isVisible():self.view.data=self.bridge.localization.diagnostic();self.view.update()
