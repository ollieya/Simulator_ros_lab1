"""Mission controls and a global route/progress view, separate from lidar."""
import math
from PyQt5.QtCore import Qt,QPointF,QTimer,pyqtSignal
from PyQt5.QtGui import QColor,QPainter,QPen
from PyQt5.QtWidgets import QFrame,QVBoxLayout,QHBoxLayout,QGridLayout,QLabel,QPushButton,QProgressBar,QPlainTextEdit,QDialog,QWidget,QToolButton


class MissionCard(QFrame):
    prepare_requested=pyqtSignal();start_requested=pyqtSignal();pause_requested=pyqtSignal();stop_requested=pyqtSignal();map_requested=pyqtSignal()
    def __init__(self):
        super().__init__();self.setObjectName('Card');layout=QVBoxLayout(self);layout.setContentsMargins(15,14,15,14);layout.setSpacing(9);layout.setAlignment(Qt.AlignTop)
        self.title=QLabel('Автономная миссия AutoRace');self.title.setObjectName('Section');layout.addWidget(self.title)
        row=QGridLayout()
        for index,(key,text,signal) in enumerate([('prepare','Подготовить',self.prepare_requested),('start','Запустить',self.start_requested),('pause','Пауза',self.pause_requested),('stop','Остановить',self.stop_requested),('map','Карта миссии',self.map_requested)]):
            button=QPushButton(text);setattr(self,key,button);row.addWidget(button,index//2,index%2);button.clicked.connect(signal)
        layout.addLayout(row)
        self.curve_analysis = QPushButton("Анализ тесного поворота")
        self.curve_analysis.hide()
        self.status=QLabel('IDLE');self.status.setWordWrap(True);layout.addWidget(self.status)
        self.progress=QProgressBar();self.progress.setRange(0,100);layout.addWidget(self.progress)
        self.progress.setStyleSheet('QProgressBar {border:1px solid #33475d; border-radius:5px; background:#0e1827; color:#edf6ff; text-align:center; min-height:22px;} QProgressBar::chunk {background:#245d65;}')
        details_toggle=QToolButton();details_toggle.setText('Подробности миссии');details_toggle.setCheckable(True);details_toggle.setObjectName('SectionToggle')
        details_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon);details_toggle.setArrowType(Qt.RightArrow)
        layout.addWidget(details_toggle)
        details=QWidget();details_layout=QVBoxLayout(details);details_layout.setContentsMargins(0,0,0,0)
        self.detail=QLabel('—');self.detail.setWordWrap(True);details_layout.addWidget(self.detail)
        self.log=QPlainTextEdit();self.log.setReadOnly(True);self.log.setMaximumHeight(90);self.log.document().setMaximumBlockCount(100);details_layout.addWidget(self.log)
        layout.addWidget(details);details.hide()
        details_toggle.toggled.connect(details.setVisible)
        details_toggle.toggled.connect(lambda opened: details_toggle.setArrowType(Qt.DownArrow if opened else Qt.RightArrow))
        self.last_sequence=0

    def update_result(self,d,control,encoder):
        r=d['result'];self.status.setText('{} · {}\n{}'.format(r['state'],r['stage_label'],r['reason']))
        teaching=d['config'].get('teaching',False)
        stock=d['config'].get('stock_full',False)
        self.title.setText('Автономная миссия · AutoRace 2020' if stock else
                           'Автономная миссия учебного полигона' if teaching else 'Автономная миссия AutoRace')
        self.progress.setValue(round(100*r['progress']));self.progress.setFormat('{} / {} этапов'.format(len(r['completed']),len(d['config']['stages'])))
        p=r.get('pose');pose='—' if not p else '{:+.3f}, {:+.3f} м; {:+.1f}°'.format(p[0],p[1],math.degrees(p[2]))
        lm=r.get('last_landmark');last='—' if not lm else '{} @ {:.3f} ROS-с'.format(lm['type'],lm['stamp_ns']*1e-9)
        light=r['light']+(' ({}/3)'.format(r['green_count']) if r['stage_index']==0 or r['state']=='WAITING_FOR_START' else '')
        sigma='σXY≈{} м · σθ≈{}° (эвристика)'.format('—' if r.get('position_sigma_m') is None else '{:.3f}'.format(r['position_sigma_m']),
            '—' if r.get('heading_sigma_deg') is None else '{:.2f}'.format(r['heading_sigma_deg']))
        self.detail.setText('Зона: {} · map: {} · локализация: {}\n{}\nПоследний ориентир: {}\n'
            'Полоса Q={:.2f} · {} · Светофор: {} · Шлагбаум: {} · Указатель: {}\n'
            'Лидар: {} · путь участка {:.3f} м · команда {:.4f} м/с / {:+.4f} рад/с'.format(
            r.get('zone') or '—',pose,r.get('localization') or '—',sigma,last,r.get('lane_quality',0),r.get('lane_region') or '—',
            light,r['barrier'],r.get('intersection_sign') or '—',
            'свободен' if r.get('lidar_clear') else 'нет разрешения',r['path_m'],control['linear'],control['angular']))
        if teaching:
            bays={'unknown':'проверяется','occupied':'занят','free':'свободен'}
            self.detail.setText(self.detail.text()+'\nКарманы: '+', '.join(bays.get(state,state) for state in r['parking'])+
                                (f' · выбран №{r["selected_bay"]}' if r['selected_bay'] else ''))
        self.prepare.setEnabled(control['ready'] and not control['estop'] and r.get('can_prepare',encoder.get('stationary',False)) and control['linear']==0 and control['angular']==0)
        self.start.setEnabled(r['enabled'] and r['state'] in ('INITIALIZING','PAUSED','WAITING_FOR_START') and (teaching or r['stage_index']<=1) and
            bool(r.get('pose')) and control['ready'] and not control['estop'])
        self.pause.setEnabled(r['enabled']);self.stop.setEnabled(r['enabled'])
        for row in d['log']:
            if row['sequence']>self.last_sequence:
                self.log.appendPlainText('{} · {} · {}'.format(row['stage'],row['state'],row['reason']));self.last_sequence=row['sequence']


class MissionMap(QWidget):
    def __init__(self):super().__init__();self.data={};self.setMinimumSize(680,540)
    def paintEvent(self,event):
        p=QPainter(self);p.fillRect(self.rect(),QColor('#0e1827'));p.setRenderHint(QPainter.Antialiasing)
        d=self.data
        if not d:return
        teaching=d['config'].get('teaching',False)
        left,bottom,span_x,span_y=(-4.65,-.25,6.15,4.70) if teaching and not d['config'].get('stock_full') else (-2.25,-2.25,4.5,4.5)
        scale=min((self.width()-110)/span_x,(self.height()-110)/span_y)
        def point(x,y):return QPointF(55+(x-left)*scale,self.height()-55-(y-bottom)*scale)
        p.setPen(QPen(QColor('#344256'),1));p.setBrush(Qt.NoBrush)
        for x in range(math.ceil(left),math.ceil(left+span_x)):p.drawLine(point(x,bottom),point(x,bottom+span_y))
        for y in range(math.ceil(bottom),math.ceil(bottom+span_y)):p.drawLine(point(left,y),point(left+span_x,y))
        stages=d['config']['stages'];r=d['result']
        # Stage waypoints connected only as an ordering diagram, not drivable geometry.
        p.setPen(QPen(QColor('#69758a'),1,Qt.DashLine))
        path=d.get('planned_path') or [stage['map_xy_m'] for stage in stages]
        for a,b in zip(path,path[1:]):p.drawLine(point(*a),point(*b))
        for i,s in enumerate(stages):
            color='#64dec5' if s['id'] in r['completed'] else '#f7b567' if i==r['stage_index'] else '#8a97ab'
            q=point(*s['map_xy_m']);p.setPen(QColor(color));p.setBrush(QColor(color));p.drawEllipse(q,5,5)
            # Approach and direction share a waypoint: put their numbers on opposite sides.
            offset=QPointF(-16,-9) if s['id']=='approach' else QPointF(8,20) if s['id']=='finish' else QPointF(8,-9)
            p.drawText(q+offset,str(i+1))
        track=d.get('trajectory',[]);p.setPen(QPen(QColor('#67dfff'),3))
        for a,b in zip(track,track[1:]):p.drawLine(point(*a['pose'][:2]),point(*b['pose'][:2]))
        pose=r.get('pose')
        if pose:
            q=point(*pose[:2]);p.setBrush(QColor('#ffffff'));p.drawEllipse(q,5,5)
            p.drawLine(q,point(pose[0]+.15*math.cos(pose[2]),pose[1]+.15*math.sin(pose[2])))
        p.setPen(QColor('#edf6ff'));p.drawText(15,22,'Этапы и оценка траектории · X/Y map, м')
        p.drawText(15,42,'Пунктир: план движения' if teaching else 'Пунктир: порядок этапов')
        p.drawText(15,self.height()-15,'Зелёный: завершён · оранжевый: текущий · голубой: оценка по датчикам')


class MissionDialog(QDialog):
    def __init__(self,bridge,parent=None):
        super().__init__(parent);self.bridge=bridge;self.setWindowTitle('Глобальная карта миссии AutoRace');self.resize(940,720)
        layout=QVBoxLayout(self);self.map=MissionMap();layout.addWidget(self.map)
        self.timer=QTimer(self);self.timer.timeout.connect(self.refresh);self.timer.start(300)
    def refresh(self):
        if self.isVisible():self.map.data=self.bridge.mission_snapshot(True);self.map.update()
