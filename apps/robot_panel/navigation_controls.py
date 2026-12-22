"""Navigation controls display prepared worker results; no controller math in Qt."""
from collections import deque
import math
import time

from PyQt5.QtCore import QPointF, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget, QToolButton

REGIONS = {'STRAIGHT':'Прямой', 'GENTLE_CURVE':'Плавный поворот', 'INTERSECTION':'Возможная развилка',
           'NO_RELIABLE_LANE':'Без достоверной разметки', 'UNKNOWN':'Неизвестный'}


class RoutePreview(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(110)
        self.history = deque(maxlen=250)
        self.target = []

    def update_route(self, result):
        self.target = result.get('route_preview', [])
        if not self.target:
            self.history.clear()
        elif result['state'] == 'FOLLOWING':
            self.history.append(result['own_pose_xy_rad'][:2])
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor('#172534'))
        xmax = max((x for x,_ in self.target),default=.7)
        ymax = max((y for _,y in self.target),default=.33)
        scale = min((self.width()-20)/max(.7,xmax+.04), (self.height()-20)/max(.33,ymax+.05))
        for points, color in ((self.target, '#83d9fb'), (self.history, '#ffc877')):
            painter.setPen(QPen(QColor(color), 2))
            painter.drawPolyline(QPolygonF([QPointF(10+x*scale, self.height()-22-y*scale) for x,y in points]))
        painter.end()


class NavigationCard(QFrame):
    options_changed = pyqtSignal(bool, str, str)
    debug_changed = pyqtSignal(bool)
    start_requested = pyqtSignal()
    stop_requested = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setObjectName('Card')
        layout = QVBoxLayout(self)
        title = QLabel('Автоматическое движение по полосе'); title.setObjectName('Section')
        layout.addWidget(title)
        selectors = QVBoxLayout()
        self.camera = QComboBox(); self.source = QComboBox()
        self.camera.addItem('Камера разметки', 'line'); self.camera.addItem('Фронтальная камера', 'front')
        self.source.addItem('BEV · вид сверху', 'bev'); self.source.addItem('Исходная перспектива', 'original')
        selectors.addWidget(self.camera); selectors.addWidget(self.source)
        layout.addLayout(selectors)
        self.enable = QCheckBox('Включить автоматический режим')
        self.debug = QCheckBox('Отладка навигации')
        layout.addWidget(self.enable); layout.addWidget(self.debug)
        self.original_stage = QComboBox()
        self.original_stage.addItem('Экспериментальный маршрут · A', 'A')
        self.original_stage.addItem('Подход к светофору', 'continuous')
        self.original_stage.addItem('Подход к светофору · проверка габарита', 'swept_trial')
        self.original_stage.addItem('B · ожидает проверки коридора', 'B')
        self.original_arm = QPushButton('Подготовить маршрут AutoRace 2020')
        original = QHBoxLayout()
        original.addWidget(self.original_stage)
        original.addWidget(self.original_arm, 1)
        experiments = QToolButton()
        experiments.setObjectName('SectionToggle')
        experiments.setText('Экспериментальные режимы')
        experiments.setCheckable(True)
        layout.addWidget(experiments)
        self.experimental_controls = QWidget()
        self.experimental_layout = QVBoxLayout(self.experimental_controls)
        self.experimental_layout.setContentsMargins(0, 0, 0, 0)
        self.experimental_layout.addLayout(original)
        layout.addWidget(self.experimental_controls)
        self.experimental_controls.hide()
        experiments.toggled.connect(self.experimental_controls.setVisible)
        for widget in (self.camera, self.source): widget.currentIndexChanged.connect(self._emit)
        self.enable.toggled.connect(self._emit)
        self.debug.toggled.connect(self.debug_changed)
        buttons = QHBoxLayout()
        self.start = QPushButton('Начать следование'); self.start.setEnabled(False)
        self.stop = QPushButton('Остановить следование')
        self.start.clicked.connect(self.start_requested); self.stop.clicked.connect(self.stop_requested)
        buttons.addWidget(self.start); buttons.addWidget(self.stop); layout.addLayout(buttons)
        self.status = QLabel('DISABLED · Следование выключено'); self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.route_status = QLabel(); self.route_status.setWordWrap(True); self.route_status.hide()
        self.route_preview = RoutePreview(); self.route_preview.hide()
        layout.addWidget(self.route_status); layout.addWidget(self.route_preview)
        grid = QGridLayout(); self.values = {}
        for row, (key, caption) in enumerate((('lateral','Ошибка центра · цель влево +'), ('heading','Ошибка направления'),
            ('command','Задано v / ω'), ('virtual','Виртуальная команда'), ('region','Участок / качество'), ('reason','Причина / условие запуска'))):
            label = QLabel(caption); label.setObjectName('Muted')
            value = QLabel('—'); value.setWordWrap(True)
            grid.addWidget(label, row, 0); grid.addWidget(value, row, 1); self.values[key] = value
        grid.setColumnStretch(1, 1); layout.addLayout(grid)
        self.hint = QLabel()
        self.hint.setObjectName('Muted'); self.hint.setWordWrap(True); layout.addWidget(self.hint)
        self._update_hint(False)

    def _update_hint(self, route):
        self.hint.setText('Испытательный маршрут · Start после проверки датчиков. Нужна свежая визуальная опора или короткое окно колёсного прогноза.' if route else
                          'Запуск — отдельной кнопкой после проверки датчиков. Потеря любой границы останавливает ход.\n'
                          'Проверенный источник движения: камера разметки / BEV. Выбор другого источника разрешает анализ.')

    def _emit(self, *_):
        self.options_changed.emit(self.enable.isChecked(), self.camera.currentData(), self.source.currentData())

    def update_result(self, result, control):
        state = result.get('state', 'DISABLED')
        self.status.setText(state+' · '+result.get('reason', ''))
        route = result.get('method') == 'route_trial' and 'goal_xy' in result
        self.route_status.setVisible(route)
        self.route_preview.setVisible(route and (self.debug.isChecked() or result.get('route_map','').startswith('AutoRace')))
        self._update_hint(route)
        if route:
            x, y, heading = result['own_pose_xy_rad']
            gx, gy = result['goal_xy']
            progress = result['route_progress_m']
            now = time.monotonic()
            ages = ['—' if value is None else f'{1000*max(0.,now-value):.0f} мс'
                    for value in (result.get('arrived'), result.get('front_arrived'))]
            section = ' · '+result['route_section'] if result.get('route_section') else ''
            limit = result.get('route_limit_m')
            progress_text = f'{progress:.3f} / {limit:.3f} м' if limit is not None else f'{progress:.3f} м'
            self.route_status.setText(f'{result.get("route_map", "Ключевые точки")} · Pure Pursuit{section}\n'
                                      f'Поза ({x:.3f}, {y:.3f}) м, {math.degrees(heading):+.1f}° · '
                                      f'цель ({gx:.3f}, {gy:.3f}) м · ход {progress_text}\n'
                                      f'Камера разметки {ages[0]} · фронтальная {ages[1]}')
            if result.get('route_next_section'):
                signals = {'green':'зелёный', 'red':'красный', 'yellow':'жёлтый', 'pending_green':'подтверждается'}
                signal = signals.get(result.get('route_signal'), 'не подтверждён')
                lidar = result.get('lidar', {})
                free = ('свободен' if lidar.get('clear') else 'заблокирован') if 'clear' in lidar else 'ожидание'
                self.route_status.setText(self.route_status.text() +
                    f'\nДалее «{result["route_next_section"]}» · {result["transition_detail"]}'
                    f'\nСветофор {signal} · коридор {free} · {lidar.get("mode", "LEGACY")}')
                gap = lidar.get('static_gap_m')
                if gap is not None:
                    self.route_status.setText(self.route_status.text()+f' · расчётный запас {gap*1000:.1f} мм')
        self.route_preview.update_route(result if route else {})
        self.status.setStyleSheet('color: {};'.format('#64dec5' if state in ('READY', 'FOLLOWING') else '#f7b567'))
        self.start.setEnabled(self.enable.isChecked() and result.get('can_start', False) and control['ready'] and not control['estop'] and state != 'FOLLOWING')
        lateral = result.get('lateral_error_m'); heading = result.get('heading_error_deg')
        self.values['lateral'].setText('{:+.4f} м · опорное сечение'.format(lateral) if lateral is not None else
            ('{:+.1f} px · метрическая геометрия не подтверждена'.format(result['offset_px']) if result.get('offset_px') is not None else '—'))
        self.values['heading'].setText('—' if heading is None else '{:+.2f}°'.format(heading))
        self.values['command'].setText('{:.4f} м/с · {:+.4f} рад/с'.format(control['linear'], control['angular']))
        self.values['virtual'].setText('{:.4f} м/с · {:+.4f} рад/с · u={}'.format(result.get('virtual_v',0),result.get('virtual_omega',0),
            '—' if result.get('control_raw_rad_s') is None else '{:+.4f}'.format(result['control_raw_rad_s'])))
        if route:
            support = {'pair':'две границы', 'single':'одна граница', 'local_paint':'локальный штрих',
                       'exit_pair_heading':'две границы на выходе · коррекция курса'}
            support['wheel_prediction'] = 'ограниченный колёсный прогноз'
            self.values['region'].setText(support.get(result.get('visual_support'), 'ожидание опоры'))
        else:
            self.values['region'].setText('{} · Q={:.2f} · локальная эвристика'.format(REGIONS.get(result.get('region',{}).get('type'), 'Неизвестный'), result.get('quality', 0)))
        self.values['reason'].setText(result.get('route_stop_reason') or result.get('reason', ''))
