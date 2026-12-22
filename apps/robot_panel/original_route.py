"""Stock AutoRace geometry and the admitted motion prefix."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

from .route_trial import RouteTrial


TRAFFIC_CHECKPOINT_M = .241


@dataclass(frozen=True)
class OriginalRoute(RouteTrial):
    straight_lookahead: float = .09
    curve_lookahead: float = .055
    approach_end: float = .23
    speed: float = .012
    max_path: float = .245
    max_time: float = 27.
    stage: str = 'A'
    enabled_for_trial: bool = True

    def __post_init__(self):
        if not (.69 <= self.curve_start <= .72 and .248 <= self.radius <= .255 and .247 <= self.width <= .255
                and abs(self.initial_y) <= .005 and .07 <= self.control_y-self.radius <= .13
                and .06 <= self.straight_lookahead <= .105 and .045 <= self.curve_lookahead <= .07
                and .20 <= self.approach_end < self.max_path <= 1.34 and 0 < self.speed <= .012
                and self.max_path/self.speed + self.speed/.03 <= self.max_time <= 155):
            raise ValueError('Invalid stock route or experimental bounds')
        if self.enabled_for_trial:
            allowed_path = {'A': .245, 'continuous': .250, 'swept_trial': .290}.get(self.stage, 0.)
            if self.max_path > allowed_path:
                raise ValueError('Stock route stage has no live admission')
        if self.stage=='swept_trial' and self.speed>.010:
            raise ValueError('Swept-volume experiment exceeds its validated speed')

    @classmethod
    def load(cls, stage='A'):
        path = Path(__file__).resolve().parents[2]/'config/autorace_original_route.json'
        c=json.loads(path.read_text())
        if c['world']!='turtlebot3_autorace_2020.world' or c['full_route_ready'] is not False:
            raise ValueError('Stock route configuration mismatch')
        phase = c[stage] if stage in ('continuous','swept_trial') else c['stages'][stage]
        curve_start, radius = c['curve_start_m'], c['radius_m']
        extent = phase['extent']
        stops = dict(straight=extent, entry=curve_start,
                     arc_deg=curve_start+radius*math.radians(extent),
                     exit_m=curve_start+radius*math.pi/2+extent)
        return cls(curve_start, radius, c['lane_width_m'],
                   c['start_world_m_rad'][1]-c['origin_world_m'][1],radius+c['exit_length_m'],
                   c['lookahead_straight_m'],c['lookahead_curve_m'],stops[phase['stop']],
                   phase['speed_m_s'],phase['maximum_path_m'],phase['maximum_sim_s'],stage,phase['enabled'] is True)

    def lookahead(self, progress):
        return self.straight_lookahead if progress<self.curve_start-self.straight_lookahead else self.curve_lookahead

    @property
    def limits(self):
        return self.max_path,self.max_time

    @property
    def continuous(self):
        return self.stage in ('continuous','swept_trial')

    def uses_verified_sweep(self, progress):
        return self.stage=='swept_trial' and progress>=.23

    @property
    def label(self):
        if self.stage=='swept_trial':
            return 'AutoRace 2020 — подход к светофору · проверка габарита'
        suffix = 'подход к светофору' if self.continuous else 'экспериментальный маршрут'
        return 'AutoRace 2020 — '+suffix

    def section(self, progress):
        if progress >= self.end_arc:
            return 'Выходная прямая'
        if progress >= self.curve_start:
            return 'Первый левый поворот'
        if self.continuous and progress >= TRAFFIC_CHECKPOINT_M:
            return 'Начало участка B'
        if self.continuous and progress >= .21:
            return 'Перед светофором'
        return 'Стартовая прямая'

    def transition(self, progress):
        """Describe the next geometric boundary independently of the motion limit."""
        if progress < .21:
            return 'Перед светофором', 'Открыт по свежим датчикам'
        if progress < TRAFFIC_CHECKPOINT_M:
            return 'Начало участка B', 'Требуются свежие наблюдения и запас габарита'
        return 'Проезд светофора', 'Полный проезд не подтверждён'

    def reached(self, progress, lateral, heading_error):
        return progress>=self.approach_end

    def preview(self):
        length=self.end_arc+self.control_y-self.radius
        return [self.point(i*length/52) for i in range(53)]
