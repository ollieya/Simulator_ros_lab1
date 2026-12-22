"""Conservative staged AutoRace coordinator. No ROS, Qt, world service or Twist.

Only the existing lane controller may supply motion. Missing route capabilities
are explicit barriers, not timer-based placeholder maneuvers.
"""
import collections
import copy
import json
import math
import pathlib

DEFAULT_CONFIG = pathlib.Path(__file__).resolve().parents[2] / 'config/autorace_mission.json'
LATCHED = ('PAUSED', 'FAULT', 'LOST_LOCALIZATION', 'EMERGENCY_STOP')


def confirmed_direction(result, now, clock_ns, max_age_s):
    """Return a single fresh, visually confirmed direction, or no decision."""
    arrived, stamp = result.get('arrived'), result.get('stamp_ns')
    if (arrived is None or stamp is None or clock_ns is None or
            not 0 <= now-arrived <= max_age_s or not 0 <= clock_ns-stamp <= max_age_s*1e9):
        return None
    candidates = [obj for obj in result.get('objects', []) if obj['type'] in ('LEFT', 'RIGHT')]
    if len(candidates) != 1:
        return None
    sign = candidates[0]
    if (sign.get('validity') == 'detected_position_unknown' and sign.get('stamp_ns') == stamp and
            sign.get('direction_frames', 0) >= 3 and sign.get('quality', 0) >= .72):
        return sign['type']
    return None


class MissionConfig:
    def __init__(self, data):
        self.data = copy.deepcopy(data)
        d = self.data
        if d['version'] != 1 or type(d['full_route_ready']) is not bool:
            raise ValueError('Версия / готовность миссии')
        limits = d['limits']
        bounds = dict(source_age_s=(.1,.6), decision_lease_s=(.05,.35),
            green_frames=(3,10), green_spacing_s=(.1,.5), minimum_object_quality=(.72,1),
            position_sigma_m=(.01,.25), heading_sigma_deg=(1,10),
            maximum_prefix_path_m=(.02,.2), maximum_prefix_sim_s=(1,35),
            stop_dwell_s=(3,10), stop_speed_m_s=(.0001,.001), stop_angular_rad_s=(.001,.005))
        for key,(low,high) in bounds.items():
            value = limits[key]
            if type(value) not in (int,float) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError('Небезопасный предел: '+key)
        if type(limits['green_frames']) is not int: raise ValueError('Число кадров')
        stages = d['stages']
        if len(stages)<3 or len({s['id'] for s in stages})!=len(stages): raise ValueError('Этапы')
        expected=['start_light','initial_straight','first_curve','intersection','construction','parking','level_crossing','tunnel','finish']
        if [s['id'] for s in stages]!=expected: raise ValueError('Неверная последовательность обследованной трассы')
        if not all(s['validated'] is True for s in stages[:2]): raise ValueError('Начальный префикс не разрешён конфигурацией')
        if [s['kind'] for s in stages[:2]] != ['traffic_light','lane']: raise ValueError('Начальный порядок')
        # This implementation has no executable full-route subcontrollers.
        if d['full_route_ready']: raise ValueError('Полная трасса ещё не реализована')
        if any(s['kind']!='unavailable' or s['validated'] for s in stages[2:]):
            raise ValueError('Нельзя разрешить непроверенный манёвр флагом конфигурации')
        if not all(type(s['validated']) is bool for s in stages): raise ValueError('validated bool')
        if not 0 < stages[1]['light_required_path_m'] <= limits['maximum_prefix_path_m']:
            raise ValueError('Граница стартового сигнала')

    @classmethod
    def load(cls,path=DEFAULT_CONFIG):
        return cls(json.loads(pathlib.Path(path).read_text(encoding='utf-8')))


class MissionController:
    def __init__(self,config=None):
        self.config=config or MissionConfig.load()
        self.enabled=False; self.state='IDLE'; self.reason='Миссия выключена'
        self.index=0; self.completed=[]; self.log=collections.deque(maxlen=300)
        self.trajectory=collections.deque(maxlen=2400)
        self.start_path=None; self.start_clock=None; self.revision=None; self.last_clock=None
        self.green_count=0; self.green_stamp=None; self.green_track=None; self.light='unknown'; self.barrier='unknown'
        self.pending_start=False; self.last_landmark=None; self.current={}; self.settling=False
        self.valid_until=0.; self.intent='zero'; self.sequence=0

    def transition(self,state,reason,clock_ns=None):
        if self.state!=state or self.reason!=reason:
            self.sequence+=1
            self.log.append(dict(sequence=self.sequence,state=state,stage=self.stage['id'],reason=reason,clock_ns=clock_ns))
        self.state,self.reason=state,reason

    @property
    def stage(self): return self.config.data['stages'][self.index]

    def prepare(self):
        # Caller must require a stationary robot, then set perception/localization.
        self.enabled=True; self.index=0; self.completed=[]; self.log.clear(); self.trajectory.clear()
        self.start_path=self.start_clock=self.revision=self.last_clock=None
        self.green_count=0; self.green_stamp=None; self.green_track=None; self.pending_start=False; self.settling=False
        self.intent='zero'; self.valid_until=0.; self.last_landmark=None
        self.transition('INITIALIZING','Проверка датчиков; движение ещё не разрешено')

    def start(self):
        if not self.enabled or self.state not in ('INITIALIZING','PAUSED','WAITING_FOR_START'):
            return False
        if self.index>1: return False
        self.pending_start=True; self.green_count=0; self.green_stamp=None; self.green_track=None
        self.transition('WAITING_FOR_START','Ожидание свежего подтверждённого зелёного')
        return True

    def hold(self,state,reason):
        self.pending_start=False; self.intent='zero'; self.valid_until=0.; self.green_count=0
        self.transition(state,reason)

    def stop(self):
        self.hold('IDLE','Миссия остановлена оператором'); self.enabled=False

    def _fresh_objects(self,objects,now,clock):
        age=self.config.data['limits']['source_age_s']
        stamp=objects.get('stamp_ns'); arrived=objects.get('arrived')
        if stamp is None or arrived is None or clock is None or not 0<=now-arrived<=age or not -200000000<=clock-stamp<=age*1e9:
            return []
        return [o for o in objects.get('objects',[]) if o.get('validity')=='detected' and
            o.get('quality',0)>=self.config.data['limits']['minimum_object_quality'] and o.get('consecutive_frames',0)>=2]

    def _signal(self,objects,kind):
        candidates=[o for o in objects if o.get('type')==kind]
        return candidates[0].get('state','unknown') if len(candidates)==1 else 'unknown'

    def update(self,nav,encoder,objects,localization,now,clock,ready,estop=False):
        self.intent='zero'; self.valid_until=0.
        try:
            self._update(nav,encoder,objects,localization,now,clock,ready,estop)
        except Exception as error:
            self.hold('FAULT','Ошибка входных данных миссии: '+str(error))
        return self.snapshot()

    def _update(self,nav,encoder,objects,loc,now,clock,ready,estop):
        fresh=self._fresh_objects(objects,now,clock)
        self.light=self._signal(fresh,'TRAFFIC_LIGHT'); self.barrier=self._signal(fresh,'BARRIER')
        direction = confirmed_direction(objects, now, clock, self.config.data['limits']['source_age_s'])
        self.current=dict(zone=loc.get('zone'),pose=loc.get('corrected_pose'),localization=loc.get('state'),
            position_sigma_m=loc.get('position_sigma_m'),heading_sigma_deg=loc.get('heading_sigma_deg'),
            lane_quality=nav.get('quality',0),lane_region=nav.get('region',{}).get('type'),
            lidar_clear=nav.get('lidar',{}).get('clear',False),encoder_path_m=encoder.get('path_m'),
            intersection_sign=direction, intersection_direction=None)
        if fresh: self.last_landmark={'type':fresh[0]['type'],'stamp_ns':objects['stamp_ns']}
        if not self.enabled:return
        if estop:self.hold('EMERGENCY_STOP','Аварийный стоп; требуется сброс и подготовка');return
        if self.state in LATCHED or self.state=='IDLE':return
        d=self.config.data['limits']
        if clock is None or (self.last_clock is not None and clock<self.last_clock):
            self.hold('FAULT','Изменена эпоха /clock; требуется подготовка');return
        self.last_clock=clock
        if encoder.get('state')!='active' or encoder.get('age_s') is None or encoder['age_s']>d['source_age_s']:
            if self.pending_start or self.start_path is not None:self.hold('FAULT','Нет достоверной собственной одометрии')
            return
        if self.revision is not None and encoder.get('revision')!=self.revision:
            self.hold('FAULT','Изменён отсчёт одометрии; требуется подготовка');return
        self.revision=encoder.get('revision')
        if not ready:
            if self.pending_start or self.start_path is not None:self.hold('PAUSED','Нет готовности ROS / датчиков')
            return
        if (not loc.get('corrected_pose') or loc.get('state') in ('FAULT','DISABLED','AMBIGUOUS') or
            loc.get('position_sigma_m',float('inf'))>d['position_sigma_m'] or
            loc.get('heading_sigma_deg',float('inf'))>d['heading_sigma_deg']):
            if self.pending_start or self.start_path is not None:self.hold('LOST_LOCALIZATION','Недостоверна оценка map / превышена неопределённость')
            return
        if not self.trajectory or self.trajectory[-1]['stamp_ns']!=encoder.get('stamp_ns'):
            self.trajectory.append(dict(stamp_ns=encoder.get('stamp_ns'),pose=loc['corrected_pose'],
                raw=[encoder['x'],encoder['y'],math.radians(encoder['heading_deg'])],stage=self.stage['id']))
        path=0. if self.start_path is None else encoder['path_m']-self.start_path
        if path<-.001:self.hold('FAULT','Счётчик пути уменьшился');return
        if self.stage['id'] == 'intersection':
            self._assess_intersection(nav, encoder, loc['corrected_pose'], direction, now, clock)
            return
        if self.start_clock is not None and (clock-self.start_clock)*1e-9>d['maximum_prefix_sim_s']:
            self.hold('PAUSED','Истёк предел ограниченного участка');return
        if self.settling:
            if encoder.get('stationary'):
                self.completed.append('initial_straight'); self.index=2
                self.hold('PAUSED',self.stage['blocked_reason'])
            return
        if self.index==1 and path>=d['maximum_prefix_path_m']:
            self.settling=True; self.transition('STOPPING','Граница {:.2f}м; ожидание фактического покоя'.format(d['maximum_prefix_path_m']),clock);return
        if nav.get('state') in ('FAULT','EMERGENCY_STOP'):
            self.hold('FAULT','Регулятор: '+nav.get('reason',''));return
        if self.state=='FOLLOW_LANE' and not nav.get('following'):
            self.hold('PAUSED','Регулятор остановлен: '+nav.get('reason',''));return
        needs_light=self.index==0 or path<self.config.data['stages'][1]['light_required_path_m']
        if needs_light and self.light!='green':
            self.green_count=0; self.green_stamp=None; self.green_track=None
            if self.pending_start:self.transition('WAITING_FOR_START','Светофор '+self.light+'; команда нулевая',clock)
            return
        if not self.pending_start:return
        if needs_light:
            track=next(o.get('track_id') for o in fresh if o.get('type')=='TRAFFIC_LIGHT')
            if track is None:
                self.green_count=0; return
            if self.green_track!=track:
                self.green_count=0; self.green_stamp=None; self.green_track=track
            stamp=objects.get('stamp_ns')
            if self.green_stamp is None or stamp-self.green_stamp>=d['green_spacing_s']*1e9:
                self.green_count+=1; self.green_stamp=stamp
            if self.green_count<d['green_frames']:return
        if nav.get('state') in ('FAULT','EMERGENCY_STOP'):
            self.hold('FAULT','Регулятор: '+nav.get('reason',''));return
        if self.state=='FOLLOW_LANE' and not nav.get('following') and not nav.get('can_start'):
            self.hold('PAUSED','Регулятор остановлен: '+nav.get('reason',''));return
        if not nav.get('following') and not nav.get('can_start'):return
        if self.index==0:
            self.completed.append('start_light');self.index=1
            self.start_path=encoder['path_m'];self.start_clock=clock
        self.intent='lane'; self.valid_until=min(nav.get('valid_until',now),now+d['decision_lease_s'])
        self.transition('FOLLOW_LANE','Префикс: две границы, ограниченный путь, без пропуска этапов',clock)

    def _assess_intersection(self, nav, encoder, pose, direction, now, clock):
        """Stationary handoff contract for a future verified curve exit."""
        x, y, yaw = pose
        # Conservative staging region on the northbound leg after the bend.
        pose_ok = (1.68 <= x <= 1.81 and -1.43 <= y <= -1.12 and
                   abs(math.atan2(math.sin(yaw-math.pi/2), math.cos(yaw-math.pi/2))) <= math.radians(15))
        exit_lane = (nav.get('state') == 'READY' and nav.get('can_start') and
                     now < nav.get('valid_until', 0) and nav.get('quality', 0) >= .65 and
                     nav.get('region', {}).get('type') == 'STRAIGHT' and
                     nav.get('lidar', {}).get('clear') is True)
        if 'first_curve' not in self.completed or not (encoder.get('stationary') and pose_ok and exit_lane):
            self.hold('PAUSED', 'Выход из изгиба или условия подхода не подтверждены')
            return
        self.current['intersection_direction'] = direction
        reason = ('Указатель ' + direction + '; манёвр заблокирован' if direction else
                  'Ожидание подтверждённого указателя; команда нулевая')
        self.transition('APPROACH_INTERSECTION', reason, clock)

    def snapshot(self):
        path=0. if self.start_path is None else max(0.,(self.current.get('encoder_path_m') or self.start_path)-self.start_path)
        return dict(enabled=self.enabled,state=self.state,reason=self.reason,stage=self.stage['id'],
            stage_label=self.stage['label'],stage_index=self.index,completed=list(self.completed),
            progress=len(self.completed)/len(self.config.data['stages']),full_route_ready=False,finish=False,
            intent=self.intent,valid_until=self.valid_until,light=self.light,barrier=self.barrier,
            green_count=self.green_count,last_landmark=self.last_landmark,path_m=path,**copy.deepcopy(self.current))

    def diagnostic(self):
        return dict(result=self.snapshot(),log=list(self.log),trajectory=list(self.trajectory),config=self.config.data)


class CrossingWaitGuard:
    """Non-driving STOP/dwell/barrier guard for offline validation only.

    Not integrated into a crossing controller; True never commands a passage.
    """
    def __init__(self,dwell_s=3.):
        if not math.isfinite(dwell_s) or dwell_s<3:raise ValueError('STOP dwell')
        self.dwell=dwell_s;self.stopped_at=None;self.last_clock=None;self.completed=False

    def update(self,clock_s,stop_detected,in_zone,at_boundary,stationary,barrier,clear,fresh):
        if self.last_clock is not None and clock_s<self.last_clock:self.stopped_at=None
        self.last_clock=clock_s
        if self.completed:return False
        if not(stop_detected and in_zone and at_boundary and stationary and fresh):self.stopped_at=None;return False
        if self.stopped_at is None:self.stopped_at=clock_s
        return clock_s-self.stopped_at>=self.dwell and barrier=='open' and clear
