"""Bounded diagnostic map<-odom correction. Pure math: no ROS, TF or simulator.

Single landmark: translation conditional on the prior heading. Two separated
landmarks: planar rigid fit, with explicit geometry/innovation gates. Uncertainty
is a conservative heuristic, not a claimed EKF covariance or probability.
"""
import collections,copy,json,math,pathlib,threading,time
import numpy as np
from .marking_localization import teaching_marking_pose
DEFAULT_MAP=pathlib.Path(__file__).resolve().parents[2]/'config/localization_landmarks.json'
TEACHING_MAP=DEFAULT_MAP.with_name('localization_teaching.json')
STATES=('DISABLED','WAITING_FOR_LANDMARK','LANDMARK_DETECTED','MATCHING','CORRECTING','CORRECTED','AMBIGUOUS','REJECTED','STALE','FAULT')
def angle(a):return math.atan2(math.sin(a),math.cos(a))
def rotate(theta,p):
 c,s=math.cos(theta),math.sin(theta);return np.array([c*p[0]-s*p[1],s*p[0]+c*p[1]])
def compose(a,b):
 p=np.asarray(a[:2])+rotate(a[2],b[:2]);return (float(p[0]),float(p[1]),angle(a[2]+b[2]))
def inverse(a):
 p=rotate(-a[2],[-a[0],-a[1]]);return (float(p[0]),float(p[1]),angle(-a[2]))
def polar(point):return math.hypot(*point),math.atan2(point[1],point[0])
def rigid_fit(local,world):
 a=np.asarray(local,float);b=np.asarray(world,float)
 if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=2 or len(a)<2:raise ValueError('Two paired planar points required')
 ac=a-a.mean(axis=0);bc=b-b.mean(axis=0)
 if np.max(np.linalg.norm(ac,axis=1))<.05:raise ValueError('Unobservable heading: coincident landmarks')
 theta=math.atan2(float(np.sum(ac[:,0]*bc[:,1]-ac[:,1]*bc[:,0])),float(np.sum(ac*bc)))
 p=b.mean(axis=0)-rotate(theta,a.mean(axis=0));return (float(p[0]),float(p[1]),theta)

class LandmarkMap:
 def __init__(self,data):
  self.data=copy.deepcopy(data);d=self.data
  if d['version']!=1 or d['frame']!='map' or not d['landmarks'] or not d['zones']:raise ValueError('Нет корректной карты map')
  def finite_tree(node):
   if isinstance(node,dict):
    for value in node.values():finite_tree(value)
   elif isinstance(node,list):
    for value in node:finite_tree(value)
   elif isinstance(node,(int,float)) and not math.isfinite(node):raise ValueError('Нечисловая карта')
  finite_tree(d)
  def numbers(values,count):
   if not isinstance(values,list) or len(values)!=count or any(type(v) not in (int,float) or not math.isfinite(v) for v in values):raise ValueError('Некорректные числовые координаты карты')
  numbers(d['initial_pose_m_rad'],3)
  self.landmarks={x['id']:x for x in d['landmarks']};self.zones={x['id']:x for x in d['zones']}
  if len(self.landmarks)!=len(d['landmarks']) or len(self.zones)!=len(d['zones']):raise ValueError('Повтор ID карты')
  for lm in self.landmarks.values():
   if not isinstance(lm['id'],str) or not lm['id'] or lm.get('frame')!='map':raise ValueError('ID/система координат ориентира')
   numbers(lm['position_xy_m'],2);numbers(lm['size_m'],3);numbers([lm['orientation_rad']],1)
   if lm.get('static_confirmed') is not True:raise ValueError('Нет подтверждения неподвижности ориентира')
   if lm['type'] not in ('STOP','PARKING','TUNNEL','TRAFFIC_LIGHT') or lm['zone'] not in self.zones:raise ValueError('Неподдерживаемый ориентир')
   lo,hi=lm['distance_range_m']
   if not .49<=lo<hi<=1.04:raise ValueError('Дальность не должна выходить за испытанный диапазон .49–1.04 м')
   if not .5<=lm['minimum_quality']<=1 or not 0<lm['max_bearing_deg']<=60 or not 0<lm['max_view_angle_deg']<=60:raise ValueError('Пороги ориентира')
   if len(lm['position_xy_m'])!=2 or len(lm['size_m'])!=3 or min(lm['size_m'])<=0 or not lm['faces']:raise ValueError('Геометрия ориентира')
   for face in lm['faces']:
    numbers(face['point_xyz_m'],3);numbers(face['normal_xy'],2)
    if len(face['point_xyz_m'])!=3 or len(face['normal_xy'])!=2 or abs(np.linalg.norm(face['normal_xy'])-1)>.001:raise ValueError('Грань ориентира')
  for z in self.zones.values():
   if not isinstance(z['id'],str) or not z['id']:raise ValueError('ID зоны')
   numbers(z['bounds_xy_m'],4)
   x,y,X,Y=z['bounds_xy_m']
   marking=z.get('marking')
   if x>=X or y>=Y or bool(z['landmarks'])==bool(marking) or any(i not in self.landmarks or self.landmarks[i]['zone']!=z['id'] for i in z['landmarks']):raise ValueError('Границы/ID зоны')
   if marking:
    numbers([marking['solid_x']],1)
    if 'crossing_y' in marking:numbers([marking['crossing_y']],1)
  s=d['settings']
  ranges={'max_age_s':(.05,.6),'future_tolerance_s':(0,.1),'history_seconds':(.6,5.),'max_history':(32,1024),
   'maximum_history_gap_s':(.02,.3),'innovation_position_m':(.01,.5),'innovation_bearing_deg':(1,30),'innovation_heading_deg':(1,20),
   'maximum_update_m':(.001,.05),'maximum_update_heading_deg':(.1,3),'confirmation_frames':(3,10),'minimum_frame_spacing_s':(.1,1),
   'confirmation_innovation_spread_m':(.02,.1),'correction_interval_s':(.3,5),'gain_max':(.05,.5),'minimum_pair_baseline_m':(.2,2),'minimum_pair_bearing_span_deg':(15,90),
   'maximum_pair_fit_rms_m':(.01,.15),'initial_position_sigma_m':(.02,.5),'initial_heading_sigma_deg':(1,15),'minimum_position_sigma_m':(.02,.2),
   'position_drift_per_m':(.001,.5),'heading_drift_deg_per_m':(.1,20),'position_drift_per_s':(.0001,.1),'heading_drift_deg_per_s':(.001,1)}
  for k,(lo,hi) in ranges.items():
   if type(s[k]) not in (int,float) or not lo<=s[k]<=hi:raise ValueError('Параметр коррекции: '+k)
  for k in ('confirmation_frames','max_history'):
   if type(s[k]) is not int:raise ValueError('Требуется целое '+k)
 @classmethod
 def load(cls,path=DEFAULT_MAP):return cls(json.loads(pathlib.Path(path).read_text(encoding='utf-8')))
 @classmethod
 def teaching(cls):
  shared=cls.load().data
  data=json.loads(TEACHING_MAP.read_text(encoding='utf-8'))
  return cls(dict(data,version=shared['version'],frame=shared['frame'],settings=shared['settings']))

class LandmarkLocalizer:
 def __init__(self,map_config=None,path=DEFAULT_MAP,*,teaching=False):
  self.lock=threading.RLock();self.error=None
  try:self.map=LandmarkMap.teaching() if teaching else (map_config if map_config is not None else LandmarkMap.load(path))
  except Exception as e:self.map=None;self.error='Карта локализации: '+str(e)
  self.history=collections.deque(maxlen=self.map.data['settings']['max_history'] if self.map else 512);self.trajectory=collections.deque(maxlen=600);self.corrections=collections.deque(maxlen=200)
  self.transitions=collections.deque(maxlen=200);self.enabled=False;self.revision=None;self.last_clock=None;self.transform=None
  self.seen=collections.deque(maxlen=256);self.pending_id=None;self.pending_count=0;self.pending_stamp=None;self.pending_innovation=None;self.last_success=None
  self.success_count=0;self.session_id=0;self.heading_reference_ns=None;self.last_tick=None;self.last_pose=None;self.sigma=.15;self.heading_sigma=6.;self.seed=None;self.needs_reinitialize=False
  self.result=dict(state='DISABLED',reason='Коррекция выключена',raw_pose=None,corrected_pose=None,delta=None,zone=None,landmark_ids=[],success_count=0,
    uncertainty_kind='Conservative heuristic; not calibrated probability',diagnostic_only=True)
 def _state(self,state,reason):
  if state in ('REJECTED','AMBIGUOUS','STALE','FAULT'):
   self.pending_count=0;self.pending_id=None;self.pending_stamp=None;self.pending_innovation=None
  if state in ('WAITING_FOR_LANDMARK','REJECTED','AMBIGUOUS','STALE','FAULT'):
   self.result['quality']=None
  if self.result.get('state')!=state or self.result.get('reason')!=reason:self.transitions.append(dict(state=state,reason=reason))
  self.result.update(state=state,reason=reason)
 def configure(self,enabled,initial_pose=None):
  with self.lock:
   if type(enabled) is not bool:raise ValueError('enabled bool required')
   self.enabled=enabled
   if not enabled:self._state('DISABLED','Коррекция выключена');return
   if self.error:self._state('FAULT',self.error);return
   pose=initial_pose if initial_pose is not None else self.map.data['initial_pose_m_rad']
   if len(pose)!=3 or not all(type(v) in (int,float) and math.isfinite(v) for v in pose):raise ValueError('Неверная начальная оценка')
   self.seed=tuple(pose);self.transform=None;self.needs_reinitialize=False;self.seen.clear();self.pending_count=0;self.pending_id=None;self.pending_innovation=None;self.last_success=None
   self.last_clock=None;self.last_tick=None;self.last_pose=None
   self.session_id+=1;self.success_count=0;self.heading_reference_ns=None;self.trajectory.clear();self.corrections.clear()
   self.result.update(last_correction=None,landmark_ids=[],quality=None,innovation_m=None,applied_delta=None,heading_observed=False,initialization_id=self.session_id)
   self.sigma=self.map.data['settings']['initial_position_sigma_m'];self.heading_sigma=self.map.data['settings']['initial_heading_sigma_deg']
   self._state('WAITING_FOR_LANDMARK','Начальная оценка оператора; ожидание собственной одометрии')
 def add_odometry(self,stamp_ns,pose,revision):
  with self.lock:
   if type(stamp_ns) is not int or stamp_ns<=0 or len(pose)!=3 or not all(math.isfinite(v) for v in pose):return
   if self.revision is not None and (revision!=self.revision or (self.history and stamp_ns<self.history[-1][0])):
    self.history.clear();self.transform=None;self.needs_reinitialize=True;self.pending_count=0;self.seen.clear()
    self._state('FAULT','Новая эпоха/отсчёт одометрии; задайте начальную оценку и включите заново')
   self.revision=revision
   if self.history and stamp_ns<=self.history[-1][0]:return
   self.history.append((stamp_ns,tuple(pose)))
   limit=self.map.data['settings']['history_seconds'] if self.map else 3.
   while len(self.history)>1 and stamp_ns-self.history[0][0]>limit*1e9:self.history.popleft()
 def _pose_at(self,stamp):
  if not self.history or stamp<self.history[0][0] or stamp>self.history[-1][0]:return None
  for ns,pose in self.history:
   if ns==stamp:return pose
  for (a,p),(b,q) in zip(self.history,list(self.history)[1:]):
   if a<=stamp<=b:
    if (b-a)*1e-9>self.map.data['settings']['maximum_history_gap_s']:return None
    f=(stamp-a)/(b-a);return (p[0]+f*(q[0]-p[0]),p[1]+f*(q[1]-p[1]),angle(p[2]+f*angle(q[2]-p[2])))
  return self.history[-1][1] if stamp==self.history[-1][0] else None
 def snapshot(self):
  with self.lock:return copy.deepcopy(self.result)
 def diagnostic(self):
  with self.lock:return dict(result=copy.deepcopy(self.result),trajectory=list(self.trajectory),corrections=list(self.corrections),map=self.map.data if self.map else None)
 def marking_active(self):
  with self.lock:
   return self.enabled and self.map is not None and any(
    self.map.zones.get(zone,{}).get('marking') for zone in (self.result.get('zone') or '').split(', '))
 def update(self,observations,encoder,now,clock_ns,marking=None):
  begin=time.monotonic()
  with self.lock:
   try:self._update(observations,encoder,now,clock_ns,marking)
   except Exception as e:self._state('FAULT','Ошибка входных данных локализации: '+str(e))
   self.result.update(enabled=self.enabled,success_count=self.success_count,processing_ms=(time.monotonic()-begin)*1000,
      last_correction_ns=self.last_success,position_sigma_m=self.sigma,heading_sigma_deg=self.heading_sigma,
      heading_source='Odometry propagated from last independent heading update' if self.heading_reference_ns else 'Odometry + explicit initial heading; not independently corrected',
      heading_reference_ns=self.heading_reference_ns)
   if self.history:
    raw=self.history[-1][1];corrected=compose(self.transform,raw) if self.transform is not None else None
    raw_map=compose(self.initial_transform,raw) if self.transform else None
    self.result.update(raw_pose=list(raw),raw_map_pose=list(raw_map) if raw_map else None,corrected_pose=list(corrected) if corrected else None,
      delta=[corrected[0]-raw_map[0],corrected[1]-raw_map[1],angle(corrected[2]-raw_map[2])] if corrected else None,
      map_from_odom=list(self.transform) if self.transform else None,frame='map',raw_frame='own_odom',odometry_revision=self.revision)
    if self.transform and (not self.trajectory or self.trajectory[-1]['stamp_ns']!=self.history[-1][0]):
     self.trajectory.append(dict(stamp_ns=self.history[-1][0],raw=list(raw),raw_in_map=list(raw_map),corrected=list(corrected)))
   else:
    self.result.update(raw_pose=None,raw_map_pose=None,corrected_pose=None,delta=None,map_from_odom=None)
   return copy.deepcopy(self.result)
 def _update(self,obs,encoder,now,clock,marking):
  if not self.enabled:self._state('DISABLED','Коррекция выключена');return
  if self.error:self._state('FAULT',self.error);return
  s=self.map.data['settings']
  if self.last_clock is not None and clock is not None and clock<self.last_clock:
   self.needs_reinitialize=True;self.transform=None;self.history.clear()
  self.last_clock=clock
  if self.needs_reinitialize:self._state('FAULT','Изменение эпохи/отсчёта; требуется явная инициализация');return
  if encoder.get('state')=='waiting' and not self.history:
   self._state('WAITING_FOR_LANDMARK','Ожидание первого достоверного отсчёта одометрии');return
  if encoder.get('state')!='active' or encoder.get('age_s',float('inf'))>.6 or encoder.get('revision')!=self.revision:
   self.needs_reinitialize=True;self.transform=None;self._state('FAULT','Нет достоверной собственной одометрии; нужна явная инициализация');return
  if not self.history:self._state('WAITING_FOR_LANDMARK','Нет истории собственной одометрии');return
  current=self.history[-1][1]
  if clock is None or type(clock) is not int or clock<=0:
   self.transform=None;self.needs_reinitialize=True;self._state('FAULT','Нет корректной ROS-метки; нужна явная инициализация');return
  if self.transform is None:
   self.transform=compose(self.seed,inverse(current));self.initial_transform=self.transform
   self.last_pose=current;self.last_tick=clock
  dt=max(0.,min(1.,(clock-(self.last_tick or clock))*1e-9));distance=math.hypot(current[0]-self.last_pose[0],current[1]-self.last_pose[1])
  self.sigma+=distance*s['position_drift_per_m']+dt*s['position_drift_per_s'];self.heading_sigma+=distance*s['heading_drift_deg_per_m']+dt*s['heading_drift_deg_per_s']
  self.last_pose=current;self.last_tick=clock
  predicted=compose(self.transform,current)
  zones=[z['id'] for z in self.map.zones.values() if z['bounds_xy_m'][0]<=predicted[0]<=z['bounds_xy_m'][2] and z['bounds_xy_m'][1]<=predicted[1]<=z['bounds_xy_m'][3]]
  self.result.update(zone=', '.join(zones) or None,landmark_ids=[],dead_reckoning=True,heading_observed=False)
  if not zones:self._state('WAITING_FOR_LANDMARK','Оценка вне настроенных зон; перенос по одометрии');return
  marking_zones=[self.map.zones[z] for z in zones if self.map.zones[z].get('marking')]
  if marking_zones:
   if len(zones)!=1:self._state('AMBIGUOUS','Пересечение зон разметки');return
   obs=marking or {}
  stamp=obs.get('stamp_ns');arrived=obs.get('arrived')
  if type(stamp) is not int or stamp<=0:self._state('STALE','Нет корректной метки наблюдения');return
  if arrived is None or not isinstance(arrived,(int,float)) or not math.isfinite(arrived) or not -s['future_tolerance_s']<=now-arrived<=s['max_age_s'] or not -s['future_tolerance_s']<=(clock-stamp)*1e-9<=s['max_age_s']:
   self._state('STALE','Кадр устарел / метка опережает время');return
  self.result.update(observation_stamp_ns=stamp,observation_age_s=now-arrived,observation_ros_age_s=(clock-stamp)*1e-9)
  calibrated=(obs.get('source'),obs.get('calibration_id'))
  expected=('/camera_line/image','autorace-ground-v1/line') if marking_zones else ('/camera/image','gazebo-custom-tan-urdf-v1')
  if calibrated!=expected or obs.get('geometry_error'):
   self._state('REJECTED','Не подтверждены источник и калибровка геометрии наблюдения');return
  key=(obs['source'],stamp,obs.get('source_version'))
  if key in self.seen:return
  frame_pose=self._pose_at(stamp)
  if frame_pose is None:self._state('REJECTED','Нет интерполяции одометрии на ROS-метку кадра');return
  self.seen.append(key);pred=compose(self.transform,frame_pose)
  if marking_zones:
   self._update_marking(obs,marking_zones[0],pred,frame_pose,stamp)
   return
  objects=obs.get('objects',[])
  if not objects:
   self.pending_count=0;self.pending_id=None;self._state('WAITING_FOR_LANDMARK','Ориентир отсутствует; неопределённость растёт по одометрии');return
  self._state('LANDMARK_DETECTED','Наблюдение получено');matches=[];reasons=[]
  for obj in objects:
   if obj.get('validity')!='detected' or not obj.get('navigation_usable') or obj.get('consecutive_frames',0)<2:
    reasons.append('Класс/геометрия не подтверждены');continue
   if obj.get('stamp_ns')!=stamp:reasons.append('Метки объекта и кадра различаются');continue
   r=obj.get('distance_m');bearing=obj.get('bearing_deg');point=obj.get('position_base_link_m');unc=obj.get('distance_uncertainty_m');quality=obj.get('quality')
   if any(type(v) not in (int,float) or not math.isfinite(v) for v in (r,bearing,unc,quality)) or r<=0 or unc<=0 or not 0<=quality<=1 or point is None or len(point)!=2 or not all(math.isfinite(v) for v in point) or obj.get('distance_method')!='inverse_lens_vertical_extent':
    reasons.append('Неверная дальность/азимут/неопределённость');continue
   if abs(math.hypot(*point)-r)>.01 or abs(angle(math.atan2(point[1],point[0])-math.radians(bearing)))>.02:
    reasons.append('Полярное и декартово наблюдения не согласованы');continue
   candidates=[]
   for lm in self.map.landmarks.values():
    if lm['zone'] not in zones or lm['type']!=obj.get('type') or obj.get('quality',0)<lm['minimum_quality'] or not lm['distance_range_m'][0]<=r<=lm['distance_range_m'][1] or abs(bearing)>lm['max_bearing_deg']:continue
    for face in lm['faces']:
     L=np.asarray(face['point_xyz_m'][:2]);toward=np.asarray(pred[:2])-L
     if np.linalg.norm(toward)<1e-6:continue
     if np.dot(toward/np.linalg.norm(toward),face['normal_xy'])<math.cos(math.radians(lm['max_view_angle_deg'])):continue
     expected=rotate(-pred[2],L-np.asarray(pred[:2]));_,phi=polar(expected)
     innovation=L-np.asarray(pred[:2])-rotate(pred[2],point)
     if np.linalg.norm(innovation)>s['innovation_position_m'] or abs(angle(phi-math.radians(bearing)))>math.radians(s['innovation_bearing_deg']):continue
     map_unc=lm.get('visible_geometry',{}).get('horizontal_centre_offset_bound_m',.002)
     candidates.append((lm,face,np.asarray(point),L,math.hypot(float(unc),map_unc),float(obj['quality'])))
   if len(candidates)>1:self.pending_count=0;self._state('AMBIGUOUS','Несколько допустимых соответствий класса/геометрии');return
   if candidates:matches.append(candidates[0])
   else:reasons.append('Нет уникального соответствия в допустимых дальности, ракурсе, Q и инновации')
  if not matches:self.pending_count=0;self._state('REJECTED','; '.join(sorted(set(reasons))));return
  ids=tuple(sorted(m[0]['id'] for m in matches));self.result.update(landmark_ids=list(ids),zone=', '.join(sorted(set(m[0]['zone'] for m in matches))),quality=min(m[5] for m in matches))
  if len(set(ids))!=len(ids):self._state('AMBIGUOUS','Несколько наблюдений претендуют на один ID карты');self.pending_count=0;return
  innovation=np.mean([m[3]-np.asarray(pred[:2])-rotate(pred[2],m[2]) for m in matches],axis=0)
  if not self._confirm(ids,stamp,innovation):return
  local=[m[2] for m in matches];world=[m[3] for m in matches];heading_observed=False
  baseline=0.
  if len(matches)>=2:
   baseline=max(np.linalg.norm(a-b) for a in world for b in world);span=max(math.atan2(p[1],p[0]) for p in local)-min(math.atan2(p[1],p[0]) for p in local)
   if baseline>=s['minimum_pair_baseline_m'] and span>=math.radians(s['minimum_pair_bearing_span_deg']):
    target=rigid_fit(local,world);heading_observed=True
    fit_rms=math.sqrt(sum(np.linalg.norm(np.asarray(target[:2])+rotate(target[2],p)-q)**2 for p,q in zip(local,world))/len(local))
    if fit_rms>s['maximum_pair_fit_rms_m']:
     self._state('REJECTED','Наблюдения нескольких ориентиров не согласуются с жёсткой геометрией карты');return
   else:self._state('REJECTED','Геометрия нескольких ориентиров не наблюдает курс достаточно устойчиво');return
  else:
   target_xy=world[0]-rotate(pred[2],local[0]);target=(target_xy[0],target_xy[1],pred[2])
  sigma_obs=max(.02,max(m[4] for m in matches));sigma_obs=math.hypot(sigma_obs,max(np.linalg.norm(p) for p in local)*math.radians(self.heading_sigma))
  axes=('X','Y','θ') if heading_observed else ('X','Y')
  self._apply_target(ids,stamp,frame_pose,pred,target,sigma_obs,baseline,axes)
 def _update_marking(self,obs,zone,pred,frame_pose,stamp):
  x,y,X,Y=zone['bounds_xy_m']
  if not x<=pred[0]<=X or not y<=pred[1]<=Y:
   self._state('REJECTED','На метке кадра робот вне зоны разметки');return
  target=teaching_marking_pose(*obs['ground'],pred,**zone['marking'])
  if target is None:
   self._state('REJECTED','Не подтверждена геометрия разметки');return
  ids=(zone['id'],)
  self.result.update(landmark_ids=list(ids),quality=None)
  error=np.asarray(target)-np.asarray(pred)
  error[2]=.4*angle(error[2])
  if self._confirm(ids,stamp,error):
   axes=('X','Y','θ') if 'crossing_y' in zone['marking'] else ('X','θ')
   self._apply_target(ids,stamp,frame_pose,pred,target,.025,.4,axes)
 def _confirm(self,ids,stamp,innovation):
  s=self.map.data['settings']
  self._state('MATCHING','Уникальное сопоставление; подтверждение независимых кадров')
  if ids!=self.pending_id:self.pending_id=ids;self.pending_count=0;self.pending_stamp=None;self.pending_innovation=None
  if self.pending_innovation is not None and np.linalg.norm(innovation-self.pending_innovation)>s['confirmation_innovation_spread_m']:
   self.pending_count=0;self.pending_stamp=None;self.pending_innovation=innovation
   self._state('MATCHING','Невязки соседних кадров не согласованы; подтверждение начато заново');return False
  if self.pending_stamp is None or stamp-self.pending_stamp>=s['minimum_frame_spacing_s']*1e9:
   self.pending_count+=1;self.pending_stamp=stamp;self.pending_innovation=innovation
  self.result['confirmation_count']=self.pending_count
  return self.pending_count>=s['confirmation_frames'] and (self.last_success is None or stamp-self.last_success>=s['correction_interval_s']*1e9)
 def _apply_target(self,ids,stamp,frame_pose,pred,target,sigma_obs,baseline,axes):
  s=self.map.data['settings']
  heading_observed='θ' in axes
  delta=np.asarray(target[:2])-np.asarray(pred[:2]);dtheta=angle(target[2]-pred[2])
  if np.linalg.norm(delta)>s['innovation_position_m'] or abs(dtheta)>math.radians(s['innovation_heading_deg']):self._state('REJECTED','Большая инновация позиции/курса; обновление отклонено');return
  gain=min(s['gain_max'],self.sigma**2/(self.sigma**2+sigma_obs**2));step=delta*gain
  if np.linalg.norm(step)>s['maximum_update_m']:step*=s['maximum_update_m']/np.linalg.norm(step)
  turn=max(-math.radians(s['maximum_update_heading_deg']),min(math.radians(s['maximum_update_heading_deg']),gain*dtheta)) if heading_observed else 0.
  after=(pred[0]+step[0],pred[1]+step[1],angle(pred[2]+turn));self._state('CORRECTING','Применяется ограниченная поправка map←odom')
  self.transform=compose(after,inverse(frame_pose));self.last_success=stamp;self.success_count+=1
  if 'Y' in axes:self.sigma=max(s['minimum_position_sigma_m'],min(self.sigma,sigma_obs))
  if heading_observed:
   self.heading_sigma=max(2.,min(self.heading_sigma,math.degrees(sigma_obs/max(.3,baseline))));self.heading_reference_ns=stamp
  record=dict(id='{}:{}'.format(self.session_id,self.success_count),initialization_id=self.session_id,zone=self.result['zone'],landmark_ids=list(ids),stamp_ns=stamp,raw_pose=list(frame_pose),before=list(pred),after=list(after),
   innovation_xy=delta.tolist(),innovation_heading_rad=dtheta,applied_delta=[float(step[0]),float(step[1]),turn],heading_observed=heading_observed,observed_axes=list(axes),quality=self.result['quality'],gain=gain)
  self.corrections.append(record);self.result.update(last_correction=record,heading_observed=heading_observed,dead_reckoning=False,innovation_m=float(np.linalg.norm(delta)),applied_delta=record['applied_delta'])
  self._state('CORRECTED','Скорректированы '+', '.join(axes)+' по независимой геометрии' if heading_observed else 'X/Y скорректированы условно на курсе одометрии; курс не измерен')
