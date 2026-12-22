#!/usr/bin/env python3
"""Offline evaluation/report figures. Never imported by the working localizer."""
import csv,json,math,pathlib,zipfile,hashlib,subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=pathlib.Path(__file__).resolve().parents[1];OUT=ROOT/'evidence/localization'
def norm(p,q):return math.hypot(p[0]-q[0],p[1]-q[1])
def wrap(a):return math.atan2(math.sin(a),math.cos(a))
def stats(values):
 values=list(values)
 return dict(n=len(values),mean=float(np.mean(values)),p50=float(np.percentile(values,50)),p95=float(np.percentile(values,95)),maximum=float(max(values))) if values else {}
def savecsv(path,fields,rows):
 with path.open('w',newline='',encoding='utf-8') as f:
  writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
cases={};updates=[]
CASE_PATHS={'fixture_light':'fixture_light_final','fixture_parking':'fixture_parking_final','fixture_stop':'fixture_stop_final','main_light':'main_light_final','fixture_tunnel':'fixture_tunnel','main_stationary_A':'main_stationary_A'}
for name,folder in CASE_PATHS.items():
 r=json.loads((OUT/folder/'report.json').read_text());d=r.get('before_faults',r['diagnostic']);truth=r.get('truth_after',r['truth_before']);records=d['corrections'];last=d['result']
 cutoff=last.get('observation_stamp_ns',max((s['clock_ns'] for s in r['samples']),default=0))
 samples=[s for s in r['samples'] if s['clock_ns']<=cutoff]
 objects={s['objects'].get('stamp_ns'):s['objects'] for s in samples if s['objects'].get('stamp_ns')}
 metric=dict(report_path=folder+'/report.json',report_success=r['success'],zone=last.get('zone'),landmark_ids=sorted(set(i for c in records for i in c['landmark_ids'])),
  observation_frames_seen=len(objects),confirmed_object_frames=sum(any(o['validity']=='detected' and o['navigation_usable'] for o in v['objects']) for v in objects.values()),
  corrections=len(records),truth_pose=truth,initial_estimate=r.get('initial_estimate'),raw_map_pose=last.get('raw_map_pose'),corrected_pose=last.get('corrected_pose'),
  metrics=r.get('metrics'),gui_max_gap_s=r.get('gui_max_gap_s'),processing_ms=stats(s['localization'].get('processing_ms',0) for s in r['samples']),
  age_wall_s=stats(s['localization']['observation_age_s'] for s in samples if s['localization'].get('observation_age_s') is not None),
  maximum_rss_mb=max((x['rss_bytes']/1e6 for x in r.get('resources',[])),default=0),
  cpu_percent_one_core=stats(x['cpu_percent_one_core'] for x in r.get('resources',[])[5:]),
  stationary_evaluator_displacement_m=norm(r['truth_before'],truth))
 if not metric['metrics'] and last.get('raw_map_pose') and last.get('corrected_pose'):
  metric['metrics']=dict(position_error_before_m=norm(last['raw_map_pose'],truth),position_error_after_m=norm(last['corrected_pose'],truth),
   heading_error_before_deg=abs(math.degrees(wrap(last['raw_map_pose'][2]-truth[2]))),heading_error_after_deg=abs(math.degrees(wrap(last['corrected_pose'][2]-truth[2]))))
 rows=[]
 for c in records:
  before=norm(c['before'],truth);after=norm(c['after'],truth)
  row=dict(case=name,correction_id=str(c['id']),zone=c['zone'],landmark_ids='|'.join(c['landmark_ids']),stamp_ns=c['stamp_ns'],
   before_x=c['before'][0],before_y=c['before'][1],before_theta_rad=c['before'][2],after_x=c['after'][0],after_y=c['after'][1],after_theta_rad=c['after'][2],
   truth_x=truth[0],truth_y=truth[1],truth_theta_rad=truth[2],position_error_before_m=before,position_error_after_m=after,
   heading_error_before_deg=abs(math.degrees(wrap(c['before'][2]-truth[2]))),heading_error_after_deg=abs(math.degrees(wrap(c['after'][2]-truth[2]))),
   applied_translation_m=math.hypot(*c['applied_delta'][:2]),applied_heading_deg=math.degrees(c['applied_delta'][2]),worsened=after>before+1e-5,
   quality=c['quality'],gain=c['gain'],heading_observed=c['heading_observed'],innovation_m=math.hypot(*c['innovation_xy']),
   raw_frame_x=c['raw_pose'][0],raw_frame_y=c['raw_pose'][1],raw_frame_theta_rad=c['raw_pose'][2],reason='independent_pair_SE2' if c['heading_observed'] else 'limited_XY_conditional_on_odometry_heading')
  rows.append(row);updates.append(row)
 metric['updates_worsened_over_10um']=sum(x['worsened'] for x in rows)
 metric['maximum_single_step_worsening_m']=max(0.,max((x['position_error_after_m']-x['position_error_before_m'] for x in rows),default=0))
 metric['minimum_accepted_position_error_m']=min((x['position_error_after_m'] for x in rows),default=None)
 metric['last_state']=last.get('state');metric['last_reason']=last.get('reason');metric['quality']=stats(c['quality'] for c in records)
 if metric.get('raw_map_pose') and metric.get('corrected_pose'):
  metric['error_xy_before_m']=[metric['raw_map_pose'][i]-truth[i] for i in (0,1)]
  metric['error_xy_after_m']=[metric['corrected_pose'][i]-truth[i] for i in (0,1)]
  metric['delta_from_initial_map_m_rad']=[metric['corrected_pose'][i]-metric['raw_map_pose'][i] for i in (0,1)]+[wrap(metric['corrected_pose'][2]-metric['raw_map_pose'][2])]
 metric['maximum_applied_translation_m']=max((x['applied_translation_m'] for x in rows),default=0)
 metric['duplicate_correction_stamps']=len(records)-len(set(c['stamp_ns'] for c in records))
 cases[name]=metric
(OUT/'quantitative_results.json').write_text(json.dumps(cases,indent=2,ensure_ascii=False)+'\n')
if updates:savecsv(OUT/'corrections.csv',list(updates[0]),updates)
summary=[]
for name,c in cases.items():
 m=c.get('metrics') or {};summary.append(dict(case=name,zone=c['zone'],success=c['report_success'],frames=c['observation_frames_seen'],confirmed_frames=c['confirmed_object_frames'],corrections=c['corrections'],
  position_before_m=m.get('position_error_before_m'),position_after_m=m.get('position_error_after_m'),heading_before_deg=m.get('heading_error_before_deg'),heading_after_deg=m.get('heading_error_after_deg'),worsened_updates=c['updates_worsened_over_10um']))
savecsv(OUT/'zone_results.csv',list(summary[0]),summary)
config=json.loads((ROOT/'config/localization_landmarks.json').read_text());(OUT/'landmark_map.json').write_text(json.dumps(config,indent=2,ensure_ascii=False)+'\n')
plt.rcParams.update({'font.size':10,'figure.dpi':160})
colours={'main_start_light':'#0d9a8d','main_parking':'#2778bc','main_stop':'#b66b16'}
fig,ax=plt.subplots(figsize=(10,9),constrained_layout=True)
for z in config['zones']:
 x,y,X,Y=z['bounds_xy_m'];color=colours[z['id']];ax.add_patch(plt.Rectangle((x,y),X-x,Y-y,fill=True,alpha=.08,color=color));ax.add_patch(plt.Rectangle((x,y),X-x,Y-y,fill=False,color=color,linewidth=1.5))
 ax.text(x+.04,Y-.10,z['id'],color=color,va='top',fontweight='bold')
for lm in config['landmarks']:
 x,y=lm['position_xy_m'];color=colours[lm['zone']];ax.scatter([x],[y],s=75,c=color,marker='s');ax.annotate(lm['type'],(x,y),xytext=(8,8),textcoords='offset points',color=color)
 for face in lm['faces']:
  nx,ny=face['normal_xy'];ax.arrow(x,y,.18*nx,.18*ny,width=.007,color=color,length_includes_head=True)
for name in ['fixture_light','fixture_parking','fixture_stop']:
 c=cases[name];pose=c['truth_pose'];raw=c['raw_map_pose'];corrected=c['corrected_pose'];color=colours[c['zone']]
 ax.scatter([pose[0]],[pose[1]],marker='D',s=65,c=color)
 lm=next(l for l in config['landmarks'] if l['id'] in c['landmark_ids']);ax.plot([pose[0],lm['position_xy_m'][0]],[pose[1],lm['position_xy_m'][1]],color=color,linestyle=':',linewidth=1)
 ax.plot([raw[0],corrected[0]],[raw[1],corrected[1]],color='black',linewidth=2)
 ax.annotate('Неподвижный опыт',pose[:2],xytext=(-5,-22),textcoords='offset points',ha='right',fontsize=8)
c=cases['main_light'];ax.scatter([c['truth_pose'][0]],[c['truth_pose'][1]],marker='*',s=180,c='crimson',label='Основная трасса: светофор, неподвижный опыт')
tunnel=config['survey_excluded'][0];ax.scatter(*tunnel['position_xy_m'],marker='x',color='gray',s=65);ax.annotate('TUNNEL — отклонён',tunnel['position_xy_m'],xytext=(7,8),textcoords='offset points',color='gray',fontsize=9)
ax.plot([],[],marker='D',color='gray',linestyle='',label='Отдельные постановки в физической сцене')
ax.plot([],[],color='black',linewidth=2,label='Изменение оценки; физического перемещения нет')
ax.set_title('Три зоны статической карты AutoRace 2020\nПостановочные проверки не означают проезд трёх зон основной миссии')
ax.set_xlabel('map X, м');ax.set_ylabel('map Y, м');ax.axis('equal');ax.grid(alpha=.25);ax.legend(loc='lower left',fontsize=8);fig.savefig(OUT/'three_zones.png');fig.savefig(OUT/'three_zones.svg');plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
for ax,name in zip(axes,['fixture_light','fixture_parking','fixture_stop']):
 data=[x for x in updates if x['case']==name];t0=data[0]['stamp_ns']
 ax.plot([0]+[(x['stamp_ns']-t0)*1e-9 for x in data],[data[0]['position_error_before_m']*1000]+[x['position_error_after_m']*1000 for x in data],marker='.',label='Ошибка позиции')
 ax.set_title(cases[name]['zone']);ax.set_xlabel('ROS-секунды от первой коррекции');ax.set_ylabel('Ошибка, мм');ax.grid(alpha=.3)
 ax.text(.03,.96,'Курс не корректировался\nУхудшившихся обновлений: '+str(cases[name]['updates_worsened_over_10um']),transform=ax.transAxes,va='top',fontsize=8)
fig.savefig(OUT/'zone_errors.png');plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
for ax,name in zip(axes,['fixture_light','fixture_parking','fixture_stop']):
 r=json.loads((OUT/CASE_PATHS[name]/'report.json').read_text());d=r['before_faults'];tr=d['trajectory'];truth=cases[name]['truth_pose']
 ax.plot([p['raw_in_map'][0] for p in tr],[p['raw_in_map'][1] for p in tr],color='orange',marker='.',label='Сырая + начальная привязка')
 ax.plot([p['corrected'][0] for p in tr],[p['corrected'][1] for p in tr],color='teal',marker='.',label='Скорректированная оценка')
 ax.scatter([truth[0]],[truth[1]],marker='*',s=120,color='crimson',label='Evaluator: неподвижная база');ax.set_title(name);ax.axis('equal');ax.grid(alpha=.3);ax.set_xlabel('map X, м');ax.set_ylabel('map Y, м')
axes[0].legend(fontsize=7);fig.suptitle('Траектории оценок в неподвижных испытаниях; это не путь физического робота');fig.savefig(OUT/'estimate_trajectories.png');plt.close(fig)
motion={};fig,axes=plt.subplots(2,1,figsize=(10,6),constrained_layout=True)
for ax,(name,folder) in zip(axes,[('navigation','navigation_straight_retry'),('safety','navigation_full_safety_scheduled')]):
 r=json.loads((OUT/folder/'report.json').read_text());commands=[]
 for row in r['commands']:
  commands.append(dict(wall=row['wall'],v=row['v'],omega=row['omega']) if isinstance(row,dict) else dict(wall=row[0],v=row[1],omega=row[2]))
 savecsv(OUT/(name+'_commands.csv'),['wall','v','omega'],commands)
 intervals=[b['wall']-a['wall'] for a,b in zip(commands,commands[1:])]
 motion[name]=dict(success=r['success'],command_period_s=stats(intervals),localization_corrections=r['localization']['result']['success_count'],
   own_path_m=r.get('travelled_m',r['final_encoder']['path_m']),encoder_errors=r['final_encoder']['errors'],starts=r['attempted_starts'],
   obstacle_latency_s=r.get('obstacle_stop_latency_s'),estop_zero_latency_s=r.get('estop_zero_latency_s'))
 t0=commands[0]['wall'];ax.plot([x['wall']-t0 for x in commands],[x['v'] for x in commands],label='v, м/с');ax.plot([x['wall']-t0 for x in commands],[x['omega'] for x in commands],label='ω, рад/с')
 for field in ('obstacle_inserted_wall','camera_lost_wall','estop_trigger_wall'):
  if r.get(field):ax.axvline(r[field]-t0,linestyle='--',alpha=.6,label=field.replace('_wall',''))
 ax.set_title(folder);ax.set_xlabel('Настенные секунды');ax.grid(alpha=.3);ax.legend(fontsize=8)
fig.savefig(OUT/'control_regressions.png');plt.close(fig)
(OUT/'motion_metrics.json').write_text(json.dumps(motion,indent=2))
selected={'unit':'regressions/unit-final-237-console.txt','navigation':'navigation_straight_retry/report.json','safety':'navigation_full_safety_scheduled/report.json',
 'perspective':'regressions/perspective/live.json','images':'regressions/images/live.json','objects':'regressions/objects/live.json',
 'lanes':'regressions/lanes/live_motion.json','manual':'regressions/panel/manual_live.json','encoder_sync':'regressions/encoder_repeat/encoder_sync/live.json','lidar':'regressions/lidar/live_motion.json',
 'layouts':'regressions/layouts/live.json','offline':'regressions/offline/offline.json'}
regressions={}
for name,path in selected.items():
 if not (OUT/path).exists():regressions[name]={'pending':path};continue
 if name=='unit':regressions[name]={'path':path,'tail':(OUT/path).read_text()[-100:]};continue
 r=json.loads((OUT/path).read_text());regressions[name]=dict(path=path,success=r.get('success'),checks=len(r.get('checks',{})),stages=len(r.get('stages',r.get('phases',[]))),error=r.get('error'))
(OUT/'regression_summary.json').write_text(json.dumps(regressions,indent=2))
archive=zipfile.ZipFile(OUT/'before_sources.zip');protected={}
for name in ['encoder_odometry.py','encoder_sync.py','lane_controller.py','navigation_region.py','object_detection.py','lane_detection.py','command_pump.py']:
 key=next(x for x in archive.namelist() if x.endswith('/'+name));current=(ROOT/'apps/robot_panel'/name).read_bytes();protected[name]=dict(unchanged=current==archive.read(key),sha256=hashlib.sha256(current).hexdigest())
(OUT/'protected_sources.json').write_text(json.dumps(protected,indent=2))
repos={}
for path in (ROOT/'catkin_ws/src').iterdir():
 if (path/'.git').exists():repos[path.name]=dict(head=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip(),status=subprocess.check_output(['git','-c','core.autocrlf=true','-c','core.filemode=false','-C',str(path),'status','--porcelain'],text=True))
(OUT/'robotis_sources.json').write_text(json.dumps(repos,indent=2))
print(json.dumps(summary,indent=2,ensure_ascii=False))
