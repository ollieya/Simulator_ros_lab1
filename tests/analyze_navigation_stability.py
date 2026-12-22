"""Offline plots/evaluation only. Never imported by the working controller."""
import csv,json,math,pathlib,zipfile,difflib,subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=pathlib.Path(__file__).resolve().parents[1]/'evidence/navigation_stability'
def stats(xs):
 a=np.asarray(xs,float)
 return dict(n=len(a),mean=float(a.mean()),p50=float(np.percentile(a,50)),p95=float(np.percentile(a,95)),maximum=float(a.max())) if len(a) else {}
def rate(xs): return (len(xs)-1)/(xs[-1]-xs[0]) if len(xs)>1 else 0.
profiles={}
for scene in ['before_main','before_fixture','shadows_only_fixture','after_fixture','after_main']:
 p=ROOT/scene; d=json.loads((p/'raw.json').read_text()); begin=d['start']+5; end=d['start']+d['duration']
 s=json.loads((p/'summary.json').read_text()); native=list(csv.DictReader((p/'native.csv').open()));ros=json.loads((p/'ros.json').read_text())
 for index,cam in enumerate(['front','line']):
  n=[x for x in native if x['camera']==str(index) and begin<float(x['wall'])<end]
  r=[x for x in ros if x[1]==cam and begin<x[0]<end];a=[x for x in d['arrivals'] if x[1]==cam and begin<x[0]<end]
  lookup={x[2]:x[0] for x in r};lookup_n={int(x['stamp_ns']):float(x['wall']) for x in n}
  s[cam+'_transport']=dict(gazebo_native_receipt_hz=rate([float(x['wall']) for x in n]),ros_receipt_hz=rate([x[0] for x in r]),
   app_receipt_hz=rate([x[0] for x in a]),ros_callback_sim_age_s=stats([(x[4]-x[2])*1e-9 for x in r]),
   app_minus_independent_ros_ms=stats([(x[0]-lookup[x[2]])*1000 for x in a if x[2] in lookup]),
   ros_minus_native_ms=stats([(x[0]-lookup_n[x[2]])*1000 for x in r if x[2] in lookup_n]))
 s['worker_work_s']=stats(d['loop_s'])
 for name in ['gzserver','gzclient','panel']:
  samples=[p for r in d['resources'] if begin<r['wall']<end for p in r['processes'] if
   ((p['name']==name and p['rss']>100e6) if name!='panel' else p['name']=='python3' and p['rss']>100e6)]
  s[name+'_resource']=dict(cpu_percent_of_one_core=stats([p['cpu'] for p in samples]),rss_mb=stats([p['rss']/1e6 for p in samples]))
 s['lane_result_hz']=len({x['version'] for x in d['decisions'] if begin<x['wall']<end and x['version']})/(end-begin)
 profiles[scene]=s
(ROOT/'performance.json').write_text(json.dumps(profiles,indent=2))
r=json.loads((ROOT/'curve_first/report.json').read_text());start=r['drive_baseline']['wall']
samples=[s for s in r['samples'] if s['wall']>=start and s['navigation']['state']=='FOLLOWING']
truth=[s for s in r['ground_truth'] if s['wall']>=start]
# Signed nearest-centreline distance for straight x<=.25 and circle centre(.25,2).
# The Gazebo model origin is the independently observed robot base reference.
def deviation(p): return p['y'] if p['x']<=.25 else 2-math.hypot(p['x']-.25,p['y']-2)
errors=[deviation(p) for p in truth];arc=[p for p in truth if p['x']>.25]
arc_span=2*(math.atan2(arc[-1]['x']-.25,2-arc[-1]['y'])-math.atan2(arc[0]['x']-.25,2-arc[0]['y']))
commands=r['commands']; moving=[x for x in commands if x['wall']>=start and x['v']>0]
metrics=dict(success=r['success'],own_distance_m=r['travelled_m'],sim_seconds=r['drive_sim_seconds'],
 base_centreline_abs_m=stats(list(map(abs,errors))),front_reference_abs_m=stats([abs(s['navigation']['lateral_error_m']) for s in samples]),
 arc_centreline_progress_m=arc_span,arc_centreline_angle_deg=math.degrees(arc_span/2),final_pose=truth[-1],command_period_s=stats([b['wall']-a['wall'] for a,b in zip(moving,moving[1:])]),
 max_abs_omega_rad_s=max(abs(x['omega']) for x in moving),v_m_s=stats([x['v'] for x in moving]),
 lane_age_at_gui_sample_upper_bound_s=stats([s['wall']-s['lane']['arrived'] for s in samples]),
 lane_ros_age_at_gui_sample_upper_bound_s=stats([(s['clock_ns']-s['lane']['stamp_ns'])*1e-9 for s in samples]),
 controller_result_age_at_sample_upper_bound_s=stats([s['wall']-s['navigation']['arrived'] for s in samples]),
 controller_result_ros_age_at_sample_upper_bound_s=stats([(s['clock_ns']-s['navigation']['stamp_ns'])*1e-9 for s in samples]),
 minimum_lane_quality=min(s['navigation']['quality'] for s in samples),
 odometry_position_residual_m=math.hypot(r['final_encoder']['x']-(truth[-1]['x']-truth[0]['x']),r['final_encoder']['y']-(truth[-1]['y']-truth[0]['y'])),
 odometry_heading_residual_deg=r['final_encoder']['heading_deg']-math.degrees(truth[-1]['yaw']-truth[0]['yaw']),
 encoder_final=r['final_encoder'],checks=dict(real_arc_progress=arc_span>.2,base_within_lane=max(map(abs,errors))<.125,
 full_bounded_drive=r['travelled_m']>=.6,recorded_operator_zero=r['checks']['operator_stop_zero']))
(ROOT/'curve_metrics.json').write_text(json.dumps(metrics,indent=2))
with (ROOT/'curve_commands.csv').open('w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=['wall','ros_ns','v','omega']);writer.writeheader();writer.writerows(commands)
with (ROOT/'curve_trajectory.csv').open('w',newline='') as f:
 writer=csv.writer(f);writer.writerow(['wall','clock_ns','x','y','yaw','signed_centreline_deviation_m'])
 for p in truth: writer.writerow([p['wall'],p['clock_ns'],p['x'],p['y'],p['yaw'],deviation(p)])
plt.rcParams.update({'font.size':10,'figure.dpi':150})
fig,ax=plt.subplots(3,1,figsize=(10,8),sharex=True,constrained_layout=True)
t=[s['wall']-start for s in samples]
ax[0].plot(t,[1000*s['navigation']['lateral_error_m'] for s in samples],label='Camera forward reference section')
ax[0].plot([p['wall']-start for p in truth],[-1000*x for x in errors],label='Base: right positive (Gazebo evaluator)')
ax[0].set_ylabel('Right-of-centre error, mm');ax[0].legend(loc='upper right');ax[0].grid(alpha=.3)
ax[1].plot([x['wall']-start for x in commands],[x['v'] for x in commands],label='linear m/s')
ax[1].plot([x['wall']-start for x in commands],[x['omega'] for x in commands],label='angular rad/s');ax[1].legend();ax[1].grid(alpha=.3)
ax[2].plot(t,[s['wall']-s['navigation']['arrived'] for s in samples],label='Controller result age at sample (upper bound)')
ax[2].axhline(.6,color='red',linestyle='--',label='Unchanged safety threshold');ax[2].set_ylabel('Age, s');ax[2].set_xlabel('Wall seconds after explicit Start');ax[2].legend();ax[2].grid(alpha=.3)
fig.savefig(ROOT/'curve_errors_speeds.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(8,5),constrained_layout=True)
x=np.linspace(-.05,.25,50); angle=np.linspace(0,.3,100)
for side in [-1,0,1]:
 rr=2-side*.125
 ax.plot(np.r_[x,.25+rr*np.sin(angle)],np.r_[np.full(len(x),side*.125),2-rr*np.cos(angle)],color='gray',linestyle='--' if side==0 else '-',label='Road centre/boundaries' if side==0 else None)
ax.plot([p['x'] for p in truth],[p['y'] for p in truth],label='Actual base (Gazebo evaluator)',color='tab:blue')
ax.axis('equal');ax.set_xlim(-.05,.75);ax.set_ylim(-.17,.22);ax.set_xlabel('World x, m');ax.set_ylabel('World y, m');ax.legend();ax.grid(alpha=.3);fig.savefig(ROOT/'curve_trajectory.png');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
names=['before_fixture','shadows_only_fixture','after_fixture']
for scene in names:
 d=json.loads((ROOT/scene/'raw.json').read_text());dec=[s for s in d['decisions'] if s['wall']>d['start']+5 and s['ros_age'] is not None]
 axs[0].plot([s['wall']-d['start'] for s in dec],[s['ros_age'] for s in dec],label=scene)
axs[0].axhline(.6,color='red',linestyle='--');axs[0].set_xlabel('Wall seconds');axs[0].set_ylabel('Lane ROS age at decision, s');axs[0].legend(fontsize=8);axs[0].grid(alpha=.3)
stages=['lanes','draw_lane_overlay','mark_unavailable','objects','gui_refresh']
for i,scene in enumerate(['before_fixture','after_fixture']):
 axs[1].bar(np.arange(len(stages))+i*.35,[profiles[scene][s]['p95'] for s in stages],width=.35,label=scene)
axs[1].set_xticks(np.arange(len(stages))+.175);axs[1].set_xticklabels(['Lanes','Lane overlay','Hatching','Objects','GUI'],rotation=25);axs[1].set_ylabel('Stage p95, ms');axs[1].legend(fontsize=8)
fig.savefig(ROOT/'performance.png');plt.close(fig)
s=json.loads((ROOT/'full_safety_main/report.json').read_text())
safety_metrics=dict(success=s['success'],checks=len(s['checks']),starts=s['attempted_starts'],own_path_m=s['final_encoder']['path_m'],
 encoder_errors=s['final_encoder']['errors'],command_period_s=stats([b[0]-a[0] for a,b in zip(s['commands'],s['commands'][1:])]),
 obstacle_stop_latency_s=s['obstacle_stop_latency_s'],estop_zero_latency_s=s['estop_zero_latency_s'])
(ROOT/'safety_metrics.json').write_text(json.dumps(safety_metrics,indent=2))
with (ROOT/'safety_commands.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['wall','v','omega']);w.writerows(s['commands'])
fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True);base=s['commands'][0][0]
ax.plot([c[0]-base for c in s['commands']],[c[1] for c in s['commands']],label='Published v, m/s')
for key in ['obstacle_inserted_wall','camera_lost_wall','estop_trigger_wall']:
 ax.axvline(s[key]-base,linestyle='--',label=key.replace('_wall','').replace('_',' '))
ax.set_xlabel('Wall seconds');ax.set_ylabel('Published command');ax.grid(alpha=.3);ax.legend(fontsize=8);fig.savefig(ROOT/'full_safety_commands.png');plt.close(fig)
print(json.dumps({k:v for k,v in metrics.items() if k!='encoder_final'},indent=2))
selected={
 'encoder_sync':'regressions/repeat/encoder_sync/live.json',
 'images':'regressions/repeat/images/live.json',
 'perspective':'regressions/perspective/live.json',
 'lanes':'regressions/final_lanes/lanes/live_motion.json',
 'objects':'regressions/objects/live.json',
 'lidar':'regressions/lidar/live_motion.json',
 'manual':'regressions/complete_manual/panel/manual_live.json',
 'layouts':'regressions/layouts/live.json',
 'offline':'regressions/offline/offline.json'}
regressions={}
for name,path in selected.items():
 if not (ROOT/path).exists():regressions[name]={'missing':path};continue
 data=json.loads((ROOT/path).read_text())
 regressions[name]=dict(path=path,success=data.get('success'),error=data.get('error'),checks=len(data.get('checks',{})),
  stages=len(data.get('stages',data.get('phases',[]))))
(ROOT/'regression_summary.json').write_text(json.dumps(regressions,indent=2))
archive=zipfile.ZipFile(ROOT/'baseline_sources.zip');project=ROOT.parents[1]
config_checks={};patch=[]
for name in archive.namelist():
 if name.endswith('/') or name.endswith('.pyc'):continue
 path=project/('apps/'+name if name.startswith('robot_panel/') else name)
 if not path.exists():continue
 old=archive.read(name)
 if name.startswith('config/'):
  config_checks[name]=old==path.read_bytes()
 if name.endswith(('.py','.md')):
  patch.extend(difflib.unified_diff(old.decode('utf-8').splitlines(),path.read_text(encoding='utf-8').splitlines(),fromfile='baseline/'+name,tofile=str(path.relative_to(project)),lineterm=''))
(ROOT/'configuration_unchanged.json').write_text(json.dumps(config_checks,indent=2))
(ROOT/'production_changes.patch').write_text('\n'.join(patch)+'\n')
repositories={}
for path in (project/'catkin_ws/src').iterdir():
 if (path/'.git').exists():
  repositories[path.name]={'head':subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip(),
    'status':subprocess.check_output(['git','-c','core.autocrlf=true','-c','core.filemode=false','-C',str(path),'status','--porcelain'],text=True),
    'method':'Match Windows checkout CRLF normalization; ignore WSL-mounted mode bits; no file contents changed'}
(ROOT/'robotis_sources.json').write_text(json.dumps(repositories,indent=2))
