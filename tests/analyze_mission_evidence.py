"""Read saved reports only; evaluator data never returns to the controller."""
import csv,json,math,pathlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1];OUT=ROOT/'evidence/autorace_mission'
summary=[]
for path in sorted(OUT.glob('*/report.json')):
    r=json.loads(path.read_text());samples=r.get('samples',[])
    if not samples or 'mission' not in samples[0]:continue
    times=[s['wall'] for s in samples];t0=times[0]
    truth=r.get('truth',[]);commands=r.get('commands',[])
    movement=[c for c in commands if abs(c['v'])+abs(c['omega'])>1e-9]
    actual_path=sum(math.hypot(b['pose'][0]-a['pose'][0],b['pose'][1]-a['pose'][1]) for a,b in zip(truth,truth[1:]))
    periods=np.diff([c['wall'] for c in commands])
    row=dict(name=path.parent.name,checks_ok=r.get('success'),reason=r.get('reason'),
        own_path_m=r.get('max_own_path_m'),evaluation_path_m=actual_path,
        start_truth=truth[0] if truth else None,end_truth=truth[-1] if truth else None,
        motion_wall_s=(movement[-1]['wall']-movement[0]['wall']) if movement else 0,
        motion_sim_s=(movement[-1]['clock_ns']-movement[0]['clock_ns'])*1e-9 if movement else 0,
        completed=r.get('mission_at_stop',{}).get('result',{}).get('completed',[]),
        max_v=max((abs(c['v']) for c in commands),default=0),max_omega=max((abs(c['omega']) for c in commands),default=0),
        command_period_median_s=float(np.median(periods)) if len(periods) else None,
        command_period_max_s=float(max(periods)) if len(periods) else None,
        min_lane_quality_while_moving=min((s['navigation'].get('quality',0) for s in samples if s['command'][0]>0),default=None),
        max_camera_age_s={k:max((s['health'][k]['age'] or 0 for s in samples),default=0) for k in ('front','line')},
        camera_fps_median={k:float(np.median([s['health'][k]['rate_hz'] for s in samples])) for k in ('front','line')},
        localization_updates=r.get('localization',{}).get('result',{}).get('success_count'),
        lidar_blocked_samples=sum(s['navigation'].get('lidar',{}).get('clear') is False for s in samples),
        attempted_starts=r.get('attempted_starts'),operator_interventions=r.get('operator_interventions'),
        actual_stop=r.get('checks',{}).get('actual_stop'),finish=r.get('finish',False),
        collisions='No collision observed in available lidar/pose/video evidence; contact instrumentation absent, not a complete collision proof')
    row['command_motion_wall_s']=sum(max(0,b['wall']-a['wall']) for a,b in zip(commands,commands[1:]) if abs(a['v'])+abs(a['omega'])>1e-9)
    row['command_motion_sim_s']=sum(max(0,(b['clock_ns']-a['clock_ns'])*1e-9) for a,b in zip(commands,commands[1:]) if abs(a['v'])+abs(a['omega'])>1e-9)
    row['command_zero_wall_s']=sum(max(0,b['wall']-a['wall']) for a,b in zip(commands,commands[1:]) if abs(a['v'])+abs(a['omega'])<=1e-9)
    row['mission_transitions']=r.get('mission_at_stop',{}).get('log',[])
    summary.append(row)
    with (path.parent/'timeline.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['wall_s','ros_s','mission','stage','own_path_m','v_m_s','omega_rad_s','Q','light','sigma_xy_m','sigma_heading_deg','front_age_s','line_age_s'])
        for s in samples:
            m=s['mission'];w.writerow([s['wall']-t0,s['clock_ns']*1e-9,m['state'],m['stage'],m['path_m'],*s['command'],s['navigation'].get('quality'),m['light'],m.get('position_sigma_m'),m.get('heading_sigma_deg'),s['health']['front']['age'],s['health']['line']['age']])
    if not movement:continue
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    ts=[c['wall']-t0 for c in commands];axes[0,0].step(ts,[c['v'] for c in commands],where='post',label='v, m/s');axes[0,0].step(ts,[c['omega'] for c in commands],where='post',label='omega, rad/s');axes[0,0].legend();axes[0,0].set_title('Actual /cmd_vel subscriber')
    axes[0,1].plot([x-t0 for x in times],[s['navigation'].get('quality',0) for s in samples],label='Lane Q')
    axes[0,1].axhline(.65,color='red',ls='--',label='Unchanged threshold 0.65');axes[0,1].legend();axes[0,1].set_ylim(0,1.02)
    axes[1,0].plot([x-t0 for x in times],[s['mission']['path_m'] for s in samples],label='Own wheels')
    if truth:
        distances=[0.]
        for a,b in zip(truth,truth[1:]):distances.append(distances[-1]+math.hypot(b['pose'][0]-a['pose'][0],b['pose'][1]-a['pose'][1]))
        axes[1,0].plot([s['wall']-t0 for s in truth],distances,label='Gazebo evaluation only')
        axes[1,1].plot([s['pose'][0] for s in truth],[s['pose'][1] for s in truth],label='Truth, evaluation only')
    poses=[s['mission'].get('pose') for s in samples];poses=[p for p in poses if p]
    if poses:axes[1,1].plot([p[0] for p in poses],[p[1] for p in poses],label='Estimated map pose')
    axes[1,1].set_xlabel('X map, m');axes[1,1].set_ylabel('Y map, m');axes[1,1].set_aspect('equal',adjustable='datalim');axes[1,1].legend(fontsize=8);axes[1,0].legend()
    for ax in axes.flat:ax.grid(alpha=.3)
    for ax in (axes[0,0],axes[0,1],axes[1,0]):ax.set_xlabel('Wall time since sampling, s')
    axes[1,0].set_ylabel('Path, m');fig.suptitle(path.parent.name+' — staged trial, NOT a full AutoRace finish')
    fig.savefig(path.parent/'metrics.png',dpi=150);fig.savefig(path.parent/'metrics.svg');plt.close(fig)
    trajectory=r.get('localization',{}).get('trajectory',[])
    comparisons=[]
    if truth:
        gt_ns=np.array([g['clock_ns'] for g in truth],dtype=float)
        gt_xy=np.array([g['pose'] for g in truth]);gt_yaw=np.unwrap(gt_xy[:,2])
        for point in trajectory:
            ns=point['stamp_ns']
            if not gt_ns[0]<=ns<=gt_ns[-1]:continue
            gt=[float(np.interp(ns,gt_ns,gt_xy[:,i])) for i in (0,1)]+[float(np.interp(ns,gt_ns,gt_yaw))]
            raw=point['raw_in_map'];corrected=point['corrected']
            wrap=lambda a:math.atan2(math.sin(a),math.cos(a))
            comparisons.append(dict(stamp_ns=ns,truth=gt,raw=raw,corrected=corrected,
                raw_xy_error_m=math.hypot(raw[0]-gt[0],raw[1]-gt[1]),corrected_xy_error_m=math.hypot(corrected[0]-gt[0],corrected[1]-gt[1]),
                raw_heading_error_deg=math.degrees(wrap(raw[2]-gt[2])),corrected_heading_error_deg=math.degrees(wrap(corrected[2]-gt[2]))))
    if comparisons:
        with (path.parent/'trajectory_comparison.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['stamp_ns','truth_x','truth_y','truth_yaw','raw_x','raw_y','raw_yaw','corrected_x','corrected_y','corrected_yaw','raw_xy_error_m','corrected_xy_error_m','raw_heading_error_deg','corrected_heading_error_deg'])
            for c in comparisons:w.writerow([c['stamp_ns'],*c['truth'],*c['raw'],*c['corrected'],c['raw_xy_error_m'],c['corrected_xy_error_m'],c['raw_heading_error_deg'],c['corrected_heading_error_deg']])
        row['approximate_final_pose_error_m']={k:comparisons[-1][k] for k in ('raw_xy_error_m','corrected_xy_error_m')}
        fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
        ct=[(c['stamp_ns']-comparisons[0]['stamp_ns'])*1e-9 for c in comparisons]
        for field,label in [('raw_xy_error_m','Own wheels + initial map seed'),('corrected_xy_error_m','Landmark-corrected estimate')]:axes[0,0].plot(ct,[c[field] for c in comparisons],label=label)
        axes[0,0].set_ylabel('Approx. position error, m');axes[0,0].legend(fontsize=8)
        axes[0,1].plot(ct,[c['raw_heading_error_deg'] for c in comparisons],label='Raw heading');axes[0,1].plot(ct,[c['corrected_heading_error_deg'] for c in comparisons],ls='--',label='Corrected heading (not independently observed)');axes[0,1].set_ylabel('Approx. heading error, deg');axes[0,1].legend(fontsize=8)
        st=[(s['clock_ns']-comparisons[0]['stamp_ns'])*1e-9 for s in samples]
        axes[1,0].plot(st,[s['navigation'].get('lateral_error_m') for s in samples],label='Measured lane error, m');axes[1,0].axhline(.07,color='red',ls='--');axes[1,0].axhline(-.07,color='red',ls='--');axes[1,0].legend(fontsize=8)
        for key in ('front','line','scan'):axes[1,1].plot(st,[s['health'][key]['age'] for s in samples],label=key)
        axes[1,1].axhline(.6,color='red',ls='--',label='Source limit 0.6s');axes[1,1].set_ylabel('Reported source age, wall s');axes[1,1].legend(fontsize=8)
        for ax in axes.flat:ax.grid(alpha=.3);ax.set_xlabel('ROS time relative to first comparison, s')
        fig.suptitle(path.parent.name+' — evaluation only; truth service sampling/interpolation is approximate')
        fig.savefig(path.parent/'errors.png',dpi=150);fig.savefig(path.parent/'errors.svg');plt.close(fig)
(OUT/'summary_metrics.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
print(json.dumps([{k:r[k] for k in ('name','own_path_m','evaluation_path_m','completed','finish')} for r in summary],indent=2))
