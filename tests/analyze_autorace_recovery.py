"""Replay A4 lidar with independent pose, and summarize Gazebo health traces."""
from collections import Counter
import json
import math
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_original_drive import ROOT, assess, load, save
from robot_panel.curve_safety import footprint_clearance, swept_sector
from robot_panel.lidar_processing import RigidTransform


OUT = ROOT/'evidence/autorace_original_drive_recovery'
STABILITY = ROOT/'evidence/autorace_original_drive_stability'


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def evaluate_lidar():
    from robot_panel.original_route import OriginalRoute

    folder = STABILITY/'trial-A4'
    a4 = load(folder/'approach/report.json')
    decision = next(r for r in a4['navigation_timing'] if 'Препятствие' in r.get('reason',''))
    reading = min(a4['raw_scans'],key=lambda r: abs(r['wall']-decision['scan_arrived']))
    scan = dict(reading, arrived=decision['scan_arrived'], frame='base_scan',
                angle_max=reading['angle_min']+(len(reading['ranges'])-1)*reading['angle_increment'])
    stop = next(r for r in a4['samples'] if r['navigation'].get('lidar',{}).get('clear') is False)
    point = stop['navigation']['lidar']['blocked_points'][0]
    transform = RigidTransform((-.032,0.,.172),(0.,0.,0.,1.))
    ranges = np.array([float(r) for r in scan['ranges']])
    angles = scan['angle_min']+np.arange(len(ranges))*scan['angle_increment']
    finite = np.flatnonzero(np.isfinite(ranges))
    index = min(finite,key=lambda i: math.dist(point,transform.xy(ranges[i]*math.cos(angles[i]),ranges[i]*math.sin(angles[i]))))
    exact = transform.xy(ranges[index]*math.cos(angles[index]),ranges[index]*math.sin(angles[index]))
    if math.dist(point,exact)>.00001:
        raise ValueError('No raw ray matches the recorded controller point')
    pose = min(jsonl(folder/'truth.jsonl'),key=lambda r: abs(r['clock_ns']-scan['stamp_ns']))
    yaw = pose['yaw']
    world_point = (pose['x']+exact[0]*math.cos(yaw)-exact[1]*math.sin(yaw),
                   pose['y']+exact[0]*math.sin(yaw)+exact[1]*math.cos(yaw))
    model = ROOT/'catkin_ws/src/turtlebot3_simulations/turtlebot3_gazebo/models/turtlebot3_autorace_2020/traffic_light_green/model.sdf'
    collision = ET.parse(model).find('.//collision')
    lx,ly,_,_,_,light_yaw = map(float,collision.findtext('pose').split())
    hx,hy,_ = (float(s)/2 for s in collision.findtext('geometry/box/size').split())
    dx,dy = world_point[0]-lx,world_point[1]-ly
    light_x,light_y = math.cos(light_yaw)*dx+math.sin(light_yaw)*dy, -math.sin(light_yaw)*dx+math.cos(light_yaw)*dy
    gap_to_box = math.hypot(max(0.,abs(light_x)-hx),max(0.,abs(light_y)-hy))
    outline = load(ROOT/'evidence/autorace_curve_visibility/clearance.json')
    rectangles = outline['rectangles']
    route = OriginalRoute.load()
    y0 = load(ROOT/'config/autorace_original_route.json')['origin_world_m'][1]
    samples = np.linspace(pose['x'],1.504716770495493,220)
    offsets = []
    for lateral in (-.010,0.,.005,.010):
        poses = [(x-1.504716770495493,lateral,0.) for x in samples]
        lane = footprint_clearance(rectangles,poses,route.radius,route.width,outline['paint_half_allowance_m'],0.,.002)
        gap = y0+lateral+min(rect[1] for rect in rectangles.values())-(ly+hx+hy*abs(math.cos(light_yaw)))
        offsets.append(dict(lateral_m=lateral, box_gap_lower_m=gap, min_margin_to_paint_m=lane['usable_margin_m']))
    args = dict(now=decision['decision'],clock_ns=scan['stamp_ns'],gazebo_no_return=True)
    replays = []
    for speed in (.01,.012):
        for curvature in (-.25,0.,.061,.25):
            disc=swept_sector(scan,transform,speed,curvature,**args)
            shape=swept_sector(scan,transform,speed,curvature,rectangles=rectangles,**args)
            replays.append(dict(speed=speed,curvature=curvature,disc=disc,footprint=shape))
    actual_centres=stop['navigation']['lidar']['centres']
    closest_to_legacy_centre=min(math.dist(point,c) for c in actual_centres)
    stop_first=next(c for c in a4['commands'] if c['wall']>=decision['decision'] and c['v']==c['omega']==0.)
    ground=jsonl(folder/'truth.jsonl')
    stopped=next(r for r in ground if r['wall']>=stop_first['wall'] and abs(r['v'])<.0005)
    fixture = {}
    fixture_root = ROOT/'evidence/autorace_curve_calibration/lidar_fixture'
    for case in ('clear','in_corridor','outside_corridor','near_clip','low'):
        directory = fixture_root/case
        source = load(directory/'stationary.json')['scan_tf']
        rigid = RigidTransform(tuple(source['translation']),tuple(source['quaternion']))
        scans = load(directory/'scans.json')
        fixture[case] = dict(Counter(swept_sector(r,rigid,.01,0.,now=r['arrived'],clock_ns=r['clock_ns'],
                                                gazebo_no_return=True,rectangles=rectangles)['reason'] for r in scans))
    bad_grid = dict(scan, angle_increment=scan['angle_increment']*1.1)
    bad_echo = dict(scan, ranges=['nan',*scan['ranges'][1:]])
    fixture['broken_grid'] = swept_sector(bad_grid,transform,.01,0.,rectangles=rectangles,**args)['reason']
    fixture['unknown_echo'] = swept_sector(bad_echo,transform,.01,0.,rectangles=rectangles,**args)['reason']
    save(OUT/'lidar-a4.json',dict(ray_index=int(index), angle_deg=float(math.degrees(angles[index])%360),
        range_m=float(ranges[index]), recovered_xy=exact, matching_residual_m=math.dist(point,exact),
        pose=pose, world_echo=world_point, distance_to_light_box_m=gap_to_box,
        scan_stamp_ns=scan['stamp_ns'], observer_stamp_skew_ms=(pose['clock_ns']-scan['stamp_ns'])*1e-6,
        legacy=stop['navigation']['lidar'], closest_to_legacy_centre_m=closest_to_legacy_centre,
        replays=replays, offset_cases=offsets, fixture_checks=fixture,
        decision_to_zero_wall_s=stop_first['wall']-decision['decision'],
        scan_to_stationary_sim_s=(stopped['clock_ns']-scan['stamp_ns'])*1e-9,
        scan_to_stationary_x_m=stopped['x']-pose['x'],
        configured_reaction_m=.012*.35, configured_braking_m=.012**2/(2*.03)))


def evaluate_contacts(folder):
    path=folder/'manual-contact-run.json'
    if not path.is_file() or not (folder/'contacts.tsv').is_file():
        return
    trial=load(path)
    contacts=[]
    for line in (folder/'contacts.tsv').read_text().splitlines():
        row=line.split('\t')
        if len(row)>=5:
            try:
                contacts.append((float(row[1]),row[2],row[3]))
            except ValueError:
                continue
    if not trial.get('start'):
        return
    pose=np.asarray(trial['poses'])
    pose=pose[pose[:,0]>=trial['start'][0]]
    if not len(pose):
        return
    sim=pose[:,1]*1e-9
    x=pose[:,2]
    pairs=Counter((a,b) for t,a,b in contacts if sim[0] <= t <= sim[-1])
    health=jsonl(folder/'health.jsonl')[1:]
    wheel_names=('wheel_left_joint','wheel_right_joint')
    joints=[item for row in health for item in row['inputs'].get('joints',[])
            if all(n in item[2] and item[2].index(n)<len(item[3]) for n in wheel_names)]
    wheel_samples=[]
    for a,b in zip(joints,joints[1:]):
        dt=(b[1]-a[1])*1e-9
        if not .005 <= dt <= .10:
            continue
        omega=[math.remainder(b[3][b[2].index(n)]-a[3][a[2].index(n)],2*math.pi)/dt for n in wheel_names]
        wheel_samples.append([(a[1]+b[1])*.5e-9,*omega])
    checkpoints=[]
    for target in (.8504,.9461):
        window=(abs(x-target)<.004)
        indexes=np.flatnonzero(window)
        if not len(indexes):
            continue
        first,last=sim[indexes[0]],sim[indexes[-1]]
        this=Counter((a,b) for t,a,b in contacts if first<=t<=last)
        wheel=[v for v in wheel_samples if first<=v[0]<=last]
        checkpoints.append(dict(target_x=target, start_sim=first, end_sim=last,
            min_speed_m_s=float(np.min(abs(pose[window,6]))),
            stationary_samples=int(np.count_nonzero(abs(pose[window,6])<.0005)),
            contacts=[[*pair,count] for pair,count in this.items()], wheel_rad_s=wheel))
    save(folder/'contact-analysis.json',dict(success=trial['success'], reason=trial['reason'],
        final_x=float(x[-1]), contacts=[[*pair,count] for pair,count in pairs.items()], checkpoints=checkpoints,
        wheel_speed_source='finite differences of real JointState angles; velocity field is empty'))
    fig,axs=plt.subplots(2,1,figsize=(9,5.7),sharex=True,constrained_layout=True)
    axs[0].plot(sim-sim[0],x,label='Independent Gazebo X')
    axs[1].plot(sim-sim[0],pose[:,6],label='Gazebo body vx')
    if wheel_samples:
        wheel=[(t,.033*(left+right)/2) for t,left,right in wheel_samples if sim[0]<=t<=sim[-1]]
        if wheel:
            t,v=map(np.asarray,zip(*wheel))
            axs[1].plot(t-sim[0],v,label='Wheel velocity x nominal',alpha=.7)
    for ax in axs:
        for row in checkpoints:
            ax.axvspan(row['start_sim']-sim[0],row['end_sim']-sim[0],color='gray',alpha=.18)
        ax.legend()
        ax.grid(alpha=.23)
    axs[0].set_ylabel('m')
    axs[1].set(ylabel='m/s',xlabel='Simulation seconds')
    fig.savefig(folder/'contact-motion.png',dpi=145)
    plt.close(fig)


def main():
    evaluate_lidar()
    a5 = jsonl(STABILITY/'trial-A5/truth.jsonl')
    a5 = [r for r in a5 if 76.55 < r['wall'] < 78.4]
    if a5:
        fig,axs=plt.subplots(2,1,figsize=(8.5,4.5),sharex=True,constrained_layout=True)
        wall=[r['wall']-a5[0]['wall'] for r in a5]
        axs[0].plot(wall,[(r['clock_ns']-a5[0]['clock_ns'])*1e-9 for r in a5],'.-')
        axs[0].set_ylabel('Gazebo sim time, s')
        axs[1].plot(wall,[(r['x']-a5[0]['x'])*1000 for r in a5],'.-')
        axs[1].set_ylabel('Gazebo X change, mm')
        axs[1].set_xlabel('Wall time, s')
        for ax in axs:
            ax.grid(alpha=.25)
        fig.savefig(OUT/'a5-clock.png',dpi=145)
        plt.close(fig)
    for folder in sorted(OUT.glob('live-*')):
        trace=folder/'health.jsonl'
        if not trace.is_file():
            continue
        data=jsonl(trace)[1:]
        if not data:
            continue
        start=data[0]['wall']
        topics={key:[item for row in data for item in row['inputs'].get(key,[])]
                for key in ('clock','joints','front','line','scan')}
        gaps={}
        for key,rows in topics.items():
            intervals=[(b[0]-a[0],a[0],b[0],(b[1]-a[1])*1e-9) for a,b in zip(rows,rows[1:])]
            paused = [r['gazebo_stats'][0] for r in data
                      if r.get('gazebo_stats',[None,''])[1].rstrip().endswith(', T')]
            unpaused=[row for row in intervals if not any(row[1]-.22<=t<=row[2]+.22 for t in paused)]
            gaps[key]=dict(n=len(rows), median_s=float(np.median([r[0] for r in intervals])) if intervals else None,
                           largest=sorted(intervals,reverse=True)[:8],
                           largest_without_pause_flag=sorted(unpaused,reverse=True)[:8])
        values=[r['world'] for r in data if isinstance(r.get('world',[None,None,None])[2],(int,float))]
        last_world={}
        for request,response,sim in values:
            last_world[response]=sim
        wall=np.array(list(last_world))-start
        sim=np.array(list(last_world.values()))
        cmd=[item for row in data for item in row['commands']]
        panel={}
        for trace_path in folder.glob('panel-trace*.jsonl'):
            for name,before,after,key in jsonl(trace_path):
                panel.setdefault(name+(':'+key if key else ''),[]).append((after-before)*1000)
        timing={key:dict(n=len(vals), median_ms=float(np.median(vals)),p95_ms=float(np.percentile(vals,95)),
                         max_ms=max(vals)) for key,vals in panel.items()}
        psi=lambda r,k:int(r['pressure'][k][0].split('total=')[1])
        total_ticks=np.array([sum(r['cpu_ticks'][:8]) for r in data],dtype=float)
        idle_ticks=np.array([sum(r['cpu_ticks'][3:5]) for r in data],dtype=float)
        cpu=np.divide(np.diff(total_ticks-idle_ticks),np.maximum(1.,np.diff(total_ticks)))
        resources=[r['wall']-start for r in data]
        save(folder/'health-summary.json',dict(duration_s=data[-1]['wall']-start, topic_gaps=gaps,
            world_repeated=int(np.count_nonzero(np.diff(sim)==0)), commands=len(cmd),
            command_nonzero=sum(abs(r[1])+abs(r[2])>1e-9 for r in cmd),
            max_command_gap_s=max((b[0]-a[0] for a,b in zip(cmd,cmd[1:]) if b[0]-a[0]<1),default=None),
            minimum_memory_mib=min(r['memory_kib'] for r in data)/1024,
            minimum_swap_mib=min(r['swap_kib'] for r in data)/1024,
            host_busy_fraction_p95=float(np.percentile(cpu,95)) if len(cpu) else None,
            panel_timing=timing,
            pressure_some_s={k:(psi(data[-1],k)-psi(data[0],k))*1e-6 for k in ('cpu','memory','io')},
            gazebo_states=dict(Counter(r['gzserver']['state'] for r in data))))
        if not len(sim):
            continue
        fig,axs=plt.subplots(4,1,figsize=(10,7.4),sharex=True,constrained_layout=True)
        axs[0].plot(wall,sim-sim[0],label='Gazebo service physics time')
        clock=topics['clock']
        if clock:
            axs[0].plot([r[0]-start for r in clock],[r[1]*1e-9-sim[0] for r in clock],ls='--',label='ROS /clock')
        axs[1].plot(wall[1:],np.divide(np.diff(sim),np.diff(wall)),label='Gazebo sim / wall')
        axs[2].plot(resources[1:],100*cpu,label='WSL CPU busy, %')
        axs[3].plot(resources,[r['memory_kib']/1024 for r in data],label='Available WSL MiB')
        for ax in axs:
            ax.legend()
            ax.grid(alpha=.25)
        axs[3].set_xlabel('Wall seconds')
        fig.savefig(folder/'clock-health.png',dpi=145)
        plt.close(fig)
    evaluate_contacts(OUT/'live-contacts')
    from robot_panel.original_route import OriginalRoute
    footprint=load(ROOT/'evidence/autorace_curve_visibility/clearance.json')
    for autonomous in sorted(OUT.glob('live-A*')):
        if (autonomous/'approach/report.json').is_file() and (autonomous/'truth.jsonl').is_file():
            assess(autonomous,OriginalRoute.load(),footprint['rectangles'],footprint['paint_half_allowance_m'])


if __name__=='__main__':
    main()
