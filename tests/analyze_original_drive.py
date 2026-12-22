"""Offline stock geometry, recorded LaserScan replay and independent trial scoring."""
from collections import Counter
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from robot_panel.curve_safety import footprint_clearance, swept_sector
from robot_panel.lidar_processing import RigidTransform
from robot_panel.original_route import OriginalRoute


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'evidence/autorace_original_drive'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def phase_a(route, rectangles):
    config=load(ROOT/'config/autorace_original_route.json')
    survey=load(ROOT/config['survey'])
    assert survey['radius_midpoints_equal_tangent_m']==route.radius
    rows=[]
    for label,directory in [('stock',p) for p in sorted((ROOT/'evidence/autorace_curve_visibility').glob('*/'))]+[
            ('volume',p) for p in sorted((ROOT/'evidence/autorace_curve_calibration/lidar_fixture').glob('*/'))]:
        if not (directory/'scans.json').is_file():
            continue
        tf=load(directory/'stationary.json')['scan_tf']
        rigid=RigidTransform(tuple(tf['translation']),tuple(tf['quaternion']))
        scans=load(directory/'scans.json')
        for curvature in (0.,1/route.radius):
            args=[dict(now=s['arrived'],clock_ns=s['clock_ns'],gazebo_no_return=True) for s in scans]
            discs=[swept_sector(s,rigid,.01,curvature,**a) for s,a in zip(scans,args)]
            exact=[swept_sector(s,rigid,.01,curvature,rectangles=rectangles,**a) for s,a in zip(scans,args)]
            rows.append(dict(source=label,station=directory.name,curvature=curvature,n=len(scans),
                             disc=dict(Counter(r['reason'] for r in discs)),
                             footprint=dict(Counter(r['reason'] for r in exact)),
                             footprint_blocked_indices=[r.get('blocked_indices') for r in exact]))
    samples=[]
    for s in np.linspace(0,route.end_arc+.09,151):
        x,y=route.point(s)
        h=route.tangent(s)
        _,_,_,goal,local=route.target(x,y,h)
        k=2*local[1]/sum(v*v for v in local)
        samples.append(dict(s_m=float(s),xy_m=[x,y],heading_rad=h,lookahead_m=route.lookahead(s),goal=goal,
                            kappa_m_inv=k,omega_at_001_rad_s=.01*k))
    sensitivity=[]
    for s in (route.curve_start-.025, route.curve_start+route.radius*math.pi/4, route.end_arc-.025):
        x,y=route.point(s)
        tangent=route.tangent(s)
        for lookahead in (.045,.055,.07,.12):
            gx,gy=route.point(s+lookahead)
            omegas=[]
            for offset in (-.005,0.,.005):
                dx=gx-(x-offset*math.sin(tangent))
                dy=gy-(y+offset*math.cos(tangent))
                for error in (-3.,0.,3.):
                    heading=tangent+math.radians(error)
                    local_y=-math.sin(heading)*dx+math.cos(heading)*dy
                    omegas.append(.02*local_y/(dx*dx+dy*dy))
            sensitivity.append(dict(s_m=s,lookahead_m=lookahead,nominal_omega=omegas[4],
                                    min_omega=min(omegas),max_omega=max(omegas)))
    save(OUT/'phase-a.json',dict(nominal_omega=.01/route.radius, nominal_lidar_approach=load(
        ROOT/'evidence/autorace_curve_optimization/approach.json')['nominal_straight'],
        waypoints=samples, lookahead_sensitivity=sensitivity, lidar_replay=rows, candidate_same_plane_only=True,
        applied_to_runtime=False))
    fig,ax=plt.subplots(figsize=(8.2,4.2),constrained_layout=True)
    ax.plot(*zip(*(r['xy_m'] for r in samples)),label='Stock survey axis')
    ax.axvline(route.approach_end,ls='--',color='gray',label='Phase C limit')
    ax.scatter([.5],[-1.95-config['origin_world_m'][1]],label='Traffic light collision center')
    ax.set(xlabel='Local x, m',ylabel='Local y, m',aspect='equal'); ax.grid(alpha=.2); ax.legend()
    fig.savefig(OUT/'route.png',dpi=145); plt.close(fig)


def assess(folder, route,rectangles,paint_half_width):
    report=load(folder/'approach/report.json')
    command=report['commands']
    active=[i for i,c in enumerate(command) if abs(c['v'])+abs(c['omega'])>1e-9]
    recorded=list(map(json.loads,(folder/'truth.jsonl').read_text().splitlines()))
    if not active:
        save(folder/'assessment.json',dict(motion=False, reason=report['stop_reason'],
            starts=report['attempted_starts'], sampled_commands=len(command), scans=len(report.get('raw_scans',[])),
            first_observation=recorded[0] if recorded else None, last_observation=recorded[-1] if recorded else None))
        return
    start=command[active[0]]['wall']
    poses=[p for p in recorded if p['wall']>=start-.14]
    y0=load(ROOT/'config/autorace_original_route.json')['origin_world_m'][1]
    local=[(p['x']-.8,p['y']-y0,p['yaw']) for p in poses]
    pose_gap=max((math.hypot(x2-x1,y2-y1)+.125*abs(h2-h1)
                  for (x1,y1,h1),(x2,y2,h2) in zip(local,local[1:])),default=0.)
    margins=footprint_clearance(rectangles,[(x-route.curve_start,y,h) for x,y,h in local],
                                route.radius,route.width,paint_half_width,0.,max(.004,pose_gap))
    states=[route.target(x,y,h) for x,y,h in local]
    own=report.get('travelled_m')
    if own is None:
        own=report['final_encoder']['path_m']-report['drive_baseline']['encoder']['path_m']
    payload=dict(motion=True,success=report['success'],start=poses[0],end=poses[-1],
                 gazebo_path_m=sum(math.hypot(b['x']-a['x'],b['y']-a['y']) for a,b in zip(poses,poses[1:])),
                 wheel_path_m=own,yaw_delta_deg=math.degrees(poses[-1]['yaw']-poses[0]['yaw']),
                 max_lateral_m=max(abs(s[1]) for s in states),max_heading_deg=max(abs(math.degrees(s[2])) for s in states),
                 sampled_body_margin_m=margins['usable_margin_m'],max_v=max(c['v'] for c in command),
                 max_abs_omega=max(abs(c['omega']) for c in command),starts=report['attempted_starts'],
                 support=dict(Counter(s['navigation'].get('visual_support') for s in report['samples'] if s['navigation']['following'])),
                 publisher=report.get('cmd_vel_publishers'),scans=len(report.get('raw_scans',[])),
                 nonzero_commands=len(active), reason=report['stop_reason'])
    save(folder/'assessment.json',payload)
    fig,axs=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    axs[0].plot([0,route.approach_end],[0,0],label='Survey axis')
    axs[0].plot([x for x,_,_ in local],[y for _,y,_ in local],label='Independent Gazebo')
    axs[0].set(xlabel='Local x, m',ylabel='Local y, m')
    for key in ('v','omega'):
        axs[1].plot([c['wall']-start for c in command],[c[key] for c in command],label=key)
    axs[1].set(xlabel='Wall time from start, s',ylabel='Command, SI')
    for ax in axs:
        ax.legend(); ax.grid(alpha=.2)
    fig.savefig(folder/'motion.png',dpi=145); plt.close(fig)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    route=OriginalRoute.load()
    footprint=load(ROOT/'evidence/autorace_curve_visibility/clearance.json')
    rectangles=footprint['rectangles']
    phase_a(route,rectangles)
    for folder in OUT.glob('trial-*'):
        if (folder/'approach/report.json').is_file() and (folder/'truth.jsonl').is_file():
            assess(folder,route,rectangles,footprint['paint_half_allowance_m'])
