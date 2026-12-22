"""Create the engineering plan and score the separate Gazebo truth recording."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from robot_panel.curve_safety import footprint_clearance
from robot_panel.route_trial import RouteTrial


ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'evidence/teaching_track'
sys.path.insert(0,str(ROOT/'scripts'))
from build_teaching_track import branch_strips, paint_runs, road


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def draw_layout(g):
    fig,ax=plt.subplots(figsize=(10.5,8),constrained_layout=True)
    ax.set_facecolor('#26313c')
    parts=road()
    course=[p for part in parts for p in part[:-1]]+[parts[0][0]]
    for side,color in ((1,'#ffd532'),(-1,'white')):
        for strip in paint_runs(course,side)+branch_strips(side):
            ax.plot([p[0] for p in strip],[p[1] for p in strip],color=color,linewidth=1.5)
    ax.plot([p[0] for p in course],[p[1] for p in course],color='#83d9fb',linestyle=':',alpha=.8,label='Route axis')
    for x,y,w,h in g['maze_walls']:
        ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,color='#bcc4ca'))
    for x,y,r in g['maze_cylinders']:
        ax.add_patch(Circle((x,y),r,color='#ef9e59'))
    for i,(x,y) in enumerate(g['occupied_bay_positions'],1):
        ax.add_patch(Rectangle((x-.26,y-.38),.52,.76,fill=False,edgecolor='white'))
        ax.text(x,y,str(i),ha='center',va='center',color='white')
    for i,(x,y) in enumerate(g['junctions']):
        ax.annotate(f'T{i+1}',(x,y),xytext=(x+.1,y+.22),color='white',arrowprops={'arrowstyle':'-','color':'white'})
    ax.plot([-1.94,-1.94],[3.92,4.48],color='#fd776e',linewidth=3,label='Barrier')
    for name,x,y,tx,ty in (('START / FINISH',0,0,-.6,-.7),('Traffic light',.36,-.44,.66,-.72),
                            ('R = 0.60 m',.60,.12,1.28,.15),('Checkpoint',.86,g['control_y_m'],1.26,.88),
                            ('STOP',-1.29,4.2,-1.65,4.65),('Maze',-2.5,.5,-2.85,1.05)):
        ax.annotate(name,(x,y),xytext=(tx,ty),color='white',arrowprops={'arrowstyle':'-','color':'white'})
    for x,y,dx,dy in ((-.18,0,.19,0),(.86,3.04,0,.24),(-2.63,4.2,-.26,0),(-4.4,2.77,0,-.24)):
        ax.arrow(x,y,dx,dy,width=.012,head_width=.105,color='#80e3b8',length_includes_head=True)
    ax.set(aspect='equal',xlim=(-5.05,1.96),ylim=(-1.05,5),xlabel='x, m',ylabel='y, m',title='Lab 1 teaching track · lane 0.36 m, paint 0.012 m')
    ax.grid(alpha=.12); ax.legend(loc='lower left')
    fig.savefig(OUT/'layout.png',dpi=160)
    plt.close(fig)


def score(folder,g):
    report = load(folder/'mapped/report.json')
    command = report['commands']
    indices=[i for i,c in enumerate(command) if abs(c['v'])+abs(c['omega'])>1e-9]
    if not indices:
        result=dict(motion=False, reason=report.get('stop_reason'))
        (folder/'assessment.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        return
    start=command[indices[0]]['wall']
    zero=command[min(indices[-1]+1,len(command)-1)]['wall']
    samples=[json.loads(line) for line in (folder/'truth.jsonl').read_text().splitlines()]
    states=[p for p in samples if p['wall']>=start-.14]
    route=RouteTrial(g['curve_start_x_m'],g['radius_m'],g['lane_width_m'],g['initial_robot'][1],g['control_y_m'])
    errors=[route.target(p['x'],p['y'],p['yaw']) for p in states]
    rect=load(OUT.parent/'autorace_curve_visibility/clearance.json')['rectangles']
    clearance=footprint_clearance(rect,[(p['x']-route.curve_start,p['y'],p['yaw']) for p in states],route.radius,
                                  route.width,g['paint_width_m']/2,0.,.004)['usable_margin_m']
    seen={r['navigation'].get('stamp_ns'):r['navigation'] for r in report['samples'] if r['navigation']['following']}
    supports=Counter(r.get('visual_support') for r in seen.values())
    qualities=[r.get('quality',0.) for r in seen.values()]
    arc_errors=[abs(e[1]) for e in errors if route.curve_start<=e[0]<route.end_arc]
    exit_errors=[abs(e[1]) for e in errors if e[0]>=route.end_arc]
    blocked=sum(r.get('lidar',{}).get('clear') is False for r in seen.values())
    final = states[-1]
    wheel = report.get('travelled_m')
    if wheel is None and report.get('drive_baseline') and report.get('final_encoder'):
        wheel=report['final_encoder']['path_m']-report['drive_baseline']['encoder']['path_m']
    result=dict(motion=True, gazebo_path_m=sum(math.dist((a['x'],a['y']),(b['x'],b['y'])) for a,b in zip(states,states[1:])),
                wheel_path_m=wheel, start=states[0],final=final, yaw_delta_deg=math.degrees(final['yaw']-states[0]['yaw']),
                max_lateral_m=max(abs(x[1]) for x in errors),max_heading_error_deg=max(abs(math.degrees(x[2])) for x in errors),
                max_arc_lateral_m=max(arc_errors,default=None),max_exit_lateral_m=max(exit_errors,default=None),
                max_v_m_s=max(c['v'] for c in command),max_omega_rad_s=max(abs(c['omega']) for c in command),
                body_clearance_model_m=clearance, supports=dict(supports),lidar_blocked_while_following=blocked,
                quality_range=[min(qualities),max(qualities)] if qualities else None,
                stop_reason=report.get('stop_reason'),operator_starts=report['attempted_starts'],
                independent_control_area=g['evaluation_area_y_m'][0]<=final['y']<=g['evaluation_area_y_m'][1]
                    and abs(final['x']-(route.curve_start+route.radius))<=.035
                    and abs(math.degrees(final['yaw'])-90)<=8,
                route_completed=bool(report.get('checks',{}).get('autonomous_control_area')), publisher=report.get('cmd_vel_publishers'))
    (folder/'assessment.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    plan=[route.point(route.limits[0]*i/150) for i in range(151)]
    axes[0].plot(*zip(*plan),label='Route axis')
    axes[0].plot([p['x'] for p in states],[p['y'] for p in states],label='Independent Gazebo')
    axes[0].axhline(g['control_y_m'],linestyle='--',color='gray',label='Checkpoint')
    axes[0].set(xlabel='x, m',ylabel='y, m',aspect='equal')
    c=[s for s in command if s['wall']>=start-.3]
    axes[1].plot([s['wall']-start for s in c],[s['v'] for s in c],label='v, m/s')
    axes[1].plot([s['wall']-start for s in c],[s['omega'] for s in c],label='ω, rad/s')
    axes[1].axvline(zero-start,linestyle='--',color='gray',label='Final zero')
    axes[1].set(xlabel='Wall time, s')
    for ax in axes:
        ax.grid(alpha=.25); ax.legend()
    fig.savefig(folder/'motion.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    geometry=load(OUT/'geometry.json')
    draw_layout(geometry)
    for folder in OUT.glob('drive*'):
        if (folder/'mapped/report.json').is_file() and (folder/'truth.jsonl').is_file():
            score(folder,geometry)
