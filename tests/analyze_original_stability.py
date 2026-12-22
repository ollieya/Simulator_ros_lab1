"""Offline timing and wheel/Gazebo comparison for the stock-route trials."""
import json
import math

import matplotlib.pyplot as plt
import numpy as np

from analyze_original_drive import ROOT, assess, load, save
from robot_panel.curve_safety import swept_sector
from robot_panel.lidar_processing import RigidTransform
from robot_panel.original_route import OriginalRoute


OUT = ROOT/'evidence/autorace_original_drive_stability'


def stats(values):
    values = list(values)
    if not values:
        return None
    return dict(n=len(values), median=float(np.median(values)), p95=float(np.percentile(values,95)), max=max(values))


def differences(records, start, end, factor=1000.):
    return stats((r[end]-r[start])*factor for r in records if r.get(start) is not None and r.get(end) is not None)


def summarize(folder):
    report = load(folder/'approach/report.json')
    drive = [r for r in report['samples'] if r['navigation']['following']]
    values = dict(commands=len(report['commands']), gui_max_gap_s=report['gui_max_gap_s'],
                  lane_age_ms=stats((r['wall']-r['navigation']['arrived'])*1000 for r in drive),
                  front_age_ms=stats((r['wall']-r['front_signal']['arrived'])*1000 for r in drive
                                    if r.get('front_signal',{}).get('arrived') is not None))
    timed = report.get('navigation_timing',[])
    decisions = [r for r in timed if 'decision' in r and r['state']=='FOLLOWING']
    values['decision_lane_age_ms'] = differences(decisions,'lane_arrived','decision')
    values['decision_wait_ms'] = differences(decisions,'started','evaluated')
    values['controller_ms'] = differences(decisions,'evaluated','decision')
    values['lease_expirations'] = [r for r in timed if 'expired' in r]
    for key in ('line','front'):
        measured = [r for r in timed if r.get('camera')==key]
        received = [r for r in report.get('camera_received',[]) if r['camera']==key]
        values[key] = dict(received=len(received), measured=len(measured),
            ros_publish_period_ms=stats((b['stamp_ns']-a['stamp_ns'])*1e-6 for a,b in zip(received,received[1:])),
            callback_period_ms=stats((b['arrived']-a['arrived'])*1000 for a,b in zip(received,received[1:])),
            pending_ms=differences(measured,'arrived','started'),
            rgb_ms=differences(measured,'started','decoded'),
            bev_or_objects_ms=differences(measured,'decoded','projected'),
            hsv_ms=differences(measured,'mask_started','masked'),
            boundary_ms=differences(measured,'masked','bounded'),
            fit_ms=stats(r['fit_s']*1000 for r in measured if 'fit_s' in r),
            geometry_ms=differences(measured,'bounded','measured'),
            full_ms=differences(measured,'started','measured'))
    return values


def wheel_comparison(folder, report, route, figure=False):
    truth = [json.loads(line) for line in (folder/'truth.jsonl').read_text().splitlines()]
    if not report.get('drive_baseline') or not truth:
        return None
    measured = [r['encoder'] for r in report['samples'] if r['navigation']['following']]
    if not measured:
        return None
    stamps = np.array([r['clock_ns'] for r in truth])
    stamp = np.array([r['stamp_ns'] for r in measured])
    x,y,h = (np.interp(stamp,stamps,[r[k] for r in truth]) for k in ('x','y','yaw'))
    dx = np.array([r['x'] for r in measured])-(x-truth[0]['x'])
    dy = np.array([r['y'] for r in measured])-(y-truth[0]['y'])
    dh = np.array([r['heading_deg'] for r in measured])-np.degrees(h-truth[0]['yaw'])
    lat,heading = [], []
    for px,py,yaw in zip(x,y,h):
        _,d,err,_,_ = route.target(px-.8,py+1.749997780523194,yaw)
        lat.append(d*1000)
        heading.append(math.degrees(err))
    fig,axs = plt.subplots(2,1,figsize=(8.2,5.4),sharex=True,constrained_layout=True)
    times = (stamp-stamp[0])*1e-9
    axs[0].plot(times,lat,label='Gazebo lateral error')
    axs[0].plot(times,dx*1000,label='Wheel minus Gazebo X')
    axs[0].plot(times,dy*1000,label='Wheel minus Gazebo Y')
    axs[0].set(ylabel='mm')
    axs[1].plot(times,heading,label='Gazebo heading error')
    axs[1].plot(times,dh,label='Wheel minus Gazebo heading')
    axs[1].set(ylabel='deg',xlabel='Simulation time from first paired sample, s')
    for ax in axs:
        ax.legend()
        ax.grid(alpha=.22)
    if figure:
        fig.savefig(folder/'errors.png',dpi=145)
    plt.close(fig)
    return dict(paired_samples=len(stamp), truth_period_ms=stats(np.diff(stamps)*1e-6),
                terminal_x_error_m=float(dx[-1]), terminal_y_error_m=float(dy[-1]),
                terminal_heading_error_deg=float(dh[-1]), max_abs_x_error_m=float(max(abs(dx))),
                max_sync_wait_s=max(r['sync']['max_wait_s'] for r in measured),
                max_sync_dropped=max(r['sync']['dropped'] for r in measured),
                max_encoder_errors=max(r['errors'] for r in measured))


def lidar_attribution(rectangles):
    geometry=load(ROOT/'evidence/autorace_curve_optimization/approach.json')
    lx,ly,_,_,_,heading=geometry['light_collision_pose']
    hx,hy=(s/2 for s in geometry['light_collision_size_m'][:2])
    records=[]
    for station in ('00_before_20cm','01_before_6cm','02_entry','03_arc_15'):
        folder=ROOT/'evidence/autorace_curve_visibility'/station
        data=load(folder/'stationary.json')
        tf=data['scan_tf']
        rigid=RigidTransform(tuple(tf['translation']),tuple(tf['quaternion']))
        pose=data['evaluator_pose']
        yaw=2*math.atan2(pose['qz'],pose['qw'])
        for scan in load(folder/'scans.json'):
            inputs=dict(now=scan['arrived'],clock_ns=scan['clock_ns'],gazebo_no_return=True)
            old=swept_sector(scan,rigid,.01,0.,**inputs)
            exact=swept_sector(scan,rigid,.01,0.,rectangles=rectangles,**inputs)
            hits=[]
            for index in sorted(set(old.get('blocked_indices',[]))|set(exact.get('blocked_indices',[]))):
                distance=float(scan['ranges'][index])
                item=dict(index=index, old=index in old.get('blocked_indices',[]),
                          footprint=index in exact.get('blocked_indices',[]))
                if math.isfinite(distance):
                    angle=scan['angle_min']+index*scan['angle_increment']
                    x,y=rigid.xy(distance*math.cos(angle),distance*math.sin(angle))
                    dx=pose['x']+x*math.cos(yaw)-y*math.sin(yaw)-lx
                    dy=pose['y']+x*math.sin(yaw)+y*math.cos(yaw)-ly
                    bx=dx*math.cos(heading)+dy*math.sin(heading)
                    by=-dx*math.sin(heading)+dy*math.cos(heading)
                    item.update(range_m=distance, distance_to_light_box_m=math.hypot(max(0.,abs(bx)-hx),max(0.,abs(by)-hy)))
                else:
                    item['range_class']=str(distance)
                hits.append(item)
            records.append(dict(station=station, stamp_ns=scan['stamp_ns'], old=old['reason'],
                                footprint=exact['reason'], echoes=hits))
    return dict(straight_brake_m=.012**2/(2*.03), reaction_m=.012*.35,
                static_gap_m=geometry['nominal_straight']['nominal_conservative_xy_gap_m'],
                runtime_admitted=False, scans=records)


def main():
    footprint=load(ROOT/'evidence/autorace_curve_visibility/clearance.json')
    profiles={}
    for name in ('C05','C06'):
        folder=ROOT/'evidence/autorace_original_drive'/('trial-'+name[1:])
        profiles[name]=summarize(folder)
        profiles[name]['wheel_comparison']=wheel_comparison(folder,load(folder/'approach/report.json'),OriginalRoute.load())
    for folder in sorted(OUT.glob('trial-*')):
        if not (folder/'approach/report.json').is_file():
            continue
        report=load(folder/'approach/report.json')
        route=OriginalRoute.load(report['stock_stage'])
        profiles[folder.name]=summarize(folder)
        if (folder/'truth.jsonl').is_file():
            assess(folder,route,footprint['rectangles'],footprint['paint_half_allowance_m'])
            profiles[folder.name]['wheel_comparison']=wheel_comparison(folder,report,route,figure=True)
    save(OUT/'performance.json',profiles)
    save(OUT/'lidar-replay.json',lidar_attribution(footprint['rectangles']))


if __name__=='__main__':
    main()
