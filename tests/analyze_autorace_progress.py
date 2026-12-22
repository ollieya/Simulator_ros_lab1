"""Score the stock-world transition and replay the relevant safety evidence."""
from collections import Counter
import math

import numpy as np

from analyze_original_drive import ROOT, assess, load, save
from robot_panel.curve_safety import swept_sector
from robot_panel.front_lane_detection import rotation_matrix
from robot_panel.lidar_processing import RigidTransform
from robot_panel.original_route import OriginalRoute


OUT = ROOT/'evidence/autorace_continuous_progress'
VISIBILITY = ROOT/'evidence/autorace_curve_visibility'


def front_ground_coverage():
    camera = load(VISIBILITY/'front_ground_candidate.json')
    optics = camera['tf_base_footprint_from_optical']
    rotation = rotation_matrix(optics['quaternion'])
    origin = optics['translation']
    stop_travel = .010*.35+.010**2/(2*.03)
    result = []
    for x in (.04, .06, .09, .10, .12, .15, .20, .25):
        row = {}
        for y in (-.089, 0., .089):
            ray = (np.array([x,y,0.])-origin) @ rotation
            radial = math.hypot(*ray[:2])
            angle = math.atan2(radial,ray[2])
            uv = np.array(camera['centre_px']) + ray[:2]*(camera['f_px']*math.tan(angle/camera['c2'])/max(radial,1e-9))
            w,h = camera['source_size']
            row[str(y)] = dict(pixel=uv.tolist(), inside=bool(ray[2]>0 and 1<=uv[0]<w-2 and 1<=uv[1]<h-2))
        result.append(dict(x=x, lateral_samples=row))
    return dict(ground_samples=result, stop_travel_m=stop_travel,
                floor_observation_only=True, low_obstacle_free_space_certified=False)


def archived_scans(rectangles):
    groups = [(VISIBILITY,('00_before_20cm','01_before_6cm')),
              (ROOT/'evidence/autorace_curve_calibration/lidar_fixture',
               ('clear','in_corridor','outside_corridor','near_clip','low'))]
    result = {}
    for root,cases in groups:
        for case in cases:
            source = root/case
            record = load(source/'stationary.json')['scan_tf']
            tf = RigidTransform(tuple(record['translation']),tuple(record['quaternion']))
            scans = load(source/'scans.json')
            result[case] = {}
            for curvature in (-.25,0.,.25):
                result[case][str(curvature)] = dict(Counter(swept_sector(
                    scan,tf,.01,curvature,now=scan['arrived'],clock_ns=scan['clock_ns'],
                    rectangles=rectangles,gazebo_no_return=True,pose_allowance=.006)['reason'] for scan in scans))
    return result


def main():
    footprint = load(VISIBILITY/'clearance.json')
    rectangles = footprint['rectangles']
    save(OUT/'protection.json',dict(replay=archived_scans(rectangles), front_camera=front_ground_coverage(),
                                  position_margin_m=.006, lidar_noise_margin_m=.030))
    for trial in OUT.glob('live-transition*'):
        report_path = trial/'approach/report.json'
        if not report_path.is_file() or not (trial/'truth.jsonl').is_file():
            continue
        report = load(report_path)
        assess(trial,OriginalRoute.load('continuous'),rectangles,footprint['paint_half_allowance_m'])
        moving = [r for r in report['samples'] if r['navigation']['following']]
        commands = report['commands']
        nonzero = [i for i,r in enumerate(commands) if abs(r['v'])+abs(r['omega'])>1e-9]
        crossed = [r['navigation'] for r in moving if r['navigation'].get('route_progress_m',0.)>.241]
        timed = next((r for r in report['navigation_timing'] if 'Препятствие' in r.get('reason','')), None)
        replay = None
        if timed is not None:
            observed = min(report['raw_scans'],key=lambda r: abs(r['wall']-timed['scan_arrived']))
            scan = dict(observed, frame='base_scan', arrived=timed['scan_arrived'],
                        angle_max=observed['angle_min']+(len(observed['ranges'])-1)*observed['angle_increment'])
            tf = RigidTransform((-.032,0.,.172))
            point = next(r['navigation']['lidar']['blocked_points'][0] for r in report['samples']
                         if r['navigation'].get('lidar',{}).get('blocked_points'))
            def projection(i):
                angle = scan['angle_min']+i*scan['angle_increment']
                distance = float(scan['ranges'][i])
                return tf.xy(distance*math.cos(angle),distance*math.sin(angle))

            index = min((i for i,r in enumerate(scan['ranges']) if math.isfinite(float(r))),
                        key=lambda i: math.dist(point,projection(i)))
            replay = dict(ray_index=index, guard_point=point, projection=projection(index),
                          residual_m=math.dist(point,projection(index)),
                          range_m=observed['ranges'][index], stamp_ns=scan['stamp_ns'],
                          sweep=[swept_sector(scan,tf,.01,k,now=timed['decision'],clock_ns=scan['stamp_ns'],
                                  rectangles=rectangles,gazebo_no_return=True,pose_allowance=.006)
                                 for k in (-.25,0.,.25)])
            assessment = load(trial/'assessment.json')
            assessment['displayed_stop_reason'] = assessment['reason']
            assessment['reason'] = timed['reason']
            save(trial/'assessment.json', assessment)
        save(trial/'transition.json',dict(result=report['checks'], crossing_samples=crossed,
            first_lidar_stop=timed, stop_replay=replay,
            intermediate_zero_commands=(nonzero[-1]-nonzero[0]+1-len(nonzero)) if nonzero else None))


if __name__=='__main__':
    main()
