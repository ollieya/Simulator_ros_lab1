"""Replay saved REAL camera pixels through current detector and coordinator.

Replay clock/readiness/lane/pose inputs are controlled test inputs. This is
offline decision testing, never evidence of physical route traversal.
"""
import json,pathlib,cv2
from robot_panel.object_detection import ObjectDetector
from robot_panel.autorace_mission import MissionController
ROOT=pathlib.Path(__file__).resolve().parents[1];OUT=ROOT/'evidence/autorace_mission'
report=dict(source='Unmodified saved real Gazebo camera pixels; no generated positives',physical_route_proof=False,cases=[],checks={})
groups=[]
for label in ('red','yellow','green'):
    groups.append(('fixture_'+label,sorted((ROOT/'evidence/objects').glob('traffic_light_'+label+'_00_[0-2].png')),label))
groups.append(('main_red_distinct_versions',sorted((OUT/'B_preview_ready').glob('front_sequence_*.png')),'red'))
groups.append(('main_green_short_sequence',sorted((OUT/'B_delayed_camera_ready').glob('front_sequence_*.png')),'green'))
groups.append(('main_green_distinct_versions',sorted((OUT/'C_prefix_03').glob('front_sequence_*.png')),'green'))
# A longer real development-fixture sequence across nearby camera placements.
# Pixel provenance is real; this concatenation is not a real continuous video.
groups.append(('fixture_green_concatenated',sorted((ROOT/'evidence/objects').glob('traffic_light_green_0[0-3]_[0-2].png')),'green'))
for name,files,color in groups:
    detector=ObjectDetector();c=MissionController();c.prepare();c.start();rows=[]
    for i,file in enumerate(files):
        now=10+i*.2;stamp=round(now*1e9)
        rgb=cv2.cvtColor(cv2.imread(str(file)),cv2.COLOR_BGR2RGB)
        objects=detector.detect(rgb,stamp,now,i).result
        following=c.state=='FOLLOW_LANE'
        nav=dict(state='FOLLOWING' if following else 'READY',following=following,can_start=not following,quality=.9,valid_until=now+.35,region={'type':'STRAIGHT'},lidar={'clear':True})
        enc=dict(state='active',age_s=0,revision=0,path_m=0,x=0,y=0,heading_deg=0,stationary=True,stamp_ns=stamp)
        loc=dict(state='WAITING_FOR_LANDMARK',corrected_pose=[.8,-1.747,0],position_sigma_m=.15,heading_sigma_deg=6,zone='main_start_light')
        decision=c.update(nav,enc,objects,loc,now,stamp,True)
        rows.append(dict(file=str(file.relative_to(ROOT)),objects=objects,decision=decision))
    intents=[r['decision']['intent'] for r in rows]
    if color!='green':ok='lane' not in intents
    elif name.startswith('fixture_green') or len(files)<4:ok='lane' not in intents # only 3 per housing/placement; track changes reset confirmation
    else:ok='lane' in intents and len(files)>=4
    report['checks'][name]=ok
    report['cases'].append(dict(name=name,expected_color=color,frames=len(files),passed=ok,rows=rows))
# Negative actual images do not become a light or mission maneuver.
for pattern in ('empty_fixture.png','traffic_left_00_[0-2].png','traffic_construction_00_[0-2].png','traffic_noentry_00_[0-2].png'):
    detector=ObjectDetector();found=[]
    for i,file in enumerate(sorted((ROOT/'evidence/objects').glob(pattern))):
        found.extend(detector.detect(cv2.cvtColor(cv2.imread(str(file)),cv2.COLOR_BGR2RGB),round((20+i*.2)*1e9),20+i*.2,i).result['objects'])
    report['checks']['negative_'+pattern]=not any(o['type']=='TRAFFIC_LIGHT' and o['validity']=='detected' for o in found)
report['success']=all(report['checks'].values());(OUT/'B_offline_replay.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(success=report['success'],checks=report['checks']),indent=2));raise SystemExit(0 if report['success'] else 1)
