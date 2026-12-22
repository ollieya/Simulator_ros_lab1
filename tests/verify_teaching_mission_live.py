"""Run the full teaching mission through the operator's PyQt controls."""
import argparse
import json
import math
import os
from pathlib import Path
import threading
import time

import rospy
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import GetModelState, GetWorldProperties, SetModelState
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication

from robot_panel.window import PanelWindow

MAZE_ENTRY = (-1.75, .10, -math.pi/2)
MAZE_CYLINDERS = ((-.61823,-1.33874),(-1.36518,-1.41427),(-1.14094,-.627116))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--occupied', type=int, choices=(1, 2), default=1)
    parser.add_argument('--keep-open', action='store_true', help='Leave the panel open for viewing after completion')
    parser.add_argument('--stock', action='store_true', help='Exercise the original AutoRace 2020 route')
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument('--resume-stock-route', type=Path, help='Retry a supported stage at the recorded stop')
    checkpoint.add_argument('--stock-maze', action='store_true', help='Place the robot at the maze entrance and verify this leg only')
    parser.add_argument('--max-wall', type=float, default=1000.)
    parser.add_argument('--stall-wall', type=float, default=0., help='Stop after this many wall seconds without progress')
    args = parser.parse_args()
    port = 11772 if args.stock else 11762
    scene = '/autorace_full_route_trial' if args.stock else '/lab1_teaching_track'
    if os.environ.get('ROS_MASTER_URI') != f'http://127.0.0.1:{port}' or not rospy.get_param(scene, False):
        parser.error(f'The isolated mission world on ROS master {port} is required')
    if args.stock_maze:
        if not args.stock:
            parser.error('--stock-maze requires --stock')
        state = ModelState(model_name='autorace', reference_frame='world')
        state.pose.position.x, state.pose.position.y, yaw = MAZE_ENTRY
        state.pose.orientation.z, state.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
        rospy.wait_for_service('/gazebo/set_model_state', timeout=15)
        placed = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)(state)
        if not placed.success:
            parser.error(placed.status_message)
    resume = None
    if args.resume_stock_route:
        previous = json.loads(args.resume_stock_route.read_text())
        resume = previous['mission']['result']
        if not (args.stock and resume['stage'] in ('construction','search','stop','gate','finish') and
                previous['checks']['stopped']):
            parser.error('Retry requires a supported stage and a stationary robot in the same stock world')
        resume_truth = previous['truth'][-1][1:3]
    args.output.mkdir(exist_ok=False, parents=True)
    app = QApplication([])
    window = PanelWindow()
    window.show()
    stamps = []
    open_gate_positions = []
    stop_truth = threading.Event()

    def observe():
        state = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)
        world = rospy.ServiceProxy('/gazebo/get_world_properties', GetWorldProperties)
        while not stop_truth.wait(.25):
            if not rospy.rostime.is_rostime_initialized():
                continue
            try:
                robot = state('autorace', 'world')
                if robot.success:
                    p, t = robot.pose.position, robot.twist
                    stamps.append((rospy.Time.now().to_sec(), p.x, p.y, math.hypot(t.linear.x, t.linear.y), abs(t.angular.z)))
                    if args.stock and -.1 < p.y-1.25 < .1 and -1.14 <= p.x <= -.86:
                        names = world().model_names
                        if 'down_bar' in names and 'up_bar' not in names:
                            open_gate_positions.append(p.x)
            except rospy.ServiceException:
                continue

    observer = threading.Thread(target=observe, daemon=True)
    observer.start()
    start = time.monotonic()
    last_update = start
    last_stage = None
    starts = 0
    prepared = False
    completed_at = None
    last_progress, previous_pose = start, None
    report = {'starts': 0, 'resume_from': str(args.resume_stock_route) if resume else None,
              'maze_only': args.stock_maze}

    def dwell_in_box(x, y, dx, dy):
        longest, first = 0., None
        for stamp, px, py, speed, yaw_rate in stamps:
            if abs(x-px) <= dx and abs(y-py) <= dy and speed < .003 and yaw_rate < .012:
                first = stamp if first is None else first
                longest = max(longest, stamp-first)
            else:
                first = None
        return longest

    def finish(reason, result):
        timer.stop()
        snapshot = window.bridge.mission_snapshot(True)
        report.update(reason=reason, starts=starts, mission=snapshot)
        stop_truth.set()
        occupied = args.occupied
        if args.stock:
            model_state = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)
            parked = model_state('praking_turtlebot3', 'world')
            occupied = (1 if parked.pose.position.x < .5 else 2) if parked.success else 0
            park_x, parking_y = (.74 if occupied == 1 else .24), .80
            stop_anchor, finish_anchor = (-1.49,1.25), (.8,-1.747)
            names = rospy.ServiceProxy('/gazebo/get_world_properties', GetWorldProperties)().model_names
            directions = [side for side in ('LEFT','RIGHT') if f'traffic_{side.lower()}' in names]
        else:
            park_x, parking_y = 1.30, 2.54 if occupied == 1 else 1.78
            stop_anchor, finish_anchor = (-1.29,4.2), (0,-.02)
        park_s = dwell_in_box(park_x, parking_y, .10, .14)
        stop_s = dwell_in_box(*stop_anchor, .11, .11)
        final = stamps[-1] if stamps else (0, math.inf, math.inf, math.inf, math.inf)
        checks = dict(one_start=starts==1, all_stages=result['state']=='COMPLETE',
                      free_bay=occupied in (1,2) and result.get('selected_bay') == 3-occupied,
                      parking_dwell=park_s >= (3.0 if args.stock else 2.80),
                      stop_dwell=stop_s >= (1.0 if args.stock else .80),
                      finish_area=math.dist(final[1:3],finish_anchor) <= .10,
                      stopped=final[3] < .003 and final[4] < .012)
        if args.stock:
            direction = result.get('intersection_sign')
            branch_y = -1.24 if direction == 'LEFT' else -.25
            checks['signed_branch'] = (directions == [direction] and
                any(abs(x-1.0) < .13 and abs(y-branch_y) < .135 for _, x, y, _, _ in stamps))
            checks['open_gate_crossed'] = (any(-1.07 <= x <= -.93 for x in open_gate_positions) and
                                           any(x >= -.89 for x in open_gate_positions))
            checks['uninterrupted_from_start'] = resume is None
            maze_trace = previous['truth']+stamps if resume and resume['stage'] == 'finish' else stamps
            entry = next((i for i, (_, x, y, _, _) in enumerate(maze_trace)
                          if abs(x+1.75) < .12 and abs(y+.20) < .10), len(maze_trace))
            checks['maze_traversed'] = any(abs(x) < .09 and abs(y+1.747) < .11
                                            for _, x, y, _, _ in maze_trace[entry:])
            visited = [(x,y) for _,x,y,_,_ in maze_trace[entry:]]
            passage = next((i for i,(x,y) in enumerate(visited)
                            if abs(x+1.03) < .14 and abs(y+1.01) < .14), len(visited))
            checks['between_cylinders'] = any(abs(x+.57) < .14 and abs(y+1.02) < .14
                                               for x,y in visited[passage:])
            clearance = min((math.dist(point, cylinder)-.10 for point in visited
                             for cylinder in MAZE_CYLINDERS), default=None)
            checks['cylinder_clearance'] = clearance is not None and clearance >= .16
            report.update(actual_direction=directions, occupied_bay=occupied,
                          open_gate_positions=open_gate_positions, cylinder_clearance_m=clearance)
            if args.stock_maze:
                checks = {key: checks[key] for key in ('one_start','finish_area','stopped',
                          'maze_traversed','between_cylinders','cylinder_clearance')}
                checks['maze_completed'] = result['state'] == 'COMPLETE'
        report.update(checks=checks, truth=stamps, parking_stationary_s=park_s, stop_stationary_s=stop_s,
                      passed=all(checks.values()))
        (args.output/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
        window.mission_card.grab().save(str(args.output/'mission.png'))
        window.mission_dialog.show()
        window.mission_dialog.refresh()
        window.mission_dialog.grab().save(str(args.output/'map.png'))
        print(json.dumps(checks), flush=True)
        if args.keep_open and report['passed']:
            return
        window.bridge.request_stop()
        window.bridge.wait(10000)
        window.close()
        app.exit(0 if report['passed'] else 1)

    def tick():
        nonlocal prepared, starts, last_update, last_stage, completed_at, last_progress, previous_pose
        now = time.monotonic()
        mission = window.bridge.course_mission
        if not prepared and mission and window.mission_card.prepare.isEnabled():
            if (resume or args.stock_maze) and stamps:
                initial = MAZE_ENTRY[:2] if args.stock_maze else resume_truth
                if math.dist(stamps[-1][1:3], initial) > .035:
                    finish('Робот больше не находится в записанной точке остановки', window.bridge.mission_snapshot())
                    return
                gate_open = False
                stage = 'finish' if args.stock_maze else resume['stage']
                if stage == 'gate' and previous.get('open_gate_positions'):
                    names = rospy.ServiceProxy('/gazebo/get_world_properties', GetWorldProperties)().model_names
                    gate_open = 'down_bar' in names and 'up_bar' not in names
                with window.bridge.control.lock:
                    mission.reset(MAZE_ENTRY if args.stock_maze else resume['pose'])
                    if resume:
                        mission.direction = resume['intersection_sign']
                        mission.selected_bay = resume['selected_bay']
                    mission.build_route(mission.selected_bay or 1)
                    mission.index = next(i for i, row in enumerate(mission.stages) if row[0] == stage)
                    lo, hi = (mission.stops[mission.stages[i][0]] for i in (mission.index-1,mission.index))
                    mission.cursor = min(range(lo, hi+1), key=lambda i: math.dist(mission.path[i,:2], mission.pose[:2]))
                    mission.gate_line_reached = stage == 'gate' and mission.cursor >= mission.gate_wait_cursor
                    if mission.gate_line_reached and gate_open:
                        mission.crossing = True
                        mission.barrier_state = 'open'
                    window.bridge.control.set_mode('autonomous')
                window.bridge.set_lane_options(True, 'line', 'bev', True)
                window.bridge.set_perspective_options(line=True)
                window.bridge.set_object_options(True)
                prepared = True
            elif not (resume or args.stock_maze):
                window.mission_card.prepare.click()
                prepared = mission.enabled
        if prepared and not starts and window.mission_card.start.isEnabled():
            window.mission_card.start.click()
            starts = int(window.bridge.course_mission.running)
        if window.bridge.course_mission is None:
            if now-start > 60:
                window.bridge.request_stop()
                window.bridge.wait(10000)
                app.exit(1)
            return
        result = window.bridge.mission_snapshot(True)['result']
        phase = result['stage'], result['state']
        truth = stamps[-1][1:3] if stamps else None
        if truth and (previous_pose is None or math.dist(truth, previous_pose) >= .035):
            previous_pose, last_progress = truth, now
        if phase != last_stage or now-last_update >= 30:
            lane = window.bridge._mission_lane
            print(f'{now-start:6.1f} s {phase} estimate={result["pose"]} truth={truth} '
                  f'lane={lane.get("state")}/{lane.get("quality")} {result["reason"]}', flush=True)
            last_update, last_stage = now, phase
        if result['state'] == 'COMPLETE':
            if completed_at is None:
                completed_at = now
            if (now-completed_at >= 1. and stamps and stamps[-1][3] < .003 and stamps[-1][4] < .012) or now-completed_at > 8:
                finish(result['reason'], result)
        elif result['state'] in ('FAULT', 'EMERGENCY_STOP') or (not starts and now-start > 65):
            finish(result['reason'], result)
        elif now-start > args.max_wall:
            finish(f'Истекло время проверки. {result["reason"]}', result)
        elif starts and args.stall_wall and now-last_progress > args.stall_wall:
            finish(f'Робот перестал продвигаться. {result["reason"]}', result)

    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(200)
    return app.exec_()


if __name__ == '__main__':
    raise SystemExit(main())
