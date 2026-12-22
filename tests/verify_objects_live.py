"""Actual Qt/ROS integration on the existing stationary main robot.

No image injection for positive results. Negative faults affect only this panel's
subscriptions/config/TF gate. The existing manual publisher is the sole cmd_vel
publisher, configured with zero test speeds throughout.
"""
import copy
import json
import pathlib
import sys
import time
import traceback

import cv2
import rosgraph
import rospy
from cv_bridge import CvBridge
from gazebo_msgs.srv import GetModelState
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication

from robot_panel.control import ControlConfig
from robot_panel.object_detection import ObjectDetector
from robot_panel.window import PanelWindow

ROOT = pathlib.Path(__file__).resolve().parents[1]
from evidence_paths import evidence_dir
from robot_panel.image_rendering import render_image
OUT = evidence_dir(ROOT,'objects')
app = QApplication(sys.argv)
app.setQuitOnLastWindowClosed(False)
window = PanelWindow(control_config=ControlConfig(linear_speed_m_s=0, angular_speed_rad_s=0))
window.resize(1360, 1020)
window.show()
report = dict(checks={}, phases=[], test_speeds=[0, 0], positive_input='real main /camera/image; no image injection', snapshots=[])
started = time.monotonic()
baseline = None
phase_index = -1
phase_started = None
closing = None
commands = []
ticks = []
sub = None
detached = None
normal = window.bridge.camera_pipeline.object_detector
normal_geometry = window.bridge._object_geometry_error
captures = []


def check(name, condition):
    report['checks'][name] = bool(condition)
    if not condition: raise AssertionError(name)


def pose():
    state = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)('autorace', 'world')
    return [state.pose.position.x, state.pose.position.y, state.pose.position.z]


def objects():
    return window.last_snapshot['objects']


def shot(name, image): captures.append((name, image.copy()))


def positive():
    result = objects()
    check('actual_objects_detected', bool(result['objects']))
    check('actual_confirmed_objects', any(o['validity'] != 'ambiguous' for o in result['objects']))
    check('actual_localisation_available', any(o['navigation_usable'] for o in result['objects']))
    check('actual_frame_version_matches', result['source_version'] == window.last_snapshot['images']['front']['source_version'])
    report['main_observation'] = copy.deepcopy(result)
    shot('main_front_annotated.png', window.last_snapshot['images']['front']['image'])
    shot('main_objects_map.png', window.lidar.grab().toImage())
    shot('panel_objects.png', window.grab().toImage())
    shot('panel_full_content.png', window.body.grab().toImage())
    shot('objects_card.png', window.object_card.grab().toImage())
    with window.bridge._lock:
        raw = window.bridge._raw['front'][1]
    shot('main_front_raw.png',render_image(CvBridge().imgmsg_to_cv2(raw, 'rgb8'),(),False))


def detach():
    global detached
    detached = next(s for s in window.bridge._subscribers if s.resolved_name == '/camera/image')
    detached.unregister()


def restore():
    global detached
    if detached is not None:
        window.bridge._subscribers.remove(detached)
        window.bridge._subscribers.append(rospy.Subscriber('/camera/image', Image,
            window.bridge._receive, callback_args='front', queue_size=1, buff_size=2**23))
        detached = None


def corrupt():
    detach()
    with window.bridge._lock: msg = copy.deepcopy(window.bridge._raw['front'][1])
    msg.data = b'broken'
    window.bridge._receive(msg, 'front')


def set_fault(): window.bridge.camera_pipeline.object_detector = ObjectDetector(path='/missing-object-config.json')


def load_check():
    encoder = window.bridge.encoder_snapshot()
    report['encoder_under_load'] = encoder
    check('encoder_active', encoder['state'] == 'active')
    check('encoder_no_errors', encoder['errors'] == 0)
    check('bounded_latest_object_buffer', window.bridge.camera_pipeline.object_cache is not None)
    check('one_debug_window', window.object_dialog.isVisible())
    check('lidar_group10_preserved', window.last_snapshot['lidar']['group_size'] == 10)
    check('both_cameras_live_under_load', all(window.last_snapshot['health'][key]['state'] == 'live' for key in ('front', 'line')))
    check('lane_detector_preserved', window.last_snapshot['lane']['state'] in ('detected', 'partial'))
    names = [node for topic, nodes in rosgraph.Master('/object_live_check').getSystemState()[0] if topic == '/cmd_vel' for node in nodes]
    report['cmd_vel_publishers'] = names
    check('single_manual_cmd_vel_publisher', len(names) == 1 and names[0].startswith('/robot_instrument_panel'))


phases = []
def add(name, enter, verify, seconds=2): phases.append((name, enter, verify, seconds))

add('enable', lambda: window.object_card.enable.setChecked(True), positive, 3)
add('debug', lambda: window.object_card.debug.setChecked(True), lambda: (
    check('debug_has_current_raw_masks', window.last_snapshot['object_debug'] is not None and window.object_dialog.view.image is not None),
    shot('main_debug.png', window.object_dialog.grab().toImage())))
add('text_on_boxes_positions_off', lambda: (window.object_card.boxes.setChecked(False), window.object_card.positions.setChecked(False),
    window.image_controls.show_text.setChecked(True)), lambda: check('text_overlay_independent',
        window.last_snapshot['images']['front']['show_text'] and bool(objects()['objects']) and not window.bridge.image_options().object_boxes))
add('positions_only', lambda: (window.object_card.positions.setChecked(True), window.image_controls.show_text.setChecked(False)),
    lambda: check('positions_only_independent', not window.bridge.image_options().object_boxes and window.bridge.image_options().object_positions))
add('boxes_only', lambda: (window.object_card.boxes.setChecked(True), window.object_card.positions.setChecked(False)),
    lambda: check('boxes_only_independent', window.bridge.image_options().object_boxes and not window.bridge.image_options().object_positions))
add('front_bev', lambda: window.image_controls.perspective_checks['front'].setChecked(True),
    lambda: check('objects_never_analysed_in_bev', objects().get('overlay_suppressed_bev') and bool(objects()['objects']) and window.last_snapshot['images']['front']['perspective']['applied']))
add('lane_parallel', lambda: (window.image_controls.perspective_checks['front'].setChecked(False),
    window.object_card.positions.setChecked(True), window.lane_card.enable.setChecked(True)),
    lambda: check('lane_and_objects_independent', bool(objects()['objects']) and window.last_snapshot['lane']['state'] in ('detected', 'partial')))
for mode in range(5):
    add('mode_'+str(mode), lambda value=mode: [selector.setCurrentIndex(value) for selector in window.image_controls.camera_modes.values()],
        lambda value=mode: check('opencv_mode_'+str(value), all(data['mode'] == value for data in window.last_snapshot['images'].values()) and bool(objects()['objects'])), 1.5)
add('camera_lost', detach, lambda: (
    check('lost_camera_clears_objects', objects()['state'] == 'stale' and not objects()['objects']),
    check('lost_camera_clears_debug', window.object_dialog.view.image is None),
    check('other_camera_survives', window.last_snapshot['health']['line']['state'] == 'live'),
    check('lost_camera_clears_markers', window.lidar.object_marker_count == 0)), 3)
add('camera_returned', restore, lambda: check('camera_recovery', bool(objects()['objects'])), 3)
add('corrupt_image', corrupt, lambda: check('camera_error_distinct', objects()['state'] == 'camera_error' and not objects()['objects']), .5)
add('corrupt_recovery', restore, lambda: check('bad_image_recovery', bool(objects()['objects'])), 3)
add('bad_config', set_fault, lambda: check('bad_config_nonfatal', objects()['state'] == 'error' and bool(window.last_snapshot['images'])), 1)
add('config_recovered', lambda: setattr(window.bridge.camera_pipeline, 'object_detector', normal),
    lambda: check('config_recovery', bool(objects()['objects'])), 3)
add('tf_missing', lambda: setattr(window.bridge, '_object_geometry_error', lambda info: 'No TF (local test gate)'),
    lambda: check('tf_loss_keeps_class_clears_geometry', bool(objects()['objects']) and all(o['bearing_deg'] is None and not o['navigation_usable'] for o in objects()['objects'])))
add('tf_recovered', lambda: setattr(window.bridge, '_object_geometry_error', normal_geometry),
    lambda: check('tf_recovery', any(o['navigation_usable'] for o in objects()['objects'])), 3)
add('load', lambda: (window.lidar_group_selector.setCurrentIndex(2), window.image_controls.show_text.setChecked(True)), load_check, 10)
add('emergency_stop', lambda: window.estop_button.click(), lambda: check('emergency_stop_retained', window.bridge.control.snapshot()['estop']), 1)
add('disabled', lambda: window.object_card.enable.setChecked(False),
    lambda: check('disabled_clears_objects_cache_debug', objects()['state'] == 'off' and window.bridge.camera_pipeline.object_cache is None
        and window.bridge.camera_pipeline.object_debug is None and not window.object_dialog.isVisible()))


def stop(error=None):
    global closing
    if closing is not None: return
    if error: report['error'] = error
    restore()
    window.bridge._object_geometry_error = normal_geometry
    window.bridge.camera_pipeline.object_detector = normal
    window.bridge.emergency_stop()
    report['final_pose'] = pose() if baseline else None
    report['final_encoder'] = window.bridge.encoder_snapshot()
    report['timings_ms'] = {k: list(v) for k, v in window.bridge.camera_pipeline.timings.items()}
    closing = time.monotonic()
    window.close()


def tick():
    global baseline, sub, phase_index, phase_started
    now = time.monotonic(); ticks.append(now)
    try:
        if closing is not None:
            if not window.bridge.isRunning(): timer.stop(); app.quit()
            return
        if now-started > 140: raise TimeoutError('Objects live check timeout')
        snapshot = window.last_snapshot
        if baseline is None:
            if not snapshot or not all(h['state'] == 'live' and h['count'] >= 4 for h in snapshot['health'].values()): return
            if window.bridge.encoder_snapshot()['state'] != 'active': return
            baseline = dict(pose=pose(), counts={k: h['count'] for k,h in snapshot['health'].items()})
            report['baseline'] = baseline
            sub = rospy.Subscriber('/cmd_vel', Twist, lambda msg: commands.append([msg.linear.x, msg.angular.z]), queue_size=100)
            phase_index, phase_started = 0, now
            phases[0][1]()
            return
        name, enter, verify, duration = phases[phase_index]
        if now-phase_started < duration: return
        # Await a fresh rendered frame under llvmpipe; never relax production TTL.
        if name not in ('camera_lost', 'corrupt_image', 'disabled') and (objects().get('arrived') is None or now-objects()['arrived'] > 1):
            if now-phase_started < duration+6: return
        verify()
        report['phases'].append(dict(name=name, duration_s=now-phase_started, objects=copy.deepcopy(objects())))
        phase_index += 1
        if phase_index == len(phases): stop(); return
        phase_started = now; phases[phase_index][1]()
    except Exception:
        stop(traceback.format_exc())


timer = QTimer(); timer.timeout.connect(tick); timer.start(100)
app.exec_()
if sub is not None: sub.unregister()
report['commands_count'] = len(commands)
report['all_commands_zero'] = bool(commands) and all(v == [0., 0.] for v in commands)
report['gui_max_gap_s'] = max((b-a for a,b in zip(ticks, ticks[1:])), default=0)
if baseline and report.get('final_pose'):
    report['robot_displacement_m'] = sum((a-b)**2 for a,b in zip(baseline['pose'], report['final_pose']))**.5
for name, image in captures: image.save(str(OUT/name))
report['success'] = not report.get('error') and all(report['checks'].values()) and report['all_commands_zero']
(OUT/'live.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps({k: report[k] for k in ('success', 'checks', 'gui_max_gap_s')}, indent=2))
if report.get('error'): print(report['error'])
sys.exit(0 if report['success'] else 1)
