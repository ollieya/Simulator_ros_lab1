"""Stationary camera/encoder acceptance check on the isolated teaching scene."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import rosgraph
import rospy
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import GetModelState, SetModelState
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
from tf.transformations import euler_from_quaternion

from robot_panel.landmark_localization import angle
from robot_panel.window import PanelWindow


CASES = {
    'solid': ((.86, .82, math.pi/2), (.04, -.045, .07), ['X', 'θ']),
    'parking_1': ((.86, 1.47, math.pi/2), (.04, -.045, .07), ['X', 'Y', 'θ']),
    'parking_2': ((.86, 2.24, math.pi/2), (.04, -.045, .07), ['X', 'Y', 'θ']),
    'stop': ((-.71, 4.2, math.pi), (.04, -.035, 0.), ['X', 'Y']),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=CASES)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if os.environ.get('ROS_MASTER_URI') != 'http://127.0.0.1:11732':
        parser.error('An isolated teaching master at port 11732 is required')
    if rospy.get_param('/lab1_teaching_track', False) is not True:
        parser.error('The teaching scene must be running')
    publishers = dict(rosgraph.Master('/teaching_localization_fixture').getSystemState()[0])
    if publishers.get('/cmd_vel'):
        parser.error('Stationary placement requires no /cmd_vel publishers')

    pose, bias, axes = CASES[args.case]
    state = ModelState(model_name='autorace', reference_frame='world')
    state.pose.position.x, state.pose.position.y = pose[:2]
    state.pose.orientation.z = math.sin(pose[2]/2)
    state.pose.orientation.w = math.cos(pose[2]/2)
    placed = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)(state)
    assert placed.success, placed.status_message
    time.sleep(.8)

    app = QApplication([])
    window = PanelWindow()
    window.show()
    seed = [a+b for a,b in zip(pose,bias)]
    started = time.monotonic()
    enabled = False
    report = {'case': args.case, 'seed': seed, 'expected_axes': axes}

    def finish(outcome):
        timer.stop()
        args.output.mkdir(exist_ok=True, parents=True)
        report['passed'] = outcome
        report['transitions'] = list(window.bridge.localization.transitions)
        report['encoder'] = window.bridge.encoder_snapshot()
        (args.output/f'{args.case}.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
        window.localization_card.grab().save(str(args.output/f'{args.case}.png'))
        window.bridge.request_stop()
        if not window.bridge.wait(15000):
            raise RuntimeError('ROS worker did not stop')
        window.close()
        app.exit(0 if outcome else 1)

    def update():
        nonlocal enabled
        result = window.bridge.localization_snapshot()
        report['result'] = result
        if not enabled and window.last_snapshot and window.last_snapshot['initialized']:
            if window.bridge.encoder_snapshot()['state'] == 'active':
                for field, value in zip(window.localization_card.initial, (*seed[:2], math.degrees(seed[2]))):
                    field.setValue(value)
                window.localization_card.enable.setChecked(True)
                enabled = True
        if result.get('success_count', 0) >= 3:
            truth = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)('autorace', 'world')
            point, q = truth.pose.position, truth.pose.orientation
            measured = [point.x,point.y,euler_from_quaternion([q.x,q.y,q.z,q.w])[2]]
            corrected = result['corrected_pose']
            before = [abs(seed[0]-measured[0]), abs(seed[1]-measured[1]), abs(angle(seed[2]-measured[2]))]
            after = [abs(corrected[0]-measured[0]), abs(corrected[1]-measured[1]), abs(angle(corrected[2]-measured[2]))]
            report.update(truth=measured, error_before=before, error_after=after)
            improves = all(after[i] < before[i] for i,key in enumerate(('X','Y','θ')) if key in axes)
            preserves = all(abs(v) < .003 for key,v in zip(('X','Y','θ'),result['delta']) if key not in axes)
            finish(truth.success and improves and preserves and result['last_correction']['observed_axes']==axes)
        elif time.monotonic()-started > 35:
            finish(False)

    timer = QTimer()
    timer.timeout.connect(update)
    timer.start(100)
    return app.exec_()


if __name__ == '__main__':
    raise SystemExit(main())
