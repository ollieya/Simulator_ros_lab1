"""One manual, straight run with independent pose and wheel measurements."""
import json
import math
from pathlib import Path
import sys
import threading
import time

from gazebo_msgs.msg import ModelStates
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
import rosgraph
import rospy

from robot_panel.control import ControlConfig
from robot_panel.window import PanelWindow


def main():
    output = Path(sys.argv[1])
    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    window = PanelWindow(control_config=ControlConfig(linear_speed_m_s=.012))
    window.resize(1360, 1020)
    window.show()
    timer = QTimer()
    report = dict(poses=[], encoder=[])
    lock = threading.Lock()
    start = time.monotonic()
    move_started = None
    subscriber = None
    closed = False

    def on_pose(msg):
        if 'autorace' not in msg.name:
            return
        index = msg.name.index('autorace')
        p, q, twist = msg.pose[index].position, msg.pose[index].orientation, msg.twist[index]
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        row = [time.monotonic(),rospy.Time.now().to_nsec(),p.x,p.y,p.z,yaw,twist.linear.x,twist.angular.z]
        with lock:
            report['poses'].append(row)

    def stop(reason):
        nonlocal closed
        report['reason'] = reason
        window.bridge.emergency_stop()
        window.grab().save(str(output/'manual-panel.png'))
        window.close()
        closed = True

    def tick():
        nonlocal subscriber, move_started
        now = time.monotonic()
        if closed:
            if not window.bridge.isRunning():
                timer.stop()
                app.quit()
            return
        if now-start>85 or (move_started is not None and now-move_started>32):
            stop('bounded timeout')
            return
        if subscriber is None and window.bridge.command_pump is not None:
            subscriber = rospy.Subscriber('/gazebo/model_states',ModelStates,on_pose,queue_size=1)
        with lock:
            pose = report['poses'][-1] if report['poses'] else None
        snapshot = window.last_snapshot
        if not snapshot or pose is None:
            return
        encoder = window.bridge.encoder_snapshot()
        lidar = snapshot['lidar']
        ready = window.bridge.control.ready and encoder['state']=='active' and lidar['state']=='live'
        safe = ready and (lidar.get('minimum_m') or 0.)>.20 and abs(pose[3]+1.747)<.025 and abs(pose[5])<.10
        if move_started is None:
            if not safe or not encoder['stationary'] or not window.motion_buttons['forward'].isEnabled():
                return
            publishers = rosgraph.Master('/manual_contact_check').getSystemState()[0]
            if [node for topic,nodes in publishers if topic=='/cmd_vel' for node in nodes]!=[rospy.get_name()]:
                stop('unexpected cmd_vel publishers')
                return
            if not .795<pose[2]<.805:
                stop('unexpected start')
                return
            report['start'] = pose
            report['cmd_vel_publishers'] = [rospy.get_name()]
            window.motion_buttons['forward'].click()
            move_started = now
            return
        report['encoder'].append(dict(wall=now, x=encoder['x'],y=encoder['y'], heading=encoder['heading_deg'],
                                      path=encoder['path_m'], state=encoder['state']))
        if not safe or now-pose[0]>.35:
            stop('sensor or corridor guard')
        elif pose[2]>=.978:
            stop('bounded straight completed')
        elif encoder['path_m']>.22:
            stop('wheel path limit')

    timer.timeout.connect(tick)
    timer.start(55)
    app.exec_()
    if subscriber is not None:
        subscriber.unregister()
    report['success'] = report.get('reason')=='bounded straight completed'
    (output/'manual-contact-run.json').write_text(json.dumps(report))
    return 0 if report['success'] else 1


if __name__=='__main__':
    sys.exit(main())
