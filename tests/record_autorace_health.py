"""Read-only, wall-timestamped Gazebo/ROS recorder for the recovery experiments."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import rospy
from gazebo_msgs.srv import GetPhysicsProperties, GetWorldProperties
from geometry_msgs.msg import Twist
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, JointState, LaserScan


def pressure(resource):
    return Path('/proc/pressure', resource).read_text().splitlines()


def sample_process(pid, threads=False):
    proc = Path('/proc', str(pid))
    fields = (proc/'stat').read_text().rsplit(')', 1)[1].split()
    result = dict(state=fields[0], cpu_ticks=int(fields[11])+int(fields[12]),
                  major_faults=int(fields[9]), rss_pages=int(fields[21]))
    if threads:
        result['threads'] = {}
        for task in (proc/'task').iterdir():
            try:
                stat = (task/'stat').read_text().rsplit(')', 1)[1].split()
                result['threads'][task.name] = [(task/'comm').read_text().strip(), stat[0],
                                              int(stat[11])+int(stat[12]), (task/'wchan').read_text().strip()]
            except (OSError, IndexError):
                continue
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('pid', type=int)
    parser.add_argument('--seconds', type=float, default=600.)
    args = parser.parse_args()
    rospy.init_node('autorace_recovery_observer', anonymous=True, disable_signals=True)
    rospy.wait_for_service('/gazebo/get_world_properties', timeout=20)
    world = rospy.ServiceProxy('/gazebo/get_world_properties', GetWorldProperties, persistent=True)
    physics = rospy.ServiceProxy('/gazebo/get_physics_properties', GetPhysicsProperties)()
    command_times = []
    inputs = defaultdict(list)
    lock = threading.Lock()

    def receive(message, key):
        arrived = time.monotonic()
        if key == 'cmd':
            with lock:
                command_times.append([arrived, message.linear.x, message.angular.z])
            return
        stamp = message.clock if key == 'clock' else message.header.stamp
        record = [arrived, stamp.to_nsec()]
        if key == 'joints':
            record.extend([list(message.name), list(message.position), list(message.velocity)])
        with lock:
            inputs[key].append(record)

    topics = (
        ('/clock', Clock, 'clock'), ('/joint_states', JointState, 'joints'),
        ('/camera/image', Image, 'front'), ('/camera_line/image', Image, 'line'),
        ('/scan', LaserScan, 'scan'), ('/cmd_vel', Twist, 'cmd'),
    )
    subscribers = [rospy.Subscriber(topic, kind, receive, callback_args=key, queue_size=1,
                                   buff_size=2**23, tcp_nodelay=True) for topic, kind, key in topics]
    latest = {}
    stop = threading.Event()

    def read_physics_clock():
        while not stop.is_set():
            before = time.monotonic()
            try:
                observed = world()
                latest['world'] = [before, time.monotonic(), observed.sim_time]
            except rospy.ServiceException as error:
                latest['world'] = [before, time.monotonic(), str(error)]
                break
            stop.wait(.17)

    thread = threading.Thread(target=read_physics_clock, daemon=True)
    thread.start()
    stats = subprocess.Popen(['gz','stats','-p','-d',str(int(args.seconds))], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, universal_newlines=True)
    def read_stats():
        for line in stats.stdout:
            latest['gazebo_stats'] = [time.monotonic(), line.strip()]
    threading.Thread(target=read_stats, daemon=True).start()
    try:
        with args.output.open('w', buffering=1) as out:
            print(json.dumps(dict(time_step=physics.time_step, max_update_rate=physics.max_update_rate,
                                  pid=args.pid, wall_origin=time.monotonic(), physics_paused=physics.pause,
                                  effective_cpus=sorted(os.sched_getaffinity(args.pid)))),file=out)
            end = time.monotonic()+args.seconds
            while not rospy.is_shutdown() and time.monotonic()<end and Path('/proc',str(args.pid)).exists():
                start = time.monotonic()
                with lock:
                    frames = {key: list(rows) for key, rows in inputs.items()}
                    inputs.clear()
                    commands = command_times[:]
                    command_times.clear()
                mem = dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
                cpu = Path('/proc/stat').read_text().splitlines()[0].split()[1:]
                observations = latest.copy()
                row = dict(wall=start, ros_ns=rospy.Time.now().to_nsec(), inputs=frames, commands=commands,
                           cpu_ticks=[int(v) for v in cpu], memory_kib=int(mem['MemAvailable'].split()[0]),
                           swap_kib=int(mem['SwapFree'].split()[0]), pressure={k:pressure(k) for k in ('cpu','memory','io')},
                           gzserver=sample_process(args.pid, threads=True), **observations)
                print(json.dumps(row),file=out)
                stop.wait(max(0.,.20-(time.monotonic()-start)))
    finally:
        stop.set()
        stats.terminate()
        for subscriber in subscribers:
            subscriber.unregister()


if __name__ == '__main__':
    main()
