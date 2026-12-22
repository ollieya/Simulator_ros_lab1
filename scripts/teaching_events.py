#!/usr/bin/env python3
"""Scenario-only actor. It moves scene objects and publishes no robot commands."""
import json
from pathlib import Path
import sys
import time

from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import GetWorldProperties, SetModelState
import rospy


def main():
    rospy.init_node('teaching_events')
    geometry = json.loads(Path(sys.argv[1]).read_text())
    occupied = rospy.get_param('~occupied_bay', 1)
    mode = rospy.get_param('~mode', 'cycle')
    if occupied not in (1,2) or mode not in ('cycle','trial','mission'):
        raise ValueError('Invalid teaching scenario')
    rospy.wait_for_service('/gazebo/set_model_state', 25)
    rospy.wait_for_service('/gazebo/get_world_properties', 25)
    properties = rospy.ServiceProxy('/gazebo/get_world_properties', GetWorldProperties)
    required = {'parked_vehicle','teaching_barrier',*('teaching_light_'+color for color in ('red','yellow','green'))}
    for _ in range(35):
        if required.issubset(properties().model_names):
            break
        time.sleep(.25)
    else:
        raise RuntimeError('Teaching scene models are missing')
    place = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)

    def move(name, x, y, z):
        state = ModelState(model_name=name, reference_frame='world')
        state.pose.position.x, state.pose.position.y, state.pose.position.z = x,y,z
        state.pose.orientation.w = 1.
        result = place(state)
        if not result.success:
            raise RuntimeError(f'{name}: {result.status_message}')

    move('parked_vehicle', *geometry['occupied_bay_positions'][occupied-1], 0.)
    start = rospy.Time.now().to_sec()
    last = None
    while not rospy.is_shutdown():
        elapsed = max(0., rospy.Time.now().to_sec()-start)
        phase = elapsed % 25 if mode == 'cycle' else elapsed
        color = 'red' if phase < 7 else 'yellow' if phase < 11 else 'green'
        opened = ((mode == 'cycle' and 11 <= phase < 19) or
                  (mode == 'mission' and 18 <= elapsed % 52 < 50))
        current = color, opened
        if current != last:
            x,y,_ = geometry['light_origin']
            for name in ('red','yellow','green'):
                if name != color:
                    move('teaching_light_'+name,x,y,-3.)
            move('teaching_light_'+color,x,y,0.)
            move('teaching_barrier',*geometry['barrier_xy'], .40 if opened else 0.)
            rospy.loginfo('Teaching scene t=%.3f light=%s barrier=%s occupied_bay=%d',
                          elapsed,color,'open' if opened else 'closed',occupied)
            last = current
        rospy.sleep(.15)


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
