import math
import unittest

import numpy as np

from robot_panel.teaching_mission import TeachingMission, parking_status, project_pose, surveyed_walls


class TeachingMissionTests(unittest.TestCase):
    def test_scan_alignment_recovers_pose_from_static_walls(self):
        segments = surveyed_walls()
        world = np.concatenate([np.linspace(a, b, 15)[1:-1] for a, b in segments])
        truth = np.array([.86, 2.15, math.pi/2])
        local = (world - truth[:2]) @ np.array([[0, -1], [1, 0]])
        estimate = project_pose(truth + [.04, -.045, .035], local, segments)
        np.testing.assert_allclose(estimate, truth, atol=.018)

    def test_parking_requires_observed_clear_space(self):
        origin = np.array([.86, 1.4])
        bays = [(1.3, 1.78), (1.3, 2.54)]
        occupied = np.column_stack((np.full(8, 1.18), np.linspace(1.63, 1.93, 8)))
        free = np.column_stack((np.full(21, 2.10), np.linspace(3.50, 5.40, 21)))
        self.assertEqual(parking_status(origin, occupied, bays)[0], 'occupied')
        self.assertEqual(parking_status(origin, occupied, bays)[1], 'unknown')
        self.assertEqual(parking_status(origin, np.vstack((occupied, free)), bays), ['occupied', 'free'])

    def test_road_pieces_join_and_return_to_original_start(self):
        mission = TeachingMission()
        mission.build_route(1)
        points = mission.path
        self.assertLess(np.max(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)), .04)
        np.testing.assert_allclose(points[-1, :2], [0, -.02], atol=.022)
        self.assertLess(abs(points[-1, 2] % (2*math.pi)), 1e-6)
        self.assertIn('maze', mission.stops)
        self.assertIn('gate', mission.stops)
        self.assertIn('park', mission.stops)

    def test_full_state_machine_with_simulated_sensor_observations(self):
        mission = TeachingMission()
        mission.reset([0., -.02, 0.])
        self.assertTrue(mission.start())
        actual = np.array([0., -.02, 0.])
        command = (0., 0.)
        dt = .2
        rays = np.linspace(-math.pi, math.pi, 360, endpoint=False)
        box = [(1.165, 1.60), (1.435, 1.60), (1.435, 1.96), (1.165, 1.96), (1.165, 1.60)]
        walls = np.vstack((mission.walls, np.asarray(list(zip(box,box[1:])))))
        closed = np.array([[[-1.92, 3.91], [-1.92, 4.49]]])
        loops_in_gate = 0
        for tick in range(4000):
            clock = int(tick*dt*1e9)
            ahead = actual[2]+rays
            direction = np.column_stack((np.cos(ahead), np.sin(ahead)))
            if mission.diagnostic()['result']['stage'] == 'gate':
                loops_in_gate += 1
            obstacles = np.vstack((walls,closed)) if loops_in_gate < 12 else walls
            p = obstacles[:,0]-actual[:2]
            edge = obstacles[:,1]-obstacles[:,0]
            # Cross products solve actual + ray*d = endpoint + edge*t.
            divisor = direction[:,0,None]*edge[:,1]-direction[:,1,None]*edge[:,0]
            with np.errstate(invalid='ignore',divide='ignore'):
                d = (p[:,0]*edge[:,1]-p[:,1]*edge[:,0])/divisor
                t = (p[:,0]*direction[:,1,None]-p[:,1]*direction[:,0,None])/divisor
            ranges = np.where((d>.12) & (t>=0) & (t<=1), d, np.inf).min(axis=1)
            local = np.column_stack((np.cos(rays),np.sin(rays)))
            hits = ranges <= 3.5
            sensor = dict(state='live', stamp_ns=clock, safety_points=(local[hits]*ranges[hits,None]).tolist(),
                          clear_endpoints=(local[~hits]*3.5).tolist(), transform={'translation': [0.,0.,0.]})
            objects = [dict(type='TRAFFIC_LIGHT',state='green',stamp_ns=clock), dict(type='STOP'), dict(type='TUNNEL')]
            stationary = max(abs(v) for v in command) < .001
            command = mission.update((actual.copy(), stationary), sensor, objects, clock, ready=True)
            actual[:2] += dt*command[0]*np.array([math.cos(actual[2]), math.sin(actual[2])])
            actual[2] += dt*command[1]
            if mission.state in ('COMPLETE','FAULT'):
                break
        self.assertEqual(mission.state, 'COMPLETE', (mission.diagnostic()['result'], actual))
        self.assertEqual(mission.selected_bay, 2)
        self.assertLess(np.linalg.norm(actual[:2]), .08)
        self.assertEqual(command, (0.,0.))
