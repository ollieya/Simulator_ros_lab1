import unittest

import numpy as np

from robot_panel.stock_mission import BAYS, StockMission, observed_bays, texture_points, world_points


class StockMissionTests(unittest.TestCase):
    def test_parking_sign_is_observed_from_the_approach_before_entering_bays(self):
        mission = StockMission()
        np.testing.assert_allclose(mission.path[mission.parking_view_cursor,:2], [1.05,1.76], atol=.002)
        mission.reset([1.05,1.76,3.14])
        mission.start(); mission.index=5; mission.cursor=mission.parking_view_cursor
        scan=dict(state='live',stamp_ns=1,safety_points=[],transform={'translation':[0,0,0]})
        v,w=mission.update(((0,0,0),True),scan,[],1,True)
        self.assertEqual(v,0.)
        self.assertLess(w,0.)
        self.assertEqual(mission.state,'WAIT_PARKING')
        self.assertFalse(mission.seen_parking)

    def test_course_uses_original_start_and_finish(self):
        mission = StockMission()
        for branch in ('LEFT', 'RIGHT'):
            for bay in (1, 2):
                with self.subTest(branch=branch, bay=bay):
                    mission.direction = branch
                    mission.build_route(bay)
                    path = mission.path
                    np.testing.assert_allclose(path[0, :2], [.8, -1.75], atol=.004)
                    np.testing.assert_allclose(path[mission.stops['park'], :2], BAYS[bay-1], atol=.002)
                    np.testing.assert_allclose(path[-1,:2], [.8,-1.747], atol=.002)
                    maze = path[mission.stops['tunnel']:]
                    self.assertTrue(np.any(np.linalg.norm(maze[:,:2]-[0.,-1.747], axis=1) < .02))
                    self.assertLess(np.max(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)), .022)
                    self.assertEqual(list(mission.stops), [row[0] for row in mission.stages[1:]])
                    construction = path[mission.stops['branch']:mission.stops['search'],:2]
                    for box in [(1.49,.54),(1.74,1.),(1.49,1.464)]:
                        distance = np.linalg.norm(np.maximum(np.abs(construction-box)-[.125,.05],0), axis=1)
                        self.assertGreater(np.min(distance), mission.corridor_radius+.030)

    def test_maze_crosses_between_the_three_cylinders_with_clearance(self):
        mission = StockMission()
        maze = mission.path[mission.stops['tunnel']:,:2]
        cylinders = np.array([[-.61823,-1.33874],[-1.36518,-1.41427],[-1.14094,-.627116]])
        distance = np.linalg.norm(maze[:,None]-cylinders, axis=2)
        self.assertGreater(np.min(distance)-.10, mission.corridor_radius+.035)
        self.assertTrue(np.any(np.all(np.abs(maze-[-1.03,-1.01]) < [.14,.14], axis=1)))
        self.assertTrue(np.any(np.all(np.abs(maze-[-.57,-1.02]) < [.14,.14], axis=1)))

    def test_direction_uses_opposite_loop_branches(self):
        mission = StockMission()
        stop = mission.stops['direction']
        mission.direction = 'LEFT'
        mission.build_route(1)
        left = mission.path[stop+4]
        mission.direction = 'RIGHT'
        mission.build_route(1)
        right = mission.path[stop+4]
        self.assertLess(left[1], mission.path[stop,1])
        self.assertGreater(right[1], mission.path[stop,1])

    def test_parking_ignores_unobserved_space(self):
        origin = np.array([.51,1.18])
        occupied = np.array([[.21,.87],[.24,.89],[.28,.88]])
        self.assertEqual(observed_bays(origin,occupied,np.empty((0,2))), ['occupied','unknown'])
        coverage = origin + 3.*(np.column_stack((np.linspace(.65,.82,20),np.full(20,.8)))-origin)
        self.assertEqual(observed_bays(origin,occupied,coverage), ['occupied','free'])

    def test_straight_markings_correct_heading_without_inventing_along_track_motion(self):
        mission = StockMission()
        mission.index = 1
        mission.pose[:] = [1.035, -1.72, .19]
        forward = np.linspace(.14, .43, 35)
        ppm = 800.
        yellow_y = texture_points([[100,46]])[0,1]
        boundary = dict(state='detected', quality=.9, points=np.column_stack((
            np.full(len(forward),320.-(yellow_y+1.75)*ppm), (.7-forward)*ppm)))
        lane = dict(state='detected', quality=.9, stamp_ns=1, ground_far_m=.7,
                    pixels_per_metre=ppm, reference={'x':320.}, left=boundary)
        mission.correct_from_lane(lane)
        self.assertLess(mission.pose[2], .19)
        self.assertLess(mission.pose[1], -1.72)
        self.assertAlmostEqual(mission.pose[0], 1.035, places=3)
        saved = mission.pose.copy()
        mission.correct_from_lane(lane)
        np.testing.assert_array_equal(mission.pose, saved)
        # A rejected lane may retain individual candidate boundaries for debug.
        # Those candidates must not move the localization estimate.
        lane.update(stamp_ns=2, state='unreliable', quality=0.)
        mission.pose[1] += .02
        saved = mission.pose.copy()
        mission.correct_from_lane(lane)
        np.testing.assert_array_equal(mission.pose, saved)

    def test_stale_sensors_zero_command_then_fresh_frames_can_continue(self):
        mission = StockMission()
        mission.reset([.8,-1.747,0])
        self.assertTrue(mission.start())
        self.assertEqual(mission.update(None,None,[],1,False), (0.,0.))
        self.assertTrue(mission.running)
        for stamp in range(2,5):
            scan = dict(state='live',stamp_ns=stamp,safety_points=[[1,1.]],transform={'translation':[0,0,0]})
            light = [dict(type='TRAFFIC_LIGHT',state='green',stamp_ns=stamp)]
            self.assertEqual(mission.update(((0,0,0),True),scan,light,stamp,True), (0.,0.))
        self.assertGreater(mission.update(((0,0,0),True),scan,light,5,True)[0], 0.)

    def test_imu_delta_corrects_turn_without_using_absolute_imu_heading(self):
        mission = StockMission()
        mission.reset([.8,-1.747,0])
        mission.start()
        scan = dict(state='live', stamp_ns=1, safety_points=[], transform={'translation':[0,0,0]})
        mission.update(((2,3,1.),True), scan, [], 1, True, heading=3.10)
        mission.update(((2,3,1.25),False), scan, [], 2, True, heading=-3.083185307179586)
        np.testing.assert_allclose(mission.pose, [.8,-1.747,.10], atol=1e-8)

    def test_gate_waits_for_open_and_still_honours_the_lidar_corridor(self):
        mission = StockMission()
        mission.reset([-1.36,1.25,0])
        mission.start()
        mission.index = 9
        mission.cursor = mission.gate_wait_cursor
        odometry = ((0,0,0),True)
        scan = dict(state='live', stamp_ns=1, safety_points=[], transform={'translation':[0,0,0]})
        self.assertEqual(mission.update(odometry, scan, [], 1, True), (0.,0.))
        self.assertEqual(mission.state, 'WAIT_BARRIER')
        barrier = [dict(type='BARRIER', state='open', red_sections=4)]
        obstruction = dict(scan, stamp_ns=2, safety_points=[[.2,0.]])
        self.assertEqual(mission.update(odometry, obstruction, barrier, 2, True), (0.,0.))
        self.assertEqual(mission.state, 'BLOCKED')
        self.assertGreater(mission.update(odometry, dict(scan, stamp_ns=3), barrier, 3, True)[0], 0.)
        mission.pose[0] = -1.16
        ambiguous_close = [dict(type='BARRIER', state='closed', red_sections=4)]
        self.assertGreater(mission.update(odometry, dict(scan, stamp_ns=4), ambiguous_close, 4, True)[0], 0.)

    def test_parking_dwell_holds_through_small_position_corrections(self):
        mission = StockMission()
        mission.reset([.27,.80,0])
        mission.start()
        mission.index = 6
        mission.cursor = mission.stops['park']-2
        scan = dict(state='live', stamp_ns=1, safety_points=[], transform={'translation':[0,0,0]})
        odometry = ((0,0,0), True)
        self.assertEqual(mission.update(odometry, scan, [], 1, True), (0., 0.))
        mission.pose[0] += .006
        self.assertEqual(mission.update(odometry, scan, [], 2, True), (0., 0.))
        self.assertEqual(mission.state, 'DWELL')

    def test_maze_matches_the_visible_face_of_the_west_wall(self):
        mission = StockMission()
        truth = np.array([-1.695,.14,-1.54])
        mission.pose[:] = truth-[.05,0.,0.]
        west = np.column_stack((np.full(28,-1.89048), np.linspace(-.16,-.65,28)))
        north = np.column_stack((np.linspace(-1.55,-1.19,25), np.full(25,-.00574)))
        points = np.vstack((west,north))
        local = world_points(points-truth[:2], (0.,0.,-truth[2]))
        for stamp in range(8):
            mission.correct_from_scan('finish', stamp, local, world_points(local,mission.pose), False)
        np.testing.assert_allclose(mission.pose, truth, atol=.015)

    def test_outdoor_localization_matches_visible_wall_face_not_opposite_face(self):
        mission=StockMission()
        truth=np.array([.5,1.7,np.pi])
        mission.pose[:]=truth-[.05,0.,0.]
        east=np.column_stack((np.full(28,.003697),np.linspace(-.65,-.18,28)))
        north=np.column_stack((np.linspace(-.6,-.1,28),np.full(28,-.00574)))
        points=np.vstack((east,north))
        local=world_points(points-truth[:2],(0.,0.,-truth[2]))
        for stamp in range(15):
            mission.correct_from_scan('exit',stamp,local,world_points(local,mission.pose),False)
        np.testing.assert_allclose(mission.pose[:2],truth[:2],atol=.015)
        turn=mission.pose[2]-truth[2]
        self.assertLess(abs(np.arctan2(np.sin(turn),np.cos(turn))),.015)

    def test_maze_checks_the_padded_body_and_wheels_in_route_orientation(self):
        mission = StockMission({
            'base': [-.102,-.070,.038,.070],
            'right_wheel': [-.033,-.089,.033,-.071],
        })
        mission.index = 11
        mission.pose[:] = [-1.755,-.2,-np.pi/2]
        ahead = mission.pose[None,:]
        self.assertFalse(mission.path_blocked(np.array([[-1.878,-.2]]),ahead))
        self.assertTrue(mission.path_blocked(np.array([[-1.855,-.2]]),ahead))
        wall = np.column_stack((np.full(5,-1.890), np.linspace(-.210,-.190,5)))
        wall[2,0] = -1.872
        self.assertFalse(mission.path_blocked(wall, ahead))
        wall[2,0] = -1.83
        self.assertTrue(mission.path_blocked(wall, ahead))
