"""Image and geometry contracts for object detection."""
import copy
import json
import math
import time
import unittest

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import CameraInfo
from cv_bridge import CvBridge
from PyQt5.QtWidgets import QApplication

from robot_panel.autorace_mission import confirmed_direction
from robot_panel.object_detection import (ROOT, DEFAULT_CONFIG, ObjectConfig, ObjectDetector,
    WideAngleGeometry, colour_masks, current_objects, empty_objects, iou, map_objects)
from robot_panel.image_processing import ImageSettings
from robot_panel.camera_pipeline import CameraPipeline
from robot_panel.window import PanelWindow
from test_panel_lane_pipeline import Calibrations

app = QApplication.instance() or QApplication(['objects-tests', '-platform', 'offscreen'])


def scene(items=(('traffic_stop', 'traffic_stop', (100, 70, 36, 75)),)):
    rgb = np.full((240, 320, 3), 170, np.uint8)
    root = ROOT/ObjectConfig.load().data['model_root']
    for directory, name, (x, y, w, h) in items:
        texture = cv2.cvtColor(cv2.imread(str(root/directory/'materials/textures'/(name+'.png'))), cv2.COLOR_BGR2RGB)
        rgb[y:y+h, x:x+w] = cv2.resize(texture, (w, h), interpolation=cv2.INTER_AREA)
    return rgb


def confirmed(detector, rgb, geometry_error=None):
    for index in range(3):
        frame = detector.detect(rgb, 1000000000+index*100000000, index*.1, index, geometry_error)
    return frame


def sample(rgb=None, version=1, arrival=1):
    msg = CvBridge().cv2_to_imgmsg(scene() if rgb is None else rgb, 'rgb8')
    msg.header.stamp = rospy.Time.from_sec(1+version*.1)
    return version, msg, arrival


class ObjectsTests(unittest.TestCase):
    def test_masks_wrap_red_and_separate_colours(self):
        hues = np.array([[[0, 255, 200], [178, 255, 200], [110, 255, 200], [60, 255, 200], [30, 255, 200], [0, 0, 200]]], np.uint8)
        masks = colour_masks(cv2.cvtColor(hues, cv2.COLOR_HSV2RGB), ObjectConfig.load())
        self.assertEqual(masks['red'].tolist(), [[255, 255, 0, 0, 0, 0]])
        self.assertEqual(int(masks['blue'][0, 2]), 255)
        self.assertEqual(int(masks['green'][0, 3]), 255)
        self.assertEqual(int(masks['yellow'][0, 4]), 255)

    def test_official_template_loading_and_measured_size(self):
        detector = ObjectDetector()
        self.assertIsNone(detector.error)
        self.assertEqual(len(detector.templates), 8)
        for t in detector.templates:
            self.assertTrue(0 < t['height_m'] < .25)
            self.assertEqual(t['gray'].shape, (40, 40))

    def test_three_signs(self):
        for directory, name, category in [('traffic_stop', 'traffic_stop', 'STOP'),
            ('traffic_parking', 'traffic_parking', 'PARKING'), ('traffic_tunnel', 'tunnel', 'TUNNEL')]:
            with self.subTest(category=category):
                objects = confirmed(ObjectDetector(), scene(((directory, name, (100, 70, 36, 75)),))).result['objects']
                self.assertIn(category, [o['type'] for o in objects])
                self.assertNotIn('TRAFFIC_LIGHT', [o['type'] for o in objects])

    def test_stop_from_the_actual_oblique_crossing_approach(self):
        path = ROOT/'evidence/autorace_safety_arbitration/stock_stop_centred.png'
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        result = confirmed(ObjectDetector(), rgb).result
        stop, = [obj for obj in result['objects'] if obj['type'] == 'STOP']
        self.assertEqual(stop['validity'], 'detected_position_unknown')
        self.assertGreaterEqual(stop['quality'], .72)
        self.assertTrue(any(obj['type'] == 'BARRIER' and obj['state'] == 'closed' for obj in result['objects']))

    def test_upright_beam_near_edge_after_opening(self):
        path = ROOT/'evidence/autorace_safety_arbitration/stock_gate_frame.png'
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        result = confirmed(ObjectDetector(), rgb).result
        beams = [obj for obj in result['objects'] if obj['type'] == 'BARRIER' and obj.get('red_sections',0) >= 3]
        self.assertTrue(any(obj['state']=='open' and obj['validity']!='ambiguous' for obj in beams))

    def test_multiple_same_type_independent_tracks(self):
        rgb = scene((('traffic_stop', 'traffic_stop', (40, 65, 36, 75)), ('traffic_stop', 'traffic_stop', (200, 65, 36, 75))))
        objects = confirmed(ObjectDetector(), rgb).result['objects']
        stops = [o for o in objects if o['type'] == 'STOP']
        self.assertEqual(len(stops), 2)
        self.assertEqual(len(set(o['track_id'] for o in stops)), 2)

    def test_other_signs_are_negatives(self):
        for name in ('traffic_noentry', 'traffic_construction', 'traffic_intersection'):
            with self.subTest(name=name):
                result = confirmed(ObjectDetector(), scene(((name, name, (100, 70, 36, 75)),))).result
                self.assertFalse([o for o in result['objects'] if o['validity'] != 'ambiguous'])

    def test_direction_requires_three_strong_frames_and_is_nonmetric(self):
        for label in ('LEFT', 'RIGHT'):
            name = 'traffic_'+label.lower()
            rgb = scene(((name, name, (100, 70, 36, 75)),))
            detector = ObjectDetector()
            for i in range(3):
                stamp = 1000000000+i*100000000
                now = 1+i*.1
                result = detector.detect(rgb, stamp, now, i).result
                expected = label if i == 2 else None
                self.assertEqual(confirmed_direction(result, now, stamp, .6), expected)
            obj = next(o for o in result['objects'] if o['type'] == label)
            self.assertFalse(obj['navigation_usable'])
            self.assertIsNone(obj['distance_m'])
            self.assertIsNone(confirmed_direction(result, now+.61, stamp, .6))
            self.assertIsNone(confirmed_direction(result, now, stamp+610000000, .6))
            # Replaying a timestamp cannot carry forward a confirmation.
            result = detector.detect(rgb, stamp, now, 3).result
            self.assertIsNone(confirmed_direction(result, now, stamp, .6))

    def test_conflicting_directions_reset_visual_confirmation(self):
        left = ('traffic_left', 'traffic_left', (60, 70, 36, 75))
        right = ('traffic_right', 'traffic_right', (190, 70, 36, 75))
        detector = ObjectDetector()
        result = confirmed(detector, scene((left, right))).result
        streaks = {o['type']: o['direction_frames'] for o in result['objects']
                   if o['type'] in ('LEFT', 'RIGHT')}
        self.assertEqual(streaks, {'LEFT': 0, 'RIGHT': 0})
        self.assertIsNone(confirmed_direction(result, .2, 1200000000, .6))
        result = detector.detect(scene((left,)), 1300000000, .3, 3).result
        self.assertEqual(next(o for o in result['objects'] if o['type'] == 'LEFT')['direction_frames'], 1)

    def test_identical_parking_arrow_is_a_nonmetric_left_glyph(self):
        rgb = scene((('traffic_pl_left', 'traffic_pl_left', (100, 70, 36, 75)),))
        result = confirmed(ObjectDetector(), rgb).result
        self.assertEqual(confirmed_direction(result, .2, 1200000000, .6), 'LEFT')
        self.assertFalse(result['objects'][0]['navigation_usable'])

    def test_plain_colour_blobs_not_confirmed(self):
        rgb = np.full((240, 320, 3), 170, np.uint8)
        cv2.circle(rgb, (70, 90), 17, (220, 0, 0), -1)
        cv2.rectangle(rgb, (160, 70), (190, 110), (0, 240, 0), -1)
        result = confirmed(ObjectDetector(), rgb).result
        self.assertFalse([o for o in result['objects'] if o['validity'] != 'ambiguous'])

    def test_first_frame_is_ambiguous_and_no_navigation(self):
        result = ObjectDetector().detect(scene(), 100, 1, 1).result
        self.assertTrue(result['objects'])
        self.assertTrue(all(o['validity'] == 'ambiguous' and not o['navigation_usable'] and o['distance_m'] is None for o in result['objects']))

    def test_repeated_stamp_cannot_confirm(self):
        detector = ObjectDetector()
        for _ in range(3):
            result = detector.detect(scene(), 100, 1, 1).result
        self.assertTrue(all(o['consecutive_frames'] == 1 for o in result['objects']))

    def test_temporal_gap_resets_confirmation(self):
        detector = ObjectDetector()
        confirmed(detector, scene())
        result = detector.detect(scene(), 2000000000, 3, 3).result
        self.assertTrue(all(o['consecutive_frames'] == 1 for o in result['objects']))

    def test_all_light_states_from_pixels(self):
        for colour in ('red', 'yellow', 'green'):
            rgb = scene((('traffic_light_'+colour, 'traffic_light_'+colour, (100, 70, 36, 75)),))
            lights = [o for o in confirmed(ObjectDetector(), rgb).result['objects'] if o['type'] == 'TRAFFIC_LIGHT']
            self.assertEqual([o['state'] for o in lights], [colour])
            self.assertEqual(lights[0]['validity'], 'detected')

    def test_dark_housing_unknown_is_ambiguous(self):
        rgb = np.full((240, 320, 3), 170, np.uint8)
        rgb[70:145, 100:136] = 0
        objects = confirmed(ObjectDetector(), rgb).result['objects']
        self.assertEqual(objects[0]['state'], 'unknown')
        self.assertEqual(objects[0]['validity'], 'ambiguous')
        self.assertFalse(objects[0]['navigation_usable'])

    def test_mismatched_lamp_slot_is_unknown(self):
        rgb = np.full((240, 320, 3), 170, np.uint8)
        rgb[70:145, 100:136] = 0
        cv2.circle(rgb, (118, 132), 10, (240, 0, 0), -1)
        lights = confirmed(ObjectDetector(), rgb).result['objects']
        self.assertEqual(lights[0]['state'], 'unknown')

    def test_bar_open_closed_and_no_fabricated_range(self):
        for vertical in (False, True):
            rgb = np.full((240, 320, 3), 170, np.uint8)
            patch = np.full((12, 80, 3), 240, np.uint8)
            for x in range(0, 80, 20): patch[:, x:x+10] = (240, 0, 0)
            if vertical: patch = np.rot90(patch)
            h, w = patch.shape[:2]
            rgb[70:70+h, 100:100+w] = patch
            bars = [o for o in confirmed(ObjectDetector(), rgb).result['objects'] if o['type'] == 'BARRIER']
            self.assertEqual(len(bars), 1)
            self.assertEqual(bars[0]['state'], 'open' if vertical else 'closed')
            self.assertIsNone(bars[0]['distance_m'])

    def test_stock_barrier_range_on_rendered_open_and_closed_beams(self):
        evidence = ROOT/'evidence/objects'
        for model, state in (('traffic_bar_down', 'open'), ('traffic_bar_up', 'closed')):
            with self.subTest(state=state):
                rgb = cv2.cvtColor(cv2.imread(str(evidence/(model+'_00_2.png'))), cv2.COLOR_BGR2RGB)
                result = confirmed(ObjectDetector(), rgb).result
                barrier, = [obj for obj in result['objects'] if obj['type'] == 'BARRIER']
                self.assertEqual(barrier['state'], state)
                self.assertIsNotNone(barrier['distance_m'])
                self.assertAlmostEqual(barrier['distance_m'], .49, delta=.08)
                self.assertTrue(any(marker['metric'] for marker in map_objects(result, .2)))

    def test_occluded_barrier_has_no_range(self):
        path = ROOT/'evidence/objects/barrier_partial_occlusion_2.png'
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        barrier, = [obj for obj in confirmed(ObjectDetector(), rgb).result['objects'] if obj['type'] == 'BARRIER']
        self.assertIsNone(barrier['distance_m'])

    def test_one_red_white_block_not_barrier(self):
        rgb = np.full((240, 320, 3), 240, np.uint8)
        rgb[80:90, 100:140] = (220, 0, 0)
        self.assertFalse([o for o in confirmed(ObjectDetector(), rgb).result['objects'] if o['type'] == 'BARRIER'])

    def test_angle_centre_and_sign(self):
        g = WideAngleGeometry(ObjectConfig.load())
        self.assertAlmostEqual(g.bearing(160, 120), 0, delta=.06)
        self.assertGreater(g.bearing(100, 120), 0)
        self.assertLess(g.bearing(220, 120), 0)
        self.assertAlmostEqual(g.bearing(0, 120), math.degrees(3.183/2), delta=.06)

    def test_ray_unit_and_forward_inverse_roundtrip(self):
        g = WideAngleGeometry(ObjectConfig.load())
        for u, v in ((70, 80), (160, 120), (230, 180)):
            ray = g.ray(u, v)
            self.assertAlmostEqual(np.linalg.norm(ray), 1)
            optical = g.rotation.T @ ray
            theta = math.atan2(np.linalg.norm(optical[:2]), optical[2])
            radius = 160*math.tan(theta/4)/math.tan(3.183/8)
            pixel = np.array([160, 120])+radius*optical[:2]/max(1e-12, np.linalg.norm(optical[:2]))
            np.testing.assert_allclose(pixel, [u, v], atol=1e-9)

    def test_distance_decreases_with_height_and_accounts_offset(self):
        g = WideAngleGeometry(ObjectConfig.load())
        near = g.locate([150, 100, 20, 40], .2)
        far = g.locate([150, 110, 20, 20], .2)
        self.assertLess(near['distance_m'], far['distance_m'])
        self.assertAlmostEqual(near['position_base_link_m'][0], near['distance_m'], delta=.001)

    def test_unknown_clipped_tiny_outofrange_distances(self):
        g = WideAngleGeometry(ObjectConfig.load())
        for box, height in (([1, 70, 20, 30], .2), ([130, 70, 8, 8], .2), ([130, 70, 20, 30], None), ([130, 70, 20, 30], 3)):
            self.assertIsNone(g.locate(box, height)['distance_m'])

    def test_geometry_failure_keeps_class_but_clears_position(self):
        result = confirmed(ObjectDetector(), scene(), 'No TF').result
        self.assertTrue(result['objects'])
        self.assertTrue(all(o['bearing_deg'] is None and o['distance_m'] is None and not o['navigation_usable'] for o in result['objects']))

    def test_changed_urdf_optics_rejects_geometry(self):
        detector = ObjectDetector()
        xml = '<robot><sensor type="wideanglecamera"><camera><horizontal_fov>1.4</horizontal_fov></camera></sensor></robot>'
        self.assertIsNotNone(detector.check_description(xml))

    def test_light_housing_merged_with_dark_road(self):
        rgb = scene((('traffic_light_green', 'traffic_light_green', (100, 70, 36, 75)),))
        rgb[145:, :] = 0
        lights = [o for o in confirmed(ObjectDetector(), rgb).result['objects'] if o['type'] == 'TRAFFIC_LIGHT']
        self.assertEqual([o['state'] for o in lights], ['green'])

    def test_diagonal_barrier_state_is_unknown(self):
        rgb = np.full((240, 320, 3), 170, np.uint8)
        patch = np.full((12, 80, 3), 240, np.uint8)
        for x in range(0, 80, 20): patch[:, x:x+10] = (240, 0, 0)
        rgb[100:112, 120:200] = patch
        affine = cv2.getRotationMatrix2D((160, 106), 45, 1)
        rgb = cv2.warpAffine(rgb, affine, (320, 240), borderValue=(170, 170, 170))
        bars = [o for o in confirmed(ObjectDetector(), rgb).result['objects'] if o['type'] == 'BARRIER']
        self.assertTrue(bars)
        self.assertTrue(all(o['state'] == 'unknown' and not o['navigation_usable'] for o in bars))

    def test_map_metric_direction_and_outside(self):
        obj = confirmed(ObjectDetector(), scene()).result['objects'][0]
        obj.update(bearing_deg=0, position_base_link_m=[1, 0], navigation_usable=True)
        result = empty_objects('detected'); result['objects'] = [obj]
        marker = map_objects(result, 1)[0]
        self.assertEqual((marker['screen_x'], marker['screen_y']), (200, 150))
        obj.update(position_base_link_m=[8, 0])
        self.assertTrue(map_objects(result, 1)[0]['outside'])
        obj.update(position_base_link_m=None, navigation_usable=False)
        self.assertFalse(map_objects(result, 1)[0]['metric'])

    def test_stale_never_has_map_markers(self):
        result = confirmed(ObjectDetector(), scene()).result
        self.assertEqual(current_objects(result, 5)['state'], 'stale')
        self.assertFalse(map_objects(result, 5))

    def test_bad_configuration_fails_closed(self):
        self.assertIsNotNone(ObjectDetector(path='/missing-objects.json').error)
        original = json.loads(DEFAULT_CONFIG.read_text())
        for mutate in (lambda d: d.update(roi=[0, 0, 2, 1]), lambda d: d['hsv']['red'][0][0].__setitem__(0, 200),
                       lambda d: d['calibration'].update(c2=0), lambda d: d['templates'].update(size=0),
                       lambda d: d['filtering'].update(confirm_frames=-1), lambda d: d.update(stale_seconds=float('nan'))):
            data = copy.deepcopy(original); mutate(data)
            with self.assertRaises((ValueError, KeyError, TypeError)): ObjectConfig(data)

    def test_required_metadata(self):
        objects = confirmed(ObjectDetector(), scene()).result['objects']
        required = {'type', 'state', 'bbox', 'centre_px', 'size_px', 'quality', 'quality_kind', 'source', 'stamp_ns',
                    'validity', 'bearing_deg', 'distance_m', 'navigation_usable'}
        self.assertTrue(all(required <= set(o) for o in objects))


class ObjectPipelineTests(unittest.TestCase):
    def pipeline(self):
        return CameraPipeline(CvBridge())

    def test_disabled_does_no_detection(self):
        pipeline = self.pipeline()
        pipeline.process('front', sample(), ImageSettings(), 1)
        self.assertEqual(pipeline.object_detection_count, 0)

    def test_toggles_and_modes_reuse_unannotated_frame(self):
        pipeline = self.pipeline(); raw = sample(); before = bytes(raw[1].data)
        results = []
        for mode in range(5):
            settings = ImageSettings(object_enabled=True, front_mode=mode, show_text=bool(mode%2),
                object_boxes=bool(mode%2), object_positions=bool(mode%3), object_debug=bool(mode%2))
            pipeline.process('front', raw, settings, 1)
            results.append(copy.deepcopy(pipeline.objects['objects']))
        self.assertEqual(pipeline.object_detection_count, 1)
        self.assertTrue(all(r == results[0] for r in results))
        self.assertEqual(bytes(raw[1].data), before)

    def test_stale_waiting_camera_error_and_recovery(self):
        pipeline = self.pipeline(); settings = ImageSettings(object_enabled=True, object_debug=True)
        pipeline.process('front', sample(), settings, 1)
        pipeline.process('front', sample(), settings, 3)
        self.assertEqual(pipeline.objects['state'], 'stale')
        self.assertIsNone(pipeline.object_debug)
        pipeline.process('front', None, settings, 3)
        self.assertEqual(pipeline.objects['state'], 'waiting')
        bad = sample(version=2); bad[1].data = b'bad'
        pipeline.process('front', bad, settings, 1)
        self.assertEqual(pipeline.objects['state'], 'camera_error')
        pipeline.process('front', sample(version=3), settings, 1)
        self.assertTrue(pipeline.objects['objects'])

    def test_ros_stamp_stale_even_if_arrival_fresh(self):
        pipeline = self.pipeline()
        pipeline.process('front', sample(), ImageSettings(object_enabled=True), 1, clock_ns=8000000000)
        self.assertEqual(pipeline.objects['state'], 'stale')

    def test_config_error_does_not_kill_camera(self):
        pipeline = CameraPipeline(CvBridge(), object_detector=ObjectDetector(path='/missing.json'))
        pipeline.process('front', sample(), ImageSettings(object_enabled=True), 1)
        self.assertEqual(pipeline.objects['state'], 'error')
        self.assertEqual(pipeline.states['front']['state'], 'live')

    def test_line_camera_cannot_overwrite_front_objects(self):
        pipeline = self.pipeline(); settings = ImageSettings(object_enabled=True)
        pipeline.process('front', sample(), settings, 1)
        old = pipeline.objects
        pipeline.process('line', sample(), settings, 1)
        self.assertIs(pipeline.objects, old)

    def test_disable_clears_all_object_state(self):
        pipeline = self.pipeline()
        pipeline.process('front', sample(), ImageSettings(object_enabled=True, object_debug=True), 1)
        pipeline.process('front', sample(), ImageSettings(), 1)
        self.assertFalse(pipeline.objects['objects'])
        self.assertIsNone(pipeline.object_cache)
        self.assertIsNone(pipeline.object_debug)

    def test_bev_suppresses_object_overlay_and_keeps_raw_detection(self):
        pipeline = CameraPipeline(CvBridge(), calibrations=Calibrations())
        raw = sample()
        settings = ImageSettings(object_enabled=True, front_perspective=True)
        info = CameraInfo(width=320, height=240)
        pipeline.process('front', raw, settings, 1, camera_info=info)
        self.assertTrue(pipeline.objects['objects'])
        self.assertTrue(pipeline.objects['overlay_suppressed_bev'])
        image = pipeline.images['front']['image']
        pipeline.process('front', raw, ImageSettings(object_enabled=True, front_perspective=True, object_boxes=False, object_positions=False), 1, camera_info=info)
        self.assertEqual(image, pipeline.images['front']['image'])
        self.assertEqual(pipeline.object_detection_count, 1)

    def test_ui_independent_switches_and_card_stale(self):
        window = PanelWindow(start_ros=False)
        window.object_card.enable.setChecked(True)
        window.object_card.boxes.setChecked(False)
        window.object_card.debug.setChecked(True)
        options = window.bridge.image_options()
        self.assertTrue(options.object_enabled and options.object_positions and options.object_debug)
        self.assertFalse(options.object_boxes or options.show_text or options.lane_enabled)
        self.assertTrue(window.object_dialog.isVisible())
        result = confirmed(ObjectDetector(), scene()).result
        window.object_card.update_result(result)
        self.assertEqual(window.object_card.last_result['state'], 'stale')
        self.assertFalse(window.object_card.last_result['objects'])
        window.close()


if __name__ == '__main__': unittest.main()
