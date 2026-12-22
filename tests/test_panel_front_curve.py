import math
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from robot_panel.curve_sensor_fusion import CurveFusion, local_stripe, pose_at
from robot_panel.front_lane_detection import FrontGroundProjection, detect_front_lane
from robot_panel.lane_detection import LaneConfig
from robot_panel.perspective_correction import PerspectiveCalibrations


class FrontCurveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calibration = PerspectiveCalibrations().get("front")
        c = cls.calibration
        cls.info = SimpleNamespace(width=320, height=240, header=SimpleNamespace(frame_id=c.info["frame_id"]),
                                   **{k: c.info[k] for k in ("K", "P", "R", "D", "distortion_model")})
        cls.tf = dict(frame=c.tf["child"], translation=c.tf["translation"], quaternion=c.tf["quaternion"])
        cls.projection = FrontGroundProjection(cls.info, cls.tf, c)
        cls.config = LaneConfig.load()

    def image(self, yellow=True, white=True, *, lateral_offset=0., heading_deg=0.):
        rgb = np.zeros((240, 320, 3), np.uint8)
        angle = math.radians(heading_deg)
        rotation = np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
        for seen, lateral, colour in ((yellow, .125, (255, 235, 0)), (white, -.125, (255, 255, 255))):
            if not seen:
                continue
            x = np.linspace(.10, .55, 100)
            xy = np.column_stack((x, np.full_like(x, lateral+lateral_offset))) @ rotation
            uv, ok = self.projection.ground_to_pixels(xy)
            cv2.polylines(rgb, [np.rint(uv[ok]).astype(np.int32)], False, colour, 4)
        cv2.circle(rgb, (225, 110), 7, (255, 240, 0), -1)
        return rgb

    def detect(self, rgb, clock=1000000000, now=1.):
        return detect_front_lane(rgb, self.projection, stamp_ns=1000000000, arrived=1., now=now,
                                 clock_ns=clock, epoch=0, lane_config=self.config)

    def test_roundtrip_flat_and_compensated_plane(self):
        xy = np.array([[.22, .10], [.31, -.12], [.43, .14]])
        for normal in ((0., 0., 1.), (.015, 0., math.sqrt(1-.015**2))):
            uv, ok = self.projection.ground_to_pixels(xy, normal, -.002)
            restored, ok_inverse = self.projection.pixels_to_ground(uv, normal, -.002)
            self.assertTrue(ok.all() and ok_inverse.all())
            self.assertTrue(np.allclose(restored[:, :2], xy, atol=1e-9))
        uv, _ = self.projection.ground_to_pixels(xy, (.015, 0., math.sqrt(1-.015**2)))
        uncorrected, _ = self.projection.pixels_to_ground(uv)
        self.assertGreater(np.max(np.abs(uncorrected[:, :2]-xy)), .01)

    def test_masks_and_pair_with_isolated_distractor(self):
        frame = self.detect(self.image())
        self.assertTrue(frame.raw_masks["yellow"].any())
        self.assertTrue(frame.raw_masks["white"].any())
        self.assertEqual(frame.result["state"], "paired")
        self.assertGreater(frame.result["observed_length_m"], .12)
        self.assertTrue(all(abs(y) < .025 for _, y in frame.result["center_m"]))
        self.assertIsNone(frame.result["uncertainty"]["certified_bound_m"])

    def test_one_stripe_and_no_stripe_are_rejected(self):
        for args in ((True, False), (False, True), (False, False)):
            self.assertEqual(self.detect(self.image(*args)).result["state"], "unreliable")

    def test_signed_heading_and_combined_offset_with_partial_visibility(self):
        for sign in (-1, 1):
            result = self.detect(self.image(lateral_offset=sign*.010, heading_deg=sign*5.)).result
            self.assertEqual(result["state"], "paired")
            self.assertGreater(sign*result["heading_rad"], 0.)
            self.assertTrue(all(sign*y > 0 for _, y in result["center_m"]))

    def test_bad_tf_camera_info_and_timestamps(self):
        with self.assertRaises(ValueError):
            FrontGroundProjection(self.info, dict(self.tf, translation=[0, 0, 0]), self.calibration)
        changed = SimpleNamespace(**vars(self.info))
        changed.width = 640
        with self.assertRaises(ValueError):
            FrontGroundProjection(changed, self.tf, self.calibration)
        self.assertEqual(self.detect(self.image(), clock=999000000).result["state"], "unavailable")
        self.assertEqual(self.detect(self.image(), now=1.61).result["state"], "unavailable")


class CurveFusionTests(unittest.TestCase):
    def setUp(self):
        self.fusion = CurveFusion()
        self.encoder = dict(state="active", age_s=.02, epoch=3, revision=2, history_revision=2)
        self.now = 3.
        self.clock = 1050000000

    def camera(self, source, stamp=1000000000, partial=False, y_delta=0.):
        x = [.13, .16, .19, .22, .25, .28]
        result = dict(source=source, stamp_ns=stamp, arrived=2.98, epoch=3, tf_ok=True,
                      state="partial" if partial else "paired", quality=.9, observed_length_m=.15,
                      heading_rad=0., curvature_m_inv=0., right_m=[[a, -.125+y_delta] for a in x])
        if not partial:
            result.update(left_m=[[a, .125+y_delta] for a in x], center_m=[[a, y_delta] for a in x])
        return result

    def update(self, front, lower, history=(), **kwargs):
        return self.fusion.update(front, lower, self.encoder, history, now=self.now, clock_ns=self.clock, epoch=3, **kwargs)

    def test_local_one_color_requires_support_and_preserves_front_uncertainty(self):
        front = self.camera("front")
        lower = dict(self.camera("line", partial=True), right_m=[], state="unreliable")
        masks = {color: np.zeros((200, 200), np.uint8) for color in ("white", "yellow")}
        masks["white"][:, 147:154] = 255
        valid = np.ones_like(masks["white"], dtype=bool)
        paint = (masks, valid, 400., .45, 100.)
        withheld = self.update(front, lower, lower_paint=paint)
        self.assertEqual(withheld["diagnostic_status"], "FRONT_ONLY_VALID")
        self.assertFalse(withheld["center_m"])
        self.fusion = CurveFusion()
        result = self.update(front, lower, [(1000000000, (0., 0., 0.))], lower_paint=paint)
        self.assertEqual(result["diagnostic_status"], "CROSS_CAMERA_OBSERVED")
        self.assertEqual(list(result["local_lower_support_m"]), ["right_m"])
        self.assertEqual(result["quality"], front["quality"])
        self.assertFalse(result["motion_authorized"])

    def test_local_stripe_refuses_parallel_distractor_and_mask_edges(self):
        points = self.camera("front")["right_m"]
        mask = np.zeros((200, 200), np.uint8)
        valid = np.ones_like(mask, dtype=bool)
        mask[:, 160:167] = 255
        self.assertEqual(local_stripe(points, mask, valid, 400., .45, 100.), [])
        mask[:, 147:154] = 255
        self.assertEqual(local_stripe(points, mask, valid, 400., .45, 100.), [])
        mask[:, 160:167] = 0
        valid[:, 146:150] = False
        self.assertEqual(local_stripe(points, mask, valid, 400., .45, 100.), [])

    def test_two_pairs_preserve_lower_and_do_not_multiply_quality(self):
        result = self.update(self.camera("front"), self.camera("line"), prefer_lower=True)
        self.assertEqual(result["state"], "observed")
        self.assertEqual(result["primary"], "line")
        self.assertEqual(result["quality"], .9)
        self.assertIsNone(result["certified_bound_m"])
        self.assertFalse(result["motion_authorized"])
        self.assertEqual(self.update(self.camera("front"), self.camera("line"))["state"], "unavailable")

    def test_partial_lower_can_only_corroborate_front_pair(self):
        front, line = self.camera("front"), self.camera("line", partial=True)
        result = self.update(front, line)
        self.assertEqual(result["center_m"], front["center_m"])
        self.assertEqual(set(result["discrepancy_m"]), {"right_m"})
        self.assertEqual(CurveFusion().update(self.camera("front", partial=True), line, self.encoder, [],
                                             now=self.now, clock_ns=self.clock, epoch=3)["state"], "unreliable")

    def test_conflict_loss_and_recovery_on_new_frames(self):
        self.assertEqual(self.update(self.camera("front", y_delta=.045), self.camera("line"))["state"], "conflict")
        self.assertEqual(self.update(None, self.camera("line"))["state"], "unavailable")
        result = self.update(self.camera("front", 1010000000), self.camera("line", 1010000000))
        self.assertEqual(result["state"], "observed")

    def test_age_epoch_tf_and_encoder_fail_closed(self):
        front, line = self.camera("front"), self.camera("line")
        for key, value in (("tf_ok", False), ("epoch", 2), ("arrived", 1.)):
            self.assertEqual(self.update(front, dict(line, **{key: value}))["state"], "unavailable")
        self.encoder["state"] = "error"
        self.assertEqual(self.update(front, line)["state"], "unavailable")

    def test_transfer_uses_only_bracketed_poses(self):
        a, b = 1000000000, 1040000000
        front, line = self.camera("front", a), self.camera("line", b, y_delta=-.012)
        self.assertEqual(self.update(front, line)["state"], "unavailable")
        self.encoder["history_revision"] = 1
        history = [(a, (0., 0., 0.)), (b, (0., .012, 0.))]
        self.assertEqual(self.update(front, line, history)["state"], "unavailable")
        self.encoder["history_revision"] = 2
        self.assertEqual(self.update(front, line, history)["state"], "observed")
        self.assertIsNone(pose_at(history, b+1))
        self.assertEqual(pose_at(history, (a+b)//2), (0., .006, 0.))

    def test_large_skew_refused(self):
        self.clock = 1300000000
        result = self.update(self.camera("front"), self.camera("line", 1250000000))
        self.assertIn("skew", result["reason"])
