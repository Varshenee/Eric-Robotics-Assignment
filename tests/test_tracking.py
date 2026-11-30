import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

from perception.geometry import Camera
from perception.robot_geometry import RobotCamera
from perception.tracking import Motion, RoadTracker
from perception.tracking_video import file_timestamp


ROOT = Path(__file__).resolve().parents[1]


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera.load(ROOT / "configs/camera.json")
        self.profile = json.loads((ROOT / "configs/robot_camera.example.json").read_text())

    def test_ground_projection_and_resize(self):
        model = RobotCamera(self.profile, self.camera)
        position, method = model.locate("cone", [580, 420, 700, 520], (720, 1280, 3))
        self.assertEqual(method, "ground_plane")
        np.testing.assert_allclose(position, [0, 6], atol=1e-5)
        resized, _ = model.locate("cone", [290, 210, 350, 260], (360, 640, 3))
        np.testing.assert_allclose(resized, position)
        self.assertEqual(model.locate("barrier", [0, 430, 800, 520], (720, 1280, 3)), (None, None))
        with self.assertRaisesRegex(ValueError, "aspect ratio"):
            model.scale(640, 480)

    def test_stop_sign_uses_mounting_offset(self):
        self.profile["camera_origin_robot_m"] = [0.2, -1.2, 0.5]
        model = RobotCamera(self.profile, self.camera)
        position, method = model.locate("stop sign", [610, 330, 670, 390], (720, 1280, 3))
        self.assertEqual(method, "box_height")
        np.testing.assert_allclose(position, [0.2, 8.5])


class MotionTests(unittest.TestCase):
    def test_irregular_clock_recovers_known_velocity_and_acceleration(self):
        motion = Motion()
        for t in [0, 0.05, 0.11, 0.18, 0.26, 0.32, 0.41, 0.49, 0.57,
                  0.68, 0.78, 0.89, 0.98, 1.09, 1.21, 1.35]:
            position, velocity, acceleration = motion.update(t, [2 * t, 10 - 3 * t + t * t], "ground")
            if t < 1.2:
                self.assertIsNone(acceleration)
        np.testing.assert_allclose(position, [2 * t, 10 - 3 * t + t * t])
        np.testing.assert_allclose(velocity, [2, -3 + 2 * t])
        np.testing.assert_allclose(acceleration, [0, 2], atol=1e-10)
        self.assertEqual(motion.update(1.4, [0, 8], "box_height"), ([0, 8], None, None))
        self.assertEqual(motion.update(2.0, [0, 7], "box_height"), ([0, 7], None, None))

    def test_file_timestamp_fallback_is_monotonic(self):
        self.assertEqual(file_timestamp(84, 0.04, 25), (0.084, "video_timestamp"))
        self.assertEqual(file_timestamp(0, 0.08, 25), (0.12, "fps_fallback"))


def prediction(rows):
    return np.array(rows, dtype=float).reshape(-1, 6), {0: "cone", 1: "barrier"}


class AssociationTests(unittest.TestCase):
    def test_id_survives_detection_gap_and_weak_detection(self):
        mock = Mock()
        mock.side_effect = [
            prediction([[18, 18, 78, 78, 0.9, 0]]), prediction([]),
            prediction([[24, 22, 84, 82, 0.17, 0], [24, 22, 84, 82, 0.9, 1]]),
            prediction([[24, 22, 84, 82, 0.9, 0]]),
        ]
        camera = SimpleNamespace(locate=lambda *_: ([0, 4], "ground_plane"))
        tracker = RoadTracker(mock, camera, 0.25)
        image = np.zeros((110, 110, 3), dtype=np.uint8)
        for x in range(31, 71, 8):
            for y in range(31, 71, 8):
                cv2.rectangle(image, (x, y), (x + 3, y + 3), (255, 255, 255), -1)
        shifted = cv2.warpAffine(image, np.float32([[1, 0, 3], [0, 1, 2]]), (110, 110))
        first = tracker.step(image, 0)[0]
        flow = tracker.step(shifted, 0.05)[0]
        self.assertEqual((flow["id"], flow["source"], flow["velocity_mps"]),
                         (first["id"], "optical_flow", None))
        np.testing.assert_allclose(flow["xyxy"], [21, 20, 81, 80], atol=0.15)
        next_tracks = {item["class"]: item for item in tracker.step(shifted, 0.1)}
        self.assertEqual(next_tracks["cone"]["id"], first["id"])
        self.assertNotEqual(next_tracks["barrier"]["id"], first["id"])
        self.assertNotEqual(tracker.step(shifted, 0.8)[0]["id"], first["id"])


if __name__ == "__main__":
    unittest.main()
