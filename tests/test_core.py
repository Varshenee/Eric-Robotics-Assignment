import tempfile
import unittest
from pathlib import Path

from perception.dataset import build_dataset, Sample, CLASSES, SPLITS, yolo_box
from perception.geometry import Camera, focal_pixels


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(800, 720, 8, {"cone": 0.75})

    def test_calibration_and_uniform_resize(self):
        self.assertAlmostEqual(focal_pixels(0.75, 1.5, 400), 800)
        self.assertAlmostEqual(self.camera.depth_m("cone", (20, 100, 60, 500), 720), 1.5)
        self.assertAlmostEqual(self.camera.depth_m("cone", (10, 50, 30, 250), 360), 1.5)

    def test_unusable_boxes_have_no_depth(self):
        for box in ((0, 1, 60, 80), (0, 60, 60, 719), (0, 50, 60, 52),
                    (0, 100, 60, 90), (0, float("nan"), 60, 80)):
            with self.subTest(box=box):
                self.assertIsNone(self.camera.depth_m("cone", box, 720))
        self.assertIsNone(self.camera.depth_m("unknown", (10, 50, 80, 110), 720))


class DatasetTests(unittest.TestCase):
    def test_box_conversion_clips_to_frame(self):
        self.assertEqual(yolo_box(("cone", -3, 10, 20, 30), 100, 100),
                         (0, 0.1, 0.2, 0.2, 0.2))
        with self.assertRaises(ValueError):
            yolo_box(("cone", 10, 15, 5, 17), 100, 100)

    def test_build_checks_capture_groups_and_does_not_leave_partial_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first, second = root / "first.jpg", root / "second.jpg"
            first.write_bytes(b"first")
            second.write_bytes(b"second")
            samples = [
                Sample("bdd100k", first, "same-sequence", "train", 10, 10, ()),
                Sample("bdd100k", second, "same-sequence", "test", 10, 10, ()),
            ]
            with self.assertRaisesRegex(ValueError, "Capture group"):
                build_dataset(samples, root / "dataset")
            self.assertFalse((root / "dataset").exists())

    def test_build_writes_all_split_labels_and_records_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            samples = []
            for split in SPLITS:
                image = root / f"{split}.jpg"
                image.write_bytes(split.encode())
                boxes = tuple((name, 1, 2, 11, 12) for name in CLASSES)
                samples.append(Sample("bdd100k", image, split, split, 20, 20, boxes + boxes[:1]))
            output = root / "dataset"
            report = build_dataset(samples, output)
            self.assertTrue((output / "dataset.yaml").is_file())
            self.assertEqual(report["boxes"]["test"]["barrier"], 1)
            for split in SPLITS:
                label = next((output / "labels" / split).iterdir())
                self.assertEqual([line.split()[0] for line in label.read_text().splitlines()],
                                 ["0", "1", "2"])


if __name__ == "__main__":
    unittest.main()
