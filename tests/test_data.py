import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from rgbd_fusion.dataset import load_dataset, parse_offset, read_boxes, read_pair
from rgbd_fusion.features import align_depth, depth_edges


class DataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ["labels", "rgb-pic", "depth-pic"]:
            (self.root / name).mkdir()
        (self.root / "label.txt").write_text("杯子\n球\n", encoding="utf-8")
        self.path = self.root / "labels/a.txt"
        self.path.write_text("0 0.25 0.5 0.5 1\n1 0.75 0.5 0.5 1\n")
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps({k: k for k in ("labels", "rgb-pic", "depth-pic", "label.txt")}))
        cv2.imwrite(str(self.root / "rgb-pic/a.jpg"), np.zeros((10, 20, 3), np.uint8))
        cv2.imwrite(str(self.root / "depth-pic/a.png"), np.ones((10, 20), np.uint16))

    def test_multibox(self):
        names, samples, offset, _, _ = load_dataset(self.config)
        self.assertEqual((names, offset), (["杯子", "球"], (0, 0)))
        self.assertEqual(read_pair(samples[0].rgb, samples[0].depth)[1].dtype, np.uint16)
        boxes = read_boxes(samples[0].annotation, 2, 20, 10)
        np.testing.assert_allclose(boxes, [[0, 0, 0, 10, 10], [1, 10, 0, 20, 10]])
        self.path.write_text("1 10 0 20 10")
        np.testing.assert_allclose(read_boxes(self.path, 2, 20, 10, "xyxy"), boxes[1:])
        self.path.write_text("")
        self.assertEqual(read_boxes(self.path, 2, 20, 10).shape, (0, 5))

    def test_invalid_samples(self):
        for row in ("2 .5 .5 .1 .1", "0 .9 .5 1 1", "0 nan .2 .1 .1", "1 2 3"):
            self.path.write_text(row)
            with self.assertRaisesRegex(ValueError, "a.txt:1"):
                read_boxes(self.path, 2, 20, 10)
        (self.root / "depth-pic/a.png").unlink()
        self.assertIsNone(load_dataset(self.config)[1][0].depth)
        (self.root / "rgb-pic/a.jpg").unlink()
        with self.assertRaises(FileNotFoundError):
            load_dataset(self.config)

    def test_alignment(self):
        depth = np.full((24, 30), 1800, np.uint16)
        depth[3:9, 12:18] = 900
        moved, valid = align_depth(depth, (6, -3))
        self.assertTrue((moved[6:12, 6:12] == 900).all())
        self.assertFalse(valid[:3].any() or valid[:, -6:].any())
        edges = depth_edges(depth, (6, -3))
        self.assertTrue(edges[6, 8])
        self.assertFalse(edges[:4].any() or edges[:, -7:].any())
        ramp = np.tile(np.arange(10, dtype=np.uint8), (6, 1))
        self.assertAlmostEqual(align_depth(ramp, (-1.5, 0))[0][2, 5], 3.5)
        for value in ([1], ["2", 0], [True, 1], None, [0, float("inf")]):
            with self.assertRaises(ValueError):
                parse_offset(value)

    def test_holes_and_color(self):
        depth = np.full((20, 20), 1200, np.uint16)
        depth[8:12, 8:12] = 0
        self.assertFalse(depth_edges(depth, (0.5, -1.5)).any())
        color = np.zeros((20, 20, 3), np.uint8)
        color[:, :10, 0] = 255
        color[:, 10:, 2] = 97
        self.assertEqual(int(depth_edges(color, (0, 0)).sum()), 40)
