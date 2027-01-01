import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from demo_data import generate
from rgbd_fusion.dataset import read_pair, load_dataset
from rgbd_fusion.export import export_model
from rgbd_fusion.features import prepare
from rgbd_fusion.feature_loader import FeatureLoader
from rgbd_fusion.fusion import Fusion
from rgbd_fusion.inference import Predictor
from rgbd_fusion.model import Detector, losses


class FusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        generate(cls.root, 2)
        cls.rgb, cls.depth = read_pair(cls.root / "example/rgb.png", cls.root / "example/depth.png")
        cls.names, cls.samples, cls.offset, _, _ = load_dataset(cls.root / "dataset.json")
        cls.sample = prepare(cls.rgb, cls.depth, 64, cls.offset)

    def predictor(self, cfg):
        path = self.root / "test.onnx"
        export_model(Detector(2, cfg).eval(), self.sample, self.names, self.offset, path)
        return Predictor(path)

    def test_reject_bad_config(self):
        for values in [(0, 0, True), (-1, 1, True), (0.2, np.nan, True), (1, 2, "false")]:
            with self.assertRaises(ValueError):
                Fusion(*values)

    def test_dynamic_quality_and_bad_frames(self):
        predict = self.predictor(Fusion())
        rgb, depth = self.rgb, self.depth
        reference, fallback = predict(rgb, return_info=True)
        self.assertEqual((fallback["rgb_weight"], fallback["depth_weight"]), (1., 0.))
        rng = np.random.default_rng(8)
        corrupt = self.root / "bad.png"
        corrupt.write_bytes(b"corrupt")
        for bad in (np.zeros_like(depth), np.full_like(depth, 900), depth[:32],
                    rng.integers(1, 5000, size=depth.shape, dtype=np.uint16),
                    read_pair(self.samples[0].rgb, corrupt)[1], depth.astype(np.float32)):
            self.assertEqual(predict(rgb, bad, return_info=True), (reference, fallback))
        partial = depth.copy()
        partial[:, :128] = 0
        _, clean = predict(rgb, depth, return_info=True)
        _, degraded = predict(rgb, partial, return_info=True)
        self.assertGreater(degraded["depth_weight"], 0)
        self.assertLess(degraded["depth_weight"], clean["depth_weight"])
        self.assertAlmostEqual(clean["rgb_weight"] + clean["depth_weight"], 1.0, places=6)
        self.assertEqual(predict(rgb, depth, return_info=True)[1], clean)

    def test_fixed_priors_and_override(self):
        predict = self.predictor(Fusion(3, 1, False))
        self.assertEqual(predict(self.rgb, self.depth, return_info=True)[1]["depth_weight"], 0.25)
        self.assertTrue(predict(self.rgb, return_info=True)[1]["rgb_only"])

    def test_rgb_training_without_depth_folder(self):
        config = json.loads((self.root / "dataset.json").read_text())
        del config["depth-pic"]
        path = self.root / "rgb_only.json"
        path.write_text(json.dumps(config))
        names, samples, offset, fusion, heads = load_dataset(path)
        data = FeatureLoader(samples, len(names), 64, offset, "yolo", heads, augment=True)
        rgb, edge, raw, quality, *targets = [torch.from_numpy(x[None]) for x in data[0]]
        self.assertEqual(quality.item(), 0)
        model = Detector(len(names), fusion)
        out = model(rgb, edge, raw, quality)
        metrics = losses(out, targets, quality)
        self.assertEqual(metrics["contour"].item(), 0)
        metrics["total"].backward()
        self.assertGreater(model.rgb[0][0].weight.grad.abs().sum().item(), 0)

    def test_no_depth_leak(self):
        rgb, edges, raw, _ = [torch.from_numpy(x[None]) for x in self.sample]
        for cfg in (Fusion(), Fusion(0, 1, False)):
            model = Detector(2, cfg).eval()
            quality = torch.zeros((1, 1))
            reference = model(rgb, torch.zeros_like(edges), torch.zeros_like(raw), quality)
            noisy = model(rgb, torch.rand_like(edges), torch.rand_like(raw), quality)
            for idx in (*range(len(reference)-2), -1):
                torch.testing.assert_close(reference[idx], noisy[idx], rtol=0, atol=0)
