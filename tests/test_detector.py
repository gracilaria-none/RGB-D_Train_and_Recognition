import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from demo_data import generate
from rgbd_fusion.dataset import load_dataset
from rgbd_fusion.export import export_model
from rgbd_fusion.feature_loader import FeatureLoader, make_targets
from rgbd_fusion.inference import Predictor, decode
from rgbd_fusion.model import Detector, losses
from rgbd_fusion.scales import Heads


class DetectorTests(unittest.TestCase):
    def test_targets_and_decode(self):
        edges = np.ones((1, 64, 64), np.float32)
        boxes = np.array([[0, 4, 8, 19, 21], [0, 34, 20, 50, 44], [1, 34, 20, 50, 44]])
        heat, coords, boundary = make_targets(boxes, edges, 2, Heads(True, False, False))
        self.assertEqual(int((heat == 1).sum()), 3)
        self.assertEqual(boundary[0, 0, 0], 0)
        self.assertEqual(boundary[0, 3, 3], 1)
        objects = decode([(np.where(heat == 1, 9., -9.), coords)], ["A", "B"], 64, 64, .5, .45)
        self.assertEqual(len(objects), 3)
        for obj, box in zip(objects, boxes, strict=True):
            self.assertEqual(obj["class_id"], box[0])
            np.testing.assert_allclose(obj["xyxy"], box[1:], atol=.01)
        with self.assertRaisesRegex(ValueError, "同类中心"):
            make_targets(np.repeat(boxes[:1], 2, axis=0), edges, 2)

    def test_model_and_offset_roundtrip(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            generate(root, 2)
            names, samples, offset, fusion, heads = load_dataset(root / "dataset.json")
            data = FeatureLoader(samples, 2, 64, offset, "yolo", heads)
            sample = data[0]
            tensors = [torch.from_numpy(x[None]) for x in sample]
            model = Detector(2, fusion, heads)
            outputs = model(*tensors[:4])
            result = losses(outputs, tensors[4:], tensors[3], heads)
            self.assertTrue(all(torch.isfinite(v) for v in result.values()))
            result["total"].backward()
            for branch in (model.depth, model.raw_depth, model.rgb):
                self.assertGreater(float(branch[0][0].weight.grad.abs().sum()), 0)
            self.assertGreater(float(model.attention.gate[-1].weight.grad.abs().sum()), 0)
            model.eval()
            path = root / "demo.onnx"
            export_model(model, sample[:4], names, offset, path)
            predictor = Predictor(path)
            self.assertEqual(predictor.offset, (6, -3))
            self.assertEqual(predictor.names, names)
            self.assertEqual(predictor.size, 64)
            self.assertEqual(predictor.fusion, fusion)
