import itertools
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from rgbd_fusion.export import export_model
from rgbd_fusion.feature_loader import make_targets
from rgbd_fusion.features import prepare
from rgbd_fusion.inference import Predictor, decode
from rgbd_fusion.model import Detector, losses
from rgbd_fusion.scales import Heads, STRIDES


class ScaleTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.rgb = np.full((128, 128, 3), 96, np.uint8)
        self.depth = np.full((128, 128), 2000, np.uint16)
        self.depth[32:96, 32:96] = 800
        self.boxes = np.array([[0, 1, 1, 13, 13], [0, 26, 26, 52, 52], [0, 65, 65, 115, 115]])

    def test_switch_validation_and_defaults(self):
        self.assertEqual(Heads.from_config({}).enabled, ("small", "medium"))
        self.assertEqual(Heads().choose(50, 50, 128), "medium")
        for bad in ({"small": False, "medium": False, "large": False},
                    {"big": True}, {"small": "false"}, {"medium": 1}, None):
            with self.assertRaisesRegex(ValueError, "detection_heads"):
                Heads.from_config({"detection_heads": bad})

    def test_all_combinations(self):
        inputs = prepare(self.rgb, self.depth, 128, (0, 0))
        tensors = [torch.from_numpy(x[None]) for x in inputs]
        for flags in itertools.product((False, True), repeat=3):
            if not any(flags):
                continue
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as tmp:
                heads = Heads.from_config({"detection_heads": dict(zip(STRIDES, flags))})
                targets = make_targets(self.boxes, inputs[1], 1, heads)
                counts = [int((heat == 1).sum()) for heat in targets[:-1:2]]
                self.assertEqual(sum(counts), len(self.boxes))
                self.assertTrue(all(counts))
                model = Detector(1, heads=heads)
                self.assertEqual(tuple(model.heads), heads.enabled)
                output = model(*tensors)
                for name, heat in zip(heads.enabled, output[:-2:2], strict=True):
                    self.assertEqual(heat.shape[-1], 128 // STRIDES[name])
                target_tensors = [torch.from_numpy(x[None]) for x in targets]
                metrics = losses(output, target_tensors, tensors[3], heads)
                self.assertEqual(set(metrics) & set(STRIDES), set(heads.enabled))
                metrics["total"].backward()
                for head in model.heads.values():
                    self.assertGreater(head.box[-1].weight.grad.abs().sum().item(), 0)
                path = Path(tmp) / "model.onnx"
                export_model(model.eval(), inputs, ["A"], (0, 0), path)
                predict = Predictor(path)
                self.assertEqual(asdict(predict.heads), asdict(heads))
                self.assertEqual([o.name for o in predict.session.get_outputs()],
                                 heads.outputs + ["contour", "weights"])
                _, info = predict(self.rgb, self.depth, return_info=True)
                self.assertTrue(info["raw_depth_used"])
                self.assertEqual(info["detection_heads"], list(heads.enabled))
                self.assertEqual(predict(self.rgb), predict(self.rgb, self.depth * 0))

    def test_values_mask_and_pseudocolor(self):
        self.depth[56:64, 56:64] = 0
        _, edges, raw, quality = prepare(self.rgb, self.depth, 128, (0, 0))
        np.testing.assert_allclose(raw[:, 44, 44], [.08, 1])
        np.testing.assert_allclose(raw[:, 2, 2], [.2, 1])
        np.testing.assert_allclose(raw[:, 58, 58], [0, 0])
        self.assertGreater(quality.item(), 0)
        other = self.depth.copy()
        other[other > 0] += 500
        _, same_edges, changed, _ = prepare(self.rgb, other, 128, (0, 0))
        np.testing.assert_equal(edges, same_edges)
        self.assertFalse(np.array_equal(raw, changed))
        pseudo = np.repeat((self.depth // 10).astype(np.uint8)[:, :, None], 3, axis=2)
        _, outlines, values, score = prepare(self.rgb, pseudo, 128, (0, 0))
        self.assertTrue(outlines.any() and score.item() > 0)
        self.assertFalse(values.any())

    def test_cross_scale_nms(self):
        levels = []
        for size in (16, 8):
            logits = np.full((2, size, size), -10., np.float32)
            reg = np.zeros((2, 4, size, size), np.float32)
            logits[:, size//2, size//2] = 8.
            reg[:, 2:, size//2, size//2] = np.log(size / 2)
            levels.append((logits, reg))
        results = decode(levels, ["A", "B"], 128, 128, .5, .45)
        self.assertEqual([d["name"] for d in results], ["A", "B"])
        self.assertEqual(results[0]["xyxy"], [32, 32, 96, 96])
