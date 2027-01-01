"""Export and compare all output tensors on a real training input."""
import json
from dataclasses import asdict

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .scales import STRIDES


@torch.no_grad()
def export_model(model, sample, names, offset, path):
    inputs = tuple(torch.from_numpy(x[None]) for x in sample)
    keys = ["rgb", "edges", "raw_depth", "quality"]
    temp = path.with_suffix(".tmp.onnx")
    torch.onnx.export(model, inputs, str(temp), opset_version=17, dynamo=False,
                      input_names=keys, output_names=model.scales.outputs + ["contour", "weights"])
    graph = onnx.load(temp)
    onnx.helper.set_model_props(graph, {
        "classes": json.dumps(names, ensure_ascii=False),
        "depth_offset_px": json.dumps(offset),
        "detection_heads": json.dumps(asdict(model.scales)),
        "strides": json.dumps({k: STRIDES[k] for k in model.scales.enabled}),
        "preprocessing": "rgbd_fusion_v3",
        "fusion": json.dumps(asdict(model.attention.config)),
    })
    onnx.checker.check_model(graph)
    onnx.save(graph, temp)
    session = ort.InferenceSession(str(temp), providers=["CPUExecutionProvider"])
    error = 0.0
    rgb, edges, raw, quality = inputs
    # Check both real input and forced fallback even if training data has no missing frames.
    for case in (inputs, (rgb, torch.zeros_like(edges), torch.zeros_like(raw), torch.zeros_like(quality))):
        expected = [x.numpy() for x in model(*case)]
        actual = session.run(None, {key: x.numpy() for key, x in zip(keys, case, strict=True)})
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4, equal_nan=False)
            error = max(error, float(np.max(np.abs(a - b))))
    np.testing.assert_equal(actual[-1], [[1.0, 0.0]])
    temp.replace(path)
    print(f"已导出 {path} | ONNX Runtime 与 PyTorch 最大绝对误差 {error:.3g}")
