"""Export and compare all output tensors on a real training input."""
import json

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .feature_loader import STRIDE


@torch.no_grad()
def export_model(model, sample, names, offset, path):
    inputs = tuple(torch.from_numpy(x[None]) for x in sample)
    expected = [x.numpy() for x in model(*inputs)]
    temp = path.with_suffix(".tmp.onnx")
    torch.onnx.export(model, inputs, str(temp), opset_version=17, dynamo=False,
                      input_names=["rgb", "edges"], output_names=["heat", "boxes", "contour"])
    graph = onnx.load(temp)
    onnx.helper.set_model_props(graph, {
        "classes": json.dumps(names, ensure_ascii=False),
        "depth_offset_px": json.dumps(offset),
        "stride": str(STRIDE),
        "preprocessing": "rgbd_fusion_v1",
    })
    onnx.checker.check_model(graph)
    onnx.save(graph, temp)
    session = ort.InferenceSession(str(temp), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"rgb": sample[0][None], "edges": sample[1][None]})
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4, equal_nan=False)
    error = max(float(np.max(np.abs(a - b))) for a, b in zip(actual, expected))
    temp.replace(path)
    print(f"已导出 {path} | ONNX Runtime 与 PyTorch 最大绝对误差 {error:.3g}")
