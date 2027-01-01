"""ONNX Runtime inference, without importing PyTorch or training code."""
import json

import cv2
import numpy as np
import onnxruntime as ort

from .dataset import parse_offset
from .features import prepare
from .fusion import Fusion
from .scales import Heads


def decode(levels, names, width, height, threshold, iou):
    """Map all levels to RGB pixels before a single NMS pass per class."""
    results = []
    for label, name in enumerate(names):
        candidates, confidences = [], []
        for heat, regression in levels:
            rows, cols = heat.shape[-2:]
            boxes = regression.reshape(len(names), 4, rows, cols)
            logits = heat[label]
            scores = 1 / (1 + np.exp(-np.clip(logits, -60, 60)))
            peaks = scores == cv2.dilate(scores, np.ones((3, 3), np.uint8))
            ys, xs = np.where(peaks & (scores >= threshold))
            for index in np.argsort(-scores[ys, xs])[:500]:
                x, y = xs[index], ys[index]
                dx, dy, log_w, log_h = boxes[label, :, y, x]
                cx, cy = (x + dx) * width / cols, (y + dy) * height / rows
                w, h = np.exp(np.clip([log_w, log_h], -6, 8)) * [width/cols, height/rows]
                left, top = max(0., cx - w/2), max(0., cy - h/2)
                right, bottom = min(width, cx + w/2), min(height, cy + h/2)
                if right > left and bottom > top:
                    candidates.append([float(left), float(top), float(right-left), float(bottom-top)])
                    confidences.append(float(scores[y, x]))
        if candidates:
            kept = cv2.dnn.NMSBoxes(candidates, confidences, 0., iou)
            for idx in np.asarray(kept).flatten():
                x, y, w, h = candidates[idx]
                results.append(dict(class_id=label, name=name, confidence=confidences[idx],
                                    xyxy=[round(v, 2) for v in (x, y, x+w, y+h)]))
    return sorted(results, key=lambda obj: -obj["confidence"])


class Predictor:
    """Load once, then call with RGB uint8 and raw depth arrays for each frame."""
    def __init__(self, model):
        self.session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        if meta.get("preprocessing") != "rgbd_fusion_v3":
            raise ValueError("请使用 v3 导出的模型，v1 和 v2 模型需要对应版本的识别程序")
        self.heads = Heads.from_config({"detection_heads": json.loads(meta["detection_heads"])})
        self.fusion = Fusion.from_config(json.loads(meta["fusion"]))
        self.names = json.loads(meta["classes"])
        self.offset = parse_offset(json.loads(meta["depth_offset_px"]))
        self.size = self.session.get_inputs()[0].shape[-1]

    def __call__(self, rgb, depth=None, threshold=0.3, iou=0.45, *, return_info=False):
        if not (0 <= threshold <= 1 and 0 <= iou <= 1):
            raise ValueError("置信度和 IoU 阈值必须在 [0, 1] 内")
        color, edge, raw, quality = prepare(rgb, depth, self.size, self.offset)
        *predictions, weights = self.session.run(
            self.heads.outputs + ["weights"],
            {"rgb": color[None], "edges": edge[None], "raw_depth": raw[None], "quality": quality[None]})
        levels = [(heat[0], boxes[0]) for heat, boxes in zip(
            predictions[::2], predictions[1::2], strict=True)]
        results = decode(levels, self.names, rgb.shape[1], rgb.shape[0], threshold, iou)
        if not return_info:
            return results
        info = dict(detection_heads=list(self.heads.enabled), raw_depth_used=bool(raw[1].any() and weights[0, 1] > 0),
                    depth_quality=float(quality[0]), rgb_weight=float(weights[0, 0]),
                    depth_weight=float(weights[0, 1]), rgb_only=bool(weights[0, 1] == 0))
        return results, info
