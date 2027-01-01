"""Evaluate a trained demo detector with the same held-out RGB frames under depth faults."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from demo_data import generate
from rgbd_fusion.dataset import load_dataset, read_boxes, read_pair
from rgbd_fusion.inference import Predictor


def scenarios(depth, rng):
    partial = depth.copy()
    partial[:, :depth.shape[1] // 2] = 0
    return {
        "paired": depth,
        "partial": partial,
        "missing": None,
        "zero": np.zeros_like(depth),
        "flat": np.full_like(depth, 1800),
        "noise": rng.integers(100, 4800, depth.shape, dtype=np.uint16),
        "wrong_size": depth[::2, ::2],
    }


def overlap(a, b):
    a, b = np.asarray(a), np.asarray(b)
    inter = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - inter
    return float(inter / union)


def evaluate(predict, root):
    names, samples, _, _, _ = load_dataset(root / "dataset.json")
    if predict.names != names:
        raise ValueError("请使用演示数据训练的 v3 模型")
    rng = np.random.default_rng(91)
    stats = {}
    for sample in samples:
        rgb, depth = read_pair(sample.rgb, sample.depth)
        truth = read_boxes(sample.annotation, len(names), rgb.shape[1], rgb.shape[0])
        reference = predict(rgb)
        for case, frame in scenarios(depth, rng).items():
            items, info = predict(rgb, frame, return_info=True)
            if case not in ("paired", "partial") and (items != reference or not info["rgb_only"]):
                raise AssertionError(f"{sample.rgb}: {case} 未正确切换为 RGB")
            row = stats.setdefault(case, dict(tp=0, fp=0, fn=0, iou_sum=0.0, depth_sum=0.0))
            row["depth_sum"] += info["depth_weight"]
            remaining = list(truth)
            for item in items:
                candidates = [(overlap(item["xyxy"], box[1:]), i) for i, box in enumerate(remaining)
                              if box[0] == item["class_id"]]
                iou, index = max(candidates, default=(0., -1))
                if iou >= 0.50:
                    row["tp"] += 1
                    row["iou_sum"] += iou
                    remaining.pop(index)
                else:
                    row["fp"] += 1
            row["fn"] += len(remaining)
    for row in stats.values():
        row["mean_depth_weight"] = round(row.pop("depth_sum") / len(samples), 4)
        row["matched_mean_iou"] = round(row.pop("iou_sum") / max(1, row["tp"]), 4)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("runs/demo/model.onnx"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        generate(Path(tmp), count=32, seed=78)
        results = evaluate(Predictor(args.model), Path(tmp))
    report = json.dumps(results, indent=2)
    print(report)
    (args.model.parent / "depth_check.json").write_text(report + "\n", encoding="utf-8")
