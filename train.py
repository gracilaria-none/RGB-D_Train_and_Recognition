"""Train the detector and export the final epoch as a self-describing ONNX model."""
import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
from matplotlib.figure import Figure
from torch.utils.data import DataLoader
from tqdm import tqdm

from rgbd_fusion.dataset import load_dataset
from rgbd_fusion.feature_loader import FeatureLoader
from rgbd_fusion.model import Detector, losses


def plot_history(history, path):
    fig = Figure(figsize=(10, 6), layout="constrained")
    axes = fig.subplots(3, 3).flat
    for ax, key in zip(axes, history[0]):
        ax.plot(range(1, len(history)+1), [row[key] for row in history], marker=".")
        ax.set(xlabel="Epoch", title=key)
        ax.grid(alpha=0.25)
    for ax in fig.axes[len(history[0]):]:
        ax.set_visible(False)
    fig.savefig(path, dpi=125)


def train(args):
    from rgbd_fusion.export import export_model

    if args.epochs < 1 or args.batch < 1 or args.size < 32 or args.size % 16 or args.lr <= 0:
        raise ValueError("epochs、batch 和 lr 须为正，size 须为至少 32 的 16 的倍数")
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cv2.setNumThreads(1)
    names, samples, offset, fusion, heads = load_dataset(args.config)
    data = FeatureLoader(samples, len(names), args.size, offset, args.box_format, heads, augment=True)
    loader = DataLoader(data, batch_size=args.batch, shuffle=True, num_workers=args.workers)
    device = torch.device(args.device)
    model = Detector(len(names), fusion, heads).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.05)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    print(f"{device} | {len(data)} 张 | {len(names)} 类 | 实测偏差 {offset} px | 输出 {output}")
    print(f"启用检测头 {heads.enabled}")
    missing = sum(sample.depth is None for sample in samples)
    print(f"基础权重 {fusion} | 缺少深度文件 {missing}/{len(data)} 张")
    history = []
    with (output / "loss.csv").open("w", encoding="utf-8", newline="") as log:
        for epoch in range(1, args.epochs+1):
            model.train()
            sums = {}
            objects = 0
            depth_sum = 0.0
            progress = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", unit="batch")
            for batch in progress:
                rgb, edges, raw, quality, *targets = (v.to(device) for v in batch)
                objects += sum(int(heat.eq(1).sum()) for heat in targets[:-1:2])
                optimizer.zero_grad(set_to_none=True)
                outputs = model(rgb, edges, raw, quality)
                depth_sum += outputs[-1][:, 1].detach().sum().item()
                metrics = losses(outputs, targets, quality, heads)
                if not torch.isfinite(metrics["total"]):
                    raise RuntimeError("训练损失不是有限值，请检查数据和学习率")
                metrics["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
                values = {k: v.detach().item() for k, v in metrics.items()}
                for key, value in values.items():
                    sums[key] = sums.get(key, 0) + value * len(rgb)
                progress.set_postfix({k: f"{v:.3f}" for k, v in values.items()})
            if not objects:
                raise ValueError("所有标注均为空，无法训练检测器")
            schedule.step()
            row = {k: v / len(data) for k, v in sums.items()}
            history.append(row)
            if epoch == 1:
                writer = csv.DictWriter(log, fieldnames=["epoch", *row])
                writer.writeheader()
            writer.writerow({"epoch": epoch, **row})
            log.flush()
            depth_mean = depth_sum / len(data)
            print(f"Epoch {epoch}/{args.epochs} | RGB={1-depth_mean:.3f} Depth={depth_mean:.3f} | " + " ".join(f"{k}={v:.4f}" for k, v in row.items()), flush=True)
            torch.save(dict(weights=model.state_dict(), names=names, size=args.size,
                            depth_offset_px=offset, fusion=asdict(fusion),
                            detection_heads=asdict(heads), epoch=epoch), output / "last.pt")
    plot_history(history, output / "loss.png")
    data.augment = False
    sample = data[0]
    export_model(model.cpu().eval(), sample[:4], names, offset, output / "model.onnx")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/dataset.json"))
    parser.add_argument("--box-format", choices=["yolo", "xyxy"], default="yolo")
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("runs/train"))
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
