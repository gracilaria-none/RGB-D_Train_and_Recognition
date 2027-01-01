"""Generate deterministic paired images with a known depth displacement."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from rgbd_fusion.fusion import Fusion
from rgbd_fusion.scales import Heads


def generate(root, count=64, seed=11):
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"请使用空目录，避免覆盖已有数据: {root}")
    for folder in ("rgb-pic", "depth-pic", "labels", "example"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    config = {k: k for k in ("labels", "rgb-pic", "depth-pic", "label.txt")}
    dx, dy = 6, -3
    config["depth_offset_px"] = [dx, dy]
    config.update(asdict(Fusion()))
    config["detection_heads"] = asdict(Heads())
    (root / "dataset.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (root / "label.txt").write_text("红方块\n蓝圆形\n", encoding="utf-8")
    rng = np.random.default_rng(seed)
    width, height = 256, 192
    for i in range(count+1):
        rgb = rng.integers(28, 48, size=(height, width, 3), dtype=np.uint8)
        depth = np.full((height, width), 1800, np.uint16)
        lines = []
        for side in (0, 1):
            category = (i+side) % 2
            # Vary size independently of class. Exercise all three pyramid levels.
            lo, hi = [(10, 14), (19, 28), (34, 44)][(i + side) % 3]
            r = int(rng.integers(lo, hi))
            x = int(rng.integers(r+8, 128-r-8)) + side*128
            y = int(rng.integers(r+8, height-r-8))
            if i == count:
                x, y, r = [(60, 65, 12), (181, 125, 38)][side]
            if category == 0:
                cv2.rectangle(rgb, (x-r, y-r), (x+r, y+r), (45, 65, 222), -1)
                cv2.rectangle(depth, (x+dx-r, y+dy-r), (x+dx+r, y+dy+r), 1030, -1)
            else:
                cv2.circle(rgb, (x, y), r, (225, 128, 32), -1)
                cv2.circle(depth, (x+dx, y+dy), r, 870, -1)
            lines.append(f"{category} {(x+.5)/width} {(y+.5)/height} {(2*r+1)/width} {(2*r+1)/height}")
        if i == count:
            rgb_file = root / "example/rgb.png"
            depth_file = root / "example/depth.png"
            annotation = root / "example/expected.txt"
        else:
            rgb_file = root / f"rgb-pic/{i:04}.png"
            depth_file = root / f"depth-pic/{i:04}.png"
            annotation = root / f"labels/{i:04}.txt"
        if not cv2.imwrite(str(rgb_file), rgb) or not cv2.imwrite(str(depth_file), depth):
            raise OSError("图像写入失败")
        annotation.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(root / "dataset.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/demo"))
    generate(parser.parse_args().output)
