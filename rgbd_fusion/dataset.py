"""Read paired frames and per-image bounding boxes without assuming a sensor."""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass(frozen=True)
class Sample:
    rgb: Path
    depth: Path
    annotation: Path


def _index(directory, extensions):
    files = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in extensions:
            if path.stem in files:
                raise ValueError(f"同名文件有歧义: {files[path.stem]}, {path}")
            files[path.stem] = path
    return files


def load_dataset(config):
    path = Path(config).resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    paths = {}
    for key in ("labels", "rgb-pic", "depth-pic", "label.txt"):
        if not isinstance(config, dict) or not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"{path} 缺少路径 {key}")
        item = (path.parent / Path(config[key]).expanduser()).resolve()
        if not (item.is_file() if key == "label.txt" else item.is_dir()):
            raise FileNotFoundError(f"{key}: {item}")
        paths[key] = item
    names = [line.strip() for line in paths["label.txt"].read_text(encoding="utf-8-sig").splitlines()]
    if not names or not all(names) or len(set(names)) != len(names):
        raise ValueError(f"{paths['label.txt']} 类别名不能为空或重复")
    rgb = _index(paths["rgb-pic"], EXTENSIONS)
    depth = _index(paths["depth-pic"], EXTENSIONS)
    samples = []
    for stem, label in _index(paths["labels"], {".txt"}).items():
        if stem not in rgb or stem not in depth:
            raise FileNotFoundError(f"{label} 缺少同名 {'RGB' if stem not in rgb else 'depth'} 图像")
        samples.append(Sample(rgb[stem], depth[stem], label))
    if not samples:
        raise ValueError(f"{paths['labels']} 中没有标注文件")
    return names, samples, parse_offset(config.get("depth_offset_px", [0, 0]))


def read_pair(rgb_path, depth_path):
    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if rgb is None or depth is None:
        raise ValueError(f"无法读取图像: {rgb_path}, {depth_path}")
    if depth.shape[:2] != rgb.shape[:2]:
        raise ValueError(f"RGB 与深度图尺寸不一致: {rgb_path}, {depth_path}")
    if depth.ndim == 3 and depth.shape[2] == 4:
        depth = depth[:, :, :3]
    if depth.dtype not in (np.uint8, np.uint16) or (depth.ndim == 3 and depth.shape[2] != 3):
        raise ValueError(f"深度图需为 8/16 位单通道或三通道图像: {depth_path}")
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), depth


def read_boxes(path, classes, width, height, box_format="yolo"):
    """Return [class_id, x1, y1, x2, y2] in original pixel coordinates."""
    if box_format not in ("yolo", "xyxy"):
        raise ValueError(f"不支持的标注格式: {box_format}")
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            label, *coords = line.split()
            label = int(label)
            a, b, c, d = map(float, coords)
            if not 0 <= label < classes:
                raise ValueError("类别编号越界")
            if box_format == "yolo":
                a, b, c, d = (a-c/2)*width, (b-d/2)*height, (a+c/2)*width, (b+d/2)*height
            # Allow sub-pixel roundoff at the image border in decimal labels.
            if not (-0.001 <= a < c <= width+0.001 and -0.001 <= b < d <= height+0.001):
                raise ValueError("框越界或宽高无效")
            a, b, c, d = max(0, a), max(0, b), min(width, c), min(height, d)
            if a >= c or b >= d:
                raise ValueError("框在图像外")
        except ValueError as exc:
            raise ValueError(f"{path}:{number} {exc}，应为类别编号和四个坐标 ({box_format})") from exc
        rows.append((label, a, b, c, d))
    return np.asarray(rows, np.float32).reshape(-1, 5)


def parse_offset(value):
    if not (isinstance(value, (list, tuple)) and len(value) == 2
            and all(type(v) in (int, float) and math.isfinite(v) for v in value)):
        raise ValueError("depth_offset_px 应为两个有限数值 [dx, dy]")
    return tuple(map(float, value))
