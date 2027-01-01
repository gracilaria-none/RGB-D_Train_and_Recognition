"""Read paired frames and per-image bounding boxes without assuming a sensor."""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .fusion import Fusion
from .scales import Heads

EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass(frozen=True)
class Sample:
    rgb: Path
    depth: Path | None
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
    if not isinstance(config, dict):
        raise ValueError("配置必须为 JSON 对象")
    for key in ("labels", "rgb-pic", "depth-pic", "label.txt"):
        if key == "depth-pic" and config.get(key) in (None, ""):
            continue
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"{path} 缺少路径 {key}")
        item = (path.parent / Path(config[key]).expanduser()).resolve()
        if key == "depth-pic" and not item.exists():
            continue
        if not (item.is_file() if key == "label.txt" else item.is_dir()):
            raise FileNotFoundError(f"{key}: {item}")
        paths[key] = item
    names = [line.strip() for line in paths["label.txt"].read_text(encoding="utf-8-sig").splitlines()]
    if not names or not all(names) or len(set(names)) != len(names):
        raise ValueError(f"{paths['label.txt']} 类别名不能为空或重复")
    rgb = _index(paths["rgb-pic"], EXTENSIONS)
    depth = _index(paths["depth-pic"], EXTENSIONS) if "depth-pic" in paths else {}
    samples = []
    for stem, label in _index(paths["labels"], {".txt"}).items():
        if stem not in rgb:
            raise FileNotFoundError(f"{label} 缺少同名 RGB 图像")
        samples.append(Sample(rgb[stem], depth.get(stem), label))
    if not samples:
        raise ValueError(f"{paths['labels']} 中没有标注文件")
    offset = parse_offset(config.get("depth_offset_px", [0, 0]))
    return names, samples, offset, Fusion.from_config(config), Heads.from_config(config)


def read_pair(rgb_path, depth_path=None):
    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if rgb is None:
        raise ValueError(f"无法读取 RGB 图像: {rgb_path}")
    depth = None
    if depth_path is not None and Path(depth_path).is_file():
        try:
            depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        except cv2.error:
            # A corrupt depth file must not prevent RGB detection.
            depth = None
    if depth is not None and depth.ndim == 3 and depth.shape[2] == 4:
        depth = depth[:, :, :3]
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
