"""Generate dense targets from every object in each labeled frame."""
import numpy as np
import torch
from torch.utils.data import Dataset

from .dataset import read_boxes, read_pair
from .features import prepare
from .scales import Heads, STRIDES


def make_targets(boxes, edges, classes, heads=Heads()):
    size = edges.shape[-1]
    targets = {}
    for name in heads.enabled:
        side = size // STRIDES[name]
        targets[name] = (np.zeros((classes, side, side), np.float32),
                         np.zeros((classes, 4, side, side), np.float32))
    boundary = np.zeros_like(edges)
    for label, x1, y1, x2, y2 in boxes:
        label = int(label)
        # Only edges inside annotated regions are positive contour supervision.
        roi = np.s_[:, int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))]
        boundary[roi] = edges[roi]
        name = heads.choose(x2-x1, y2-y1, size)
        stride = STRIDES[name]
        heat, coords = targets[name]
        side = heat.shape[-1]
        cx, cy = (x1+x2)/(2*stride), (y1+y2)/(2*stride)
        width, height = (x2-x1)/stride, (y2-y1)/stride
        ix, iy = min(int(cx), side-1), min(int(cy), side-1)
        if heat[label, iy, ix] == 1:
            raise ValueError(f"{name} 头有两个同类中心落在同一网格，请增大 --size 或检查标注")
        sigma = max(0.6, min(width, height) / 6)
        radius = int(np.ceil(3 * sigma))
        left, top = max(0, ix-radius), max(0, iy-radius)
        right, bottom = min(side, ix+radius+1), min(side, iy+radius+1)
        y, x = np.ogrid[top:bottom, left:right]
        gaussian = np.exp(-((x-ix)**2 + (y-iy)**2) / (2*sigma**2))
        patch = heat[label, top:bottom, left:right]
        np.maximum(patch, gaussian, out=patch)
        coords[label, :, iy, ix] = (cx-ix, cy-iy, np.log(width), np.log(height))
    # Contour guidance is shared at stride 4 regardless of detector switches.
    boundary = boundary.reshape(1, size//4, 4, size//4, 4).max(axis=(2, 4))
    return (*[item for pair in targets.values() for item in pair], boundary)


def degrade_depth(depth):
    """Mix RGB-only frames and partial sensor failures into training batches."""
    draw = torch.rand(()).item()
    if depth is None or draw < 0.30:
        return None
    if draw < 0.50:
        depth = depth.copy()
        width = depth.shape[1]
        span = max(1, int(width * (0.2 + 0.4 * torch.rand(()).item())))
        start = torch.randint(width - span + 1, ()).item()
        # A constant patch works for gray/pseudocolor too, where zero may be valid.
        depth[:, start:start+span] = 0
    return depth


class FeatureLoader(Dataset):
    def __init__(self, samples, classes, size, offset, box_format, heads=Heads(), augment=False):
        self.samples = samples
        self.classes = classes
        self.size = size
        self.offset = offset
        self.box_format = box_format
        self.heads = heads
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        rgb, depth = read_pair(sample.rgb, sample.depth)
        height, width = rgb.shape[:2]
        boxes = read_boxes(sample.annotation, self.classes, width, height, self.box_format)
        boxes[:, 1::2] *= self.size / width
        boxes[:, 2::2] *= self.size / height
        try:
            if self.augment:
                depth = degrade_depth(depth)
            color, edges, raw, quality = prepare(rgb, depth, self.size, self.offset)
            return color, edges, raw, quality, *make_targets(boxes, edges, self.classes, self.heads)
        except ValueError as exc:
            raise ValueError(f"{sample.annotation}: {exc}") from exc
