"""Generate dense targets from every object in each labeled frame."""
import numpy as np
import torch
from torch.utils.data import Dataset

from .dataset import read_boxes, read_pair
from .features import prepare

STRIDE = 4


def make_targets(boxes, edges, classes):
    size = edges.shape[-1]
    side = size // STRIDE
    heat = np.zeros((classes, side, side), np.float32)
    coords = np.zeros((classes, 4, side, side), np.float32)
    boundary = np.zeros_like(edges)
    for label, x1, y1, x2, y2 in boxes:
        label = int(label)
        # Only edges inside annotated regions are positive contour supervision.
        roi = np.s_[:, int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))]
        boundary[roi] = edges[roi]
        cx, cy = (x1+x2)/(2*STRIDE), (y1+y2)/(2*STRIDE)
        width, height = (x2-x1)/STRIDE, (y2-y1)/STRIDE
        ix, iy = min(int(cx), side-1), min(int(cy), side-1)
        if heat[label, iy, ix] == 1:
            raise ValueError("两个同类中心落在同一网格，请增大 --size 或检查重复标注")
        sigma = max(0.6, min(width, height) / 6)
        radius = int(np.ceil(3 * sigma))
        left, top = max(0, ix-radius), max(0, iy-radius)
        right, bottom = min(side, ix+radius+1), min(side, iy+radius+1)
        y, x = np.ogrid[top:bottom, left:right]
        gaussian = np.exp(-((x-ix)**2 + (y-iy)**2) / (2*sigma**2))
        patch = heat[label, top:bottom, left:right]
        np.maximum(patch, gaussian, out=patch)
        coords[label, :, iy, ix] = (cx-ix, cy-iy, np.log(width), np.log(height))
    boundary = boundary.reshape(1, side, STRIDE, side, STRIDE).max(axis=(2, 4))
    return heat, coords, boundary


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
    def __init__(self, samples, classes, size, offset, box_format, augment=False):
        self.samples = samples
        self.classes = classes
        self.size = size
        self.offset = offset
        self.box_format = box_format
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
            color, edges, quality = prepare(rgb, depth, self.size, self.offset)
            return color, edges, quality, *make_targets(boxes, edges, self.classes)
        except ValueError as exc:
            raise ValueError(f"{sample.annotation}: {exc}") from exc
