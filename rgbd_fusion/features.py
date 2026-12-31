"""Shared RGB-D preprocessing. Offsets are measured in original pixels."""
import cv2
import numpy as np


def align_depth(depth, offset):
    """Sample depth at (x + dx, y + dy) for output pixel (x, y).

    Normalize interpolation by valid support so holes do not create a dark rim.
    """
    h, w = depth.shape[:2]
    dx, dy = offset
    if abs(dx) >= w or abs(dy) >= h:
        raise ValueError(f"depth_offset_px={offset} 超出图像范围 {w}x{h}")
    valid = np.ones((h, w), np.float32)
    if depth.ndim == 2 and depth.dtype == np.uint16:
        valid[depth == 0] = 0  # missing range measurements
    src = depth.astype(np.float32)
    if not dx and not dy:
        return src, valid > 0
    transform = np.float32([[1, 0, -dx], [0, 1, -dy]])
    support = cv2.warpAffine(valid, transform, (w, h), flags=cv2.INTER_LINEAR)
    moved = cv2.warpAffine(src, transform, (w, h), flags=cv2.INTER_LINEAR)
    scale = np.maximum(support, 1e-6)
    moved /= scale if depth.ndim == 2 else scale[:, :, None]
    return moved, support >= 0.999


def depth_edges(depth, offset):
    aligned, valid = align_depth(depth, offset)
    # Maximum channel difference preserves transitions between equal-luminance hues.
    jump = np.zeros(valid.shape, np.float32)
    for axis in (0, 1):
        diff = np.abs(np.diff(aligned, axis=axis))
        if diff.ndim == 3:
            diff = diff.max(axis=2)
        left, right = (slice(None, -1), slice(1, None))
        a = (left, slice(None)) if axis == 0 else (slice(None), left)
        b = (right, slice(None)) if axis == 0 else (slice(None), right)
        diff *= valid[a] & valid[b]
        np.maximum(jump[a], diff, out=jump[a])
        np.maximum(jump[b], diff, out=jump[b])
    # Robust noise floor, with a minimum jump of 20 mm or 12 color levels.
    floor = 20 if depth.dtype == np.uint16 else 12
    threshold = max(floor, 4 * float(np.median(jump[valid]))) if valid.any() else floor
    return (jump >= threshold).astype(np.float32)


def prepare(rgb, depth, size, offset):
    """Resize to a fixed square. Boxes are scaled independently on both axes."""
    edges = depth_edges(depth, offset)
    # Keep thin contours when reducing high-resolution frames.
    edge = cv2.resize(edges, (size, size), interpolation=cv2.INTER_AREA)
    color = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(color.transpose(2, 0, 1), np.float32) / 255, (edge[None] > 0).astype(np.float32)
