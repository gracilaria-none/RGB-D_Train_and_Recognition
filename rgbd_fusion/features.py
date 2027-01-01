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


def measure_depth(aligned, valid, dtype):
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
    # Score both missing measurements and unusually dense discontinuities.
    # Measure clutter before adaptive thresholding: noise can raise its own threshold.
    floor = 20 if dtype == np.uint16 else 12
    coverage = float(valid.mean())
    if coverage < 0.10:
        return np.zeros_like(jump), 0.0
    observed = jump[valid]
    clutter = float(np.mean(observed >= floor))
    threshold = max(floor, 4 * float(np.median(observed)))
    edges = (jump >= threshold).astype(np.float32)
    if not edges.any() or clutter >= 0.45:
        return np.zeros_like(jump), 0.0
    quality = coverage * min(1.0, (0.45 - clutter) / 0.35)
    return edges, quality


def depth_edges(depth, offset):
    return measure_depth(*align_depth(depth, offset), depth.dtype)[0]


def prepare(rgb, depth, size, offset):
    """Return RGB, edges, two-channel depth (value, support), and frame quality."""
    color = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    color = np.ascontiguousarray(color.transpose(2, 0, 1), np.float32) / 255
    edge = np.zeros((1, size, size), np.float32)
    raw = np.zeros((2, size, size), np.float32)
    quality = 0.0
    if (isinstance(depth, np.ndarray) and depth.shape[:2] == rgb.shape[:2]
            and (depth.ndim == 2 or (depth.ndim == 3 and depth.shape[2] == 3))
            and depth.dtype in (np.uint8, np.uint16)):
        aligned, valid = align_depth(depth, offset)
        edges, quality = measure_depth(aligned, valid, depth.dtype)
        edge[0] = cv2.resize(edges, (size, size), interpolation=cv2.INTER_AREA) > 0
        if quality > 0 and depth.ndim == 2:
            # Preserve absolute range between frames. Do not blend invalid holes into depth.
            scale = 10000.0 if depth.dtype == np.uint16 else 255.0
            support = cv2.resize(valid.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
            values = cv2.resize(aligned * valid, (size, size), interpolation=cv2.INTER_AREA)
            np.divide(values, scale * support, out=raw[0], where=support > 0)
            raw[1] = support
    return color, edge, raw, np.array([quality], np.float32)
