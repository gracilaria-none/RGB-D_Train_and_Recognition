"""A small center-based detector with a depth-guided appearance branch."""
import torch
from torch import nn
from torch.nn import functional as F

from .fusion import Fusion


def block(inputs, outputs, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(outputs),
        nn.SiLU(),
    )


class Residual(nn.Module):
    """Refine features without changing resolution or blocking the identity path."""
    def __init__(self, channels):
        super().__init__()
        self.refine = nn.Sequential(
            block(channels, channels),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return x + self.refine(x)


class ModalityAttention(nn.Module):
    """Predict per-frame depth odds relative to configured RGB/depth priors."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.prior = config.depth_weight / (config.rgb_weight + config.depth_weight)
        if config.dynamic_weights:
            self.gate = nn.Sequential(nn.Linear(40, 12), nn.SiLU(), nn.Linear(12, 1))
            nn.init.zeros_(self.gate[-1].bias)

    def forward(self, color, shape, quality):
        if self.config.dynamic_weights:
            pooled = torch.cat([color.mean((2, 3)), shape.mean((2, 3))], dim=1)
            # Bounded adjustment prevents attention from amplifying noise without limit.
            evidence = self.prior * quality * torch.exp(self.gate(pooled).tanh())
            depth = evidence / (1 - self.prior + evidence).clamp_min(1e-8)
        else:
            depth = torch.ones_like(quality) * self.prior
        depth = torch.where(quality > 0, depth, torch.zeros_like(depth))
        return torch.cat([1 - depth, depth], dim=1)


class Detector(nn.Module):
    def __init__(self, classes, fusion=Fusion()):
        super().__init__()
        self.depth = nn.Sequential(block(1, 12, 2), block(12, 16, 2), Residual(16))
        self.contour = nn.Conv2d(16, 1, 1)
        self.rgb = nn.Sequential(block(3, 16, 2), block(16, 24, 2), Residual(24))
        self.attention = ModalityAttention(fusion)
        self.fusion = nn.Sequential(block(40, 48), Residual(48))
        self.context = nn.Sequential(
            block(48, 64, 2), block(64, 64), block(64, 64, dilation=2),
            block(64, 64, dilation=3), block(64, 48),
        )
        self.heat = nn.Sequential(block(48, 32), nn.Conv2d(32, classes, 1))
        nn.init.constant_(self.heat[-1].bias, -2.19)
        self.box = nn.Sequential(block(48, 32), nn.Conv2d(32, 4 * classes, 1))

    def forward(self, rgb, edges, quality):
        shape = self.depth(edges)
        contour = self.contour(shape)
        color = self.rgb(rgb)
        weights = self.attention(color, shape, quality)
        rgb_w, depth_w = weights[:, :1, None, None], weights[:, 1:, None, None]
        # Gate *all* depth paths, including contour guidance, on the reliability score.
        guided = color * (1 + depth_w * contour.sigmoid())
        local = self.fusion(torch.cat([depth_w * shape, rgb_w * guided], dim=1))
        context = F.interpolate(self.context(local), scale_factor=2, mode="bilinear", align_corners=False)
        fused = local + context
        return self.heat(fused), self.box(fused), contour, weights


def losses(outputs, targets, quality):
    heat, box, contour, _ = outputs
    target, coords, boundary = targets
    positive = target.eq(1)
    count = positive.sum().clamp_min(1)
    prob = heat.sigmoid()
    # Gaussian focal loss suppresses easy background pixels near each center.
    pos = F.softplus(-heat) * (1 - prob).square() * positive
    neg = F.softplus(heat) * prob.square() * (1 - target).pow(4)
    classification = (pos + neg).sum() / count
    box = box.unflatten(1, (heat.shape[1], 4))
    error = F.smooth_l1_loss(box, coords, reduction="none", beta=0.2)
    error = (error * positive.unsqueeze(2)).sum(dim=(0, 1, 3, 4)) / count
    offset, size = error[:2].sum(), error[2:].sum()
    edge_map = F.binary_cross_entropy_with_logits(
        contour, boundary, pos_weight=heat.new_tensor(4.0), reduction="none")
    # No contour supervision on frames without trustworthy depth.
    edge = (edge_map.mean((2, 3)) * quality).mean()
    total = classification + offset + size + 0.5 * edge
    return dict(total=total, classification=classification, center=offset, size=size, contour=edge)
