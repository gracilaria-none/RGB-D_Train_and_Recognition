"""A small center-based detector with a depth-guided appearance branch."""
import torch
from torch import nn
from torch.nn import functional as F


def block(inputs, outputs, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(outputs),
        nn.SiLU(),
    )


class Detector(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.depth = nn.Sequential(block(1, 12, 2), block(12, 16, 2), block(16, 16))
        self.contour = nn.Conv2d(16, 1, 1)
        self.rgb = nn.Sequential(block(3, 16, 2), block(16, 24, 2))
        self.fusion = nn.Sequential(block(40, 48), block(48, 48))
        self.context = nn.Sequential(
            block(48, 64, 2), block(64, 64), block(64, 64, dilation=2),
            block(64, 64, dilation=3), block(64, 48),
        )
        self.heat = nn.Sequential(block(48, 32), nn.Conv2d(32, classes, 1))
        nn.init.constant_(self.heat[-1].bias, -2.19)
        self.box = nn.Sequential(block(48, 32), nn.Conv2d(32, 4 * classes, 1))

    def forward(self, rgb, edges):
        shape = self.depth(edges)
        contour = self.contour(shape)
        # Emphasize color around observed boundaries. Retain appearance if depth is flat.
        color = self.rgb(rgb * (1 + F.max_pool2d(edges, 5, 1, 2)))
        color = color * (1 + contour.sigmoid())
        local = self.fusion(torch.cat([shape, color], dim=1))
        context = F.interpolate(self.context(local), scale_factor=2, mode="bilinear", align_corners=False)
        fused = local + context
        return self.heat(fused), self.box(fused), contour


def losses(outputs, targets):
    heat, box, contour = outputs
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
    edge = F.binary_cross_entropy_with_logits(contour, boundary, pos_weight=heat.new_tensor(4.0))
    total = classification + offset + size + 0.5 * edge
    return dict(total=total, classification=classification, center=offset, size=size, contour=edge)
