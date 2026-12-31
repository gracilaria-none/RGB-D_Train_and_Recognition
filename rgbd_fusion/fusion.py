"""Configuration shared by the training and deployment code."""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Fusion:
    rgb_weight: float = 0.6
    depth_weight: float = 0.4
    dynamic_weights: bool = True

    def __post_init__(self):
        weights = (self.rgb_weight, self.depth_weight)
        if not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in weights):
            raise ValueError("rgb_weight 和 depth_weight 必须为非负有限数")
        if not 0 < sum(weights) < math.inf:
            raise ValueError("RGB 和深度权重总和必须为正且有限")
        if type(self.dynamic_weights) is not bool:
            raise ValueError("dynamic_weights 必须为 true 或 false")

    @classmethod
    def from_config(cls, config):
        return cls(**{k: config[k] for k in ("rgb_weight", "depth_weight", "dynamic_weights")
                      if k in config})
