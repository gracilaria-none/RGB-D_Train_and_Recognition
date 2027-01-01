"""The same ordered scale specification drives targets, heads and ONNX I/O."""
import math
from dataclasses import dataclass

STRIDES = {"small": 4, "medium": 8, "large": 16}


@dataclass(frozen=True)
class Heads:
    small: bool = True
    medium: bool = True
    large: bool = False

    def __post_init__(self):
        if any(type(getattr(self, key)) is not bool for key in STRIDES):
            raise ValueError("detection_heads 中的开关必须为 true 或 false")
        if not self.enabled:
            raise ValueError("detection_heads 至少要开启一个检测头")

    @classmethod
    def from_config(cls, config):
        values = config.get("detection_heads", {})
        if not isinstance(values, dict) or set(values).difference(STRIDES):
            raise ValueError("detection_heads 只接受 small、medium、large 三个开关")
        return cls(**values)

    @property
    def enabled(self):
        return tuple(key for key in STRIDES if getattr(self, key))

    @property
    def outputs(self):
        return [f"{field}_{key}" for key in self.enabled for field in ("heat", "boxes")]

    def choose(self, width, height, size):
        # Nearest enabled scale in log space. Nominal sides span 10%, 20%, 40%.
        relative = math.sqrt(float(width) * float(height)) / size
        return min(self.enabled, key=lambda name: abs(math.log2(relative / (STRIDES[name] / 40))))
