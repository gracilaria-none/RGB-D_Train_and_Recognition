"""Detect objects from RGB and optional depth using one ONNX model."""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from rgbd_fusion.dataset import read_pair
from rgbd_fusion.inference import Predictor


def annotate(rgb, results, font_path):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    size = max(11, min(image.size) // 32)
    default = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    font_path = font_path or (default if default.is_file() else None)
    font = ImageFont.truetype(str(font_path), size) if font_path else ImageFont.load_default(size=size)
    for obj in results:
        x1, y1, x2, y2 = obj["xyxy"]
        name = obj["name"]
        if not font_path and not name.isascii():
            name = f"ID {obj['class_id']}"
        text = f"{name} {obj['confidence']:.2f}"
        color = "#6affbd"
        draw.rectangle((x1, y1, x2, y2), outline=color, width=max(1, size//7))
        w = draw.textlength(text, font=font) + 4
        x = max(0, min(x1, image.width-w))
        y = max(0, y1-size-6)
        draw.rectangle((x, y, x+w, y+size+5), fill=color)
        draw.text((x+2, y+1), text, font=font, fill="#112128", anchor="lt")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--depth", type=Path, help="可选，深度不可用时仅使用 RGB")
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--font", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/predict"))
    args = parser.parse_args()
    rgb, depth = read_pair(args.rgb, args.depth)
    results, info = Predictor(args.model)(rgb, depth, args.threshold, args.iou, return_info=True)
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "fusion.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"检测头 {', '.join(info['detection_heads'])} | 原始深度 {info['raw_depth_used']}", file=sys.stderr)
    print(f"深度质量 {info['depth_quality']:.3f} | RGB {info['rgb_weight']:.1%} | "
          f"Depth {info['depth_weight']:.1%}", file=sys.stderr)
    text = json.dumps(results, ensure_ascii=False, indent=2)
    (args.output / "detections.json").write_text(text + "\n", encoding="utf-8")
    annotate(rgb, results, args.font).save(args.output / "detections.png")
    print(text)


if __name__ == "__main__":
    main()
