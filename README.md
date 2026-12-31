# RGB-D v1 · 双路输入的多目标检测

本分支 `rgbd_fusion_v1` 提供训练程序、ONNX 导出和多目标识别。输入一对同步的 RGB 图和深度图，得到每个目标的类别、置信度和 RGB 原图上的边界框。使用自己的类别前，需要先用对应数据训练。

[分支目录](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/tree/main) · [数据配置](configs/dataset.json) · [训练入口](train.py) · [识别入口](predict.py)

v1 需要成对的 RGB 和深度图。深度可能失效或需要仅用 RGB 识别时，请选择 [v2](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/tree/rgbd_fusion_v2)。两个版本的 ONNX 模型需要配套各自的识别程序。

## 1. 安装

在代码分支根目录运行以下命令。已在 Linux、Python 3.12 和 CPU 版 PyTorch 2.8 上验证。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

使用 NVIDIA GPU 时，先在虚拟环境里安装和驱动匹配的 CUDA 版 PyTorch，跳过上面的 CPU 版安装命令，再安装其余依赖。训练默认优先使用可用的 CUDA 设备。只做识别的设备仅需安装 `python -m pip install -r requirements-infer.txt`。

## 2. 无相机演示

```bash
python demo_data.py
python train.py --config data/demo/dataset.json --epochs 24 --size 128 --batch 8 --output runs/demo
python predict.py --model runs/demo/model.onnx \
  --rgb data/demo/example/rgb.png --depth data/demo/example/depth.png \
  --output runs/demo/predict
```

生成器创建 64 对训练图，每张含红方块和蓝圆形。另有一对独立测试图放在 `example/`，可用 `expected.txt` 对照结果。演示中的深度图向右偏 6 像素、向上偏 3 像素。脚本拒绝覆盖非空目录，重复训练可直接复用已有数据。演示仅用于验证流程，不能反映真实相机的识别精度。

## 3. 准备自己的数据

编辑 [configs/dataset.json](configs/dataset.json)。四个路径可使用绝对路径，也可相对于该 JSON 所在目录填写。

```json
{
  "labels": "../data/labels",
  "rgb-pic": "../data/rgb-pic",
  "depth-pic": "../data/depth-pic",
  "label.txt": "../data/label.txt",
  "depth_offset_px": [6, -3]
}
```

### 错位参数

**填写深度图相对于 RGB 图的实测偏差**，单位为缩放前的原图像素。选择两幅图中同一物理点，计算 `dx = x_depth - x_rgb`、`dy = y_depth - y_rgb`。坐标原点在左上，向右、向下为正。

| 实测情况 | depth_offset_px | 程序对深度图做的校正 |
| --- | --- | --- |
| 已对齐 | `[0, 0]` 或省略 | 保持原位 |
| 右偏 6，上偏 3 | `[6, -3]` | 左移 6，下移 3 |
| 左偏 1.5，下偏 2 | `[-1.5, 2]` | 右移 1.5，上移 2 |

程序在提取轮廓前反向平移，裁掉越界内容，忽略填充区和无效深度。所有标注框都以 **RGB 原图** 为准。偏差随模型保存，推理时请提供与训练时相同分辨率、同一配准方式的图像，避免重复校正。该参数只处理整幅图的固定平移。如果偏差随距离或画面位置变化，应先依据相机内外参将深度投影到 RGB 坐标系。

### 文件与标签

```text
data/
├── label.txt
├── labels/0001.txt
├── rgb-pic/0001.jpg
└── depth-pic/0001.png
```

从 `labels` 中的每个 TXT 文件出发，按去掉扩展名后的文件名配对。文件夹只扫描第一层。RGB 与深度图尺寸必须相同。建议用无损 PNG 保存深度，支持 16 位单通道毫米深度（0 表示无效）、8 位灰度和伪彩色深度。请保持深度编码和伪彩色映射一致。

`label.txt` 每行只写一个类别名，第一行编号为 0，第二行为 1。使用 UTF-8，类别名不能重复或留空。

```text
杯子
球
```

默认使用 YOLO 归一化格式，每行为 `类别编号 中心x 中心y 宽 高`。横向数值除以图像宽度，纵向数值除以图像高度。下例同一帧有一个杯子和两个球。

```text
0 0.25 0.50 0.20 0.40
1 0.60 0.35 0.12 0.16
1 0.80 0.70 0.10 0.14
```

使用像素角点格式 `类别编号 x1 y1 x2 y2` 时，训练加 `--box-format xyxy`。左上角包含在框内，右下角为外边界。空 TXT 可表示无目标的背景帧。缺图、重名、类别越界或无效坐标会报错。

## 4. 训练和导出

```bash
python train.py --config configs/dataset.json --epochs 60 --size 320 --batch 8 --output runs/train
```

用 `--device cpu` 指定 CPU，或用 `--device cuda:0` 指定显卡。显存不足时减小 `--batch`。`--size` 为方形输入边长，至少为 32 且是 8 的倍数。重复使用同一个输出目录会覆盖同名训练结果，建议为每次实验指定独立目录。

| 输出文件 | 用途 |
| --- | --- |
| `loss.csv` | 每轮平均总损失、分类、中心偏移、框尺寸、轮廓损失 |
| `loss.png` | 全部轮次完成后的损失曲线 |
| `last.pt` | 最近一轮的 PyTorch 权重、类别、输入尺寸、偏差和轮次 |
| `model.onnx` | 最后一轮检测器及元数据，经 ONNX 结构检查和推理数值比对后生成 |

终端逐批显示进度和各项损失。训练使用所有标注帧，没有自动划分验证集。请另外保留真实场景测试图，用于评估误检、漏检和定位误差。

## 5. 独立识别

```bash
python predict.py --model runs/train/model.onnx \
  --rgb data/rgb-pic/0001.jpg --depth data/depth-pic/0001.png \
  --threshold 0.30 --iou 0.45 --output runs/predict
```

识别不读取训练 JSON、类别文件或标注框。输出 `detections.png` 和 `detections.json`，每条记录包含 `class_id`、`name`、`confidence` 和原图像素坐标 `xyxy`。没有目标时返回空列表。可用 `--font` 指定中文字体文件。未找到中文字体时图上用类别编号，JSON 保留原名。

在其他 Python 程序中可复用同一个推理会话。

```python
from rgbd_fusion.dataset import read_pair
from rgbd_fusion.inference import Predictor

predict = Predictor("runs/train/model.onnx")
rgb, depth = read_pair("data/rgb-pic/0001.jpg", "data/depth-pic/0001.png")
for obj in predict(rgb, depth, threshold=0.3):
    print(obj["name"], obj["confidence"], obj["xyxy"])
```

相机接入时，传入 H×W×3 的 uint8 RGB 数组和原始深度数组。OpenCV 彩色帧需先从 BGR 转成 RGB。部署时复制本分支的 `rgbd_fusion/`、`predict.py`、推理依赖和一个 ONNX 模型即可。

## 6. 检测原理与限制

1. [预处理](rgbd_fusion/features.py) 在原始分辨率校正深度，再计算相邻像素的深度差或最大通道色差。阈值取噪声中位数的 4 倍与下限的较大值，下限为 20 个 16 位深度单位或 12 个 8 位色阶。
2. [FeatureLoader](rgbd_fusion/feature_loader.py) 按标注框提取框内轮廓作为辅助监督，并为每个类别生成中心热图、亚网格偏移及对数宽高。完整图像的轮廓用于模型输入，识别阶段无需知道真实框。
3. [融合网络](rgbd_fusion/model.py) 先编码轮廓，再用边缘及学习到的轮廓权重增强 RGB 特征，融合两路特征预测类别与位置。总损失为分类、中心和尺寸损失之和，再加 0.5 倍轮廓损失。
4. [识别程序](rgbd_fusion/inference.py) 调用 ONNX Runtime，寻找各类别热图峰值，解码框并按类别做非极大值抑制。ONNX 图接收已处理的 `rgb` 和 `edges` 两个 NCHW 浮点张量，固定批量 1。偏移校正、轮廓提取和解码均由配套 Python 代码执行。

输出网格步长为 4。过小或密集的同类目标可能合并。两个同类中心落入同一网格时训练会提示增大输入尺寸或检查重复标注。轮廓来自深度突变，反光、空洞或物体与背景深度接近时可能不完整。

## 7. 测试

```bash
python -m unittest discover -s tests -v
```

覆盖同名配对、多框格式、非法标注、错位方向、亚像素插值、无效深度、伪彩色边界、检测框解码、双路反向传播和 ONNX 导出回读。
