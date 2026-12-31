# RGB-D v2 · 深度可选的多目标检测

使用同一个 v2 ONNX 模型处理正常 RGB-D 输入和仅有 RGB 的输入。检测框均使用 RGB 原图坐标。RGB 图是必需的。v1 模型继续使用 [v1 识别入口](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/blob/rgbd_fusion_v1/predict.py)，新网络需要独立训练。

[分支目录](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/tree/main) · [训练配置](configs/dataset.json) · [训练程序](train.py) · [识别程序](predict.py) · [故障场景验证](check_demo.py)

## 快速开始

在代码分支根目录运行以下命令。已在 Linux、Python 3.12 和 CPU 版 PyTorch 2.8 上验证。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

使用 NVIDIA GPU 时，先在虚拟环境里安装和驱动匹配的 CUDA 版 PyTorch，跳过上面的 CPU 版安装命令，再安装其余依赖。训练默认优先使用可用的 CUDA 设备。只做识别的设备仅需安装 `python -m pip install -r requirements-infer.txt`。

## 无相机演示

首次运行请先生成数据并训练。若已有演示数据则跳过生成命令，训练会覆盖指定输出目录的同名模型。

```bash
python demo_data.py
python train.py --config data/demo/dataset.json --epochs 32 --size 128 --batch 8 --output runs/demo
```

带深度与仅 RGB 推理使用相同的模型。

```bash
python predict.py --model runs/demo/model.onnx --rgb data/demo/example/rgb.png \
  --depth data/demo/example/depth.png --output runs/demo/paired

python predict.py --model runs/demo/model.onnx --rgb data/demo/example/rgb.png \
  --output runs/demo/rgb_only
```

每次识别生成 `detections.png`、`detections.json` 和 `fusion.json`。最后一个文件记录深度质量、实际 RGB 权重、实际深度权重及是否只使用 RGB。命令行将权重打印到标准错误，标准输出仍为检测结果 JSON。

## 用自己的数据训练

编辑 [configs/dataset.json](configs/dataset.json)，路径相对于配置文件。标签必须和 RGB 图同名，类别编号从 0 开始。部分帧缺少深度图时仍参与训练。整个数据集都没有深度时可省略 `depth-pic`，此时建议使用 `rgb_weight=1`、`depth_weight=0`，避免部署时使用未经训练的深度特征。

```json
{
  "labels": "../data/labels",
  "rgb-pic": "../data/rgb-pic",
  "depth-pic": "../data/depth-pic",
  "label.txt": "../data/label.txt",
  "depth_offset_px": [0, 0],
  "rgb_weight": 0.6,
  "depth_weight": 0.4,
  "dynamic_weights": true
}
```

| 配置项 | 含义 |
| --- | --- |
| `depth_offset_px` | 深度相对 RGB 的实测像素偏差，向右和向下为正，预处理自动反向校正 |
| `rgb_weight`、`depth_weight` | 两路基础权重。非负、不能同时为零，自动归一化。6 和 4 等价于 0.6 和 0.4 |
| `dynamic_weights` | 默认开启，结合深度质量和模型学到的注意力逐帧调节。关闭时只要深度有效就使用固定比例 |

坐标从左上角开始。例如同一物体在深度图比 RGB 图向右偏 6 像素、向上偏 3 像素时，填写 `[6, -3]`。全图平移只能校正固定偏移，随距离变化的错位需要先进行相机配准。

### 文件与标注

同一帧可以使用 `labels/0001.txt`、`rgb-pic/0001.jpg`、`depth-pic/0001.png`。RGB 与深度图应同尺寸。类别表 `label.txt` 每行只写一个类别名，第一行对应编号 0。每个标注文件一行一个目标，使用 `类别编号 中心x 中心y 宽 高`，横向数值除以 RGB 图宽，纵向数值除以图高。例如以下两行分别标注类别 0 和 1。

```text
0 0.25 0.50 0.20 0.40
1 0.60 0.35 0.12 0.16
```

### 训练和导出

权重写入 ONNX。修改 JSON 后需要重新训练和导出，运行时不需要读取 JSON。启用动态调节时应将两路基础权重都设为正。无论动态开关如何，深度失效时强制使用 100% RGB。

```bash
python train.py --config configs/dataset.json --epochs 60 --size 320 --batch 8 --output runs/train
```

标注默认采用 YOLO 归一化格式，像素角点标注加 `--box-format xyxy`。控制台按批显示损失，每轮报告平均权重。输出目录保存 `loss.csv`、`loss.png`、`last.pt` 和 `model.onnx`。演示数据与真实数据请使用不同的输出目录。

## 如何处理深度失效

1. [预处理](rgbd_fusion/features.py) 先校正深度偏移。缺图、解码失败、尺寸或数据类型不匹配时丢弃深度。支持 8 位灰度、伪彩色和 16 位深度，16 位单通道中的 0 视为无效。有效像素占比低于 10%、没有可用轮廓或突变像素占比达到 45% 时，深度质量为 0。其他帧按覆盖率和突变密度计算质量。
2. [特征加载器](rgbd_fusion/feature_loader.py) 在训练时以 30% 概率整帧丢弃深度，另有 20% 概率遮挡一条随机区域。没有可靠深度时保留检测损失，关闭该帧的轮廓损失。
3. [检测器](rgbd_fusion/model.py) 独立编码 RGB 和深度轮廓，在两路编码和特征融合处加入残差块。动态模式对两路特征做全局平均池化，用小型网络预测注意力。深度相对于 RGB 的权重比为基础权重比乘以深度质量，再乘以学习到的有界调节系数。深度失效时，同时关闭轮廓引导和深度特征注入。
4. 导出时校验 PyTorch 与 ONNX Runtime 的普通输入及强制回退输入。ONNX 接收 `rgb`、`edges`、`quality`，输出 `heat`、`boxes`、`contour`、`weights`。使用配套 Python 入口可自动完成预处理和解码。

深度质量是整帧启发式估计。结构清晰但内容错误的深度图、时间不同步或局部反光可能未被识别。若相机已经报告深度失效，应直接省略该帧深度。RGB 过曝或目标只能由距离区分时，仅靠 RGB 可能无法保持原有精度。

## Python 调用

```python
from rgbd_fusion.dataset import read_pair
from rgbd_fusion.inference import Predictor

predict = Predictor("runs/demo/model.onnx")
rgb, depth = read_pair("data/demo/example/rgb.png", "data/demo/example/depth.png")
objects, info = predict(rgb, depth, return_info=True)
print(info, objects)
objects_rgb = predict(rgb)
```

## 验证

```bash
python -m unittest discover -s tests -v
python check_demo.py --model runs/demo/model.onnx
```

第二条命令使用另一个随机种子生成 32 张独立合成图，每张有两个目标。分别测试正常、半幅缺损、缺失、全零、恒定值、随机噪声和尺寸不匹配。类别一致且 IoU 至少为 0.5 视为匹配，统计匹配数、误检数、漏检数、匹配框平均 IoU 以及深度平均权重，保存到模型同目录的 `depth_check.json`。失效场景还会逐帧检查输出与仅 RGB 推理完全一致。该测试仅评估合成图，不能推断实际相机在强光下的精度。
