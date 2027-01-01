# RGB-D V3 · 原始深度与多尺度检测

V3 同时提取 RGB 外观、深度轮廓和单通道深度值特征，沿用 V2 的动态权重、残差连接和纯 RGB 回退。**默认开启小、中检测头，关闭大检测头。** 三个开关可以独立组合，至少需要一个检测头。

[分支目录](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/tree/main) · [配置文件](configs/dataset.json) · [训练](train.py) · [推理](predict.py) · [模型](rgbd_fusion/model.py) · [尺度分配](rgbd_fusion/scales.py)

## 安装与演示

在 `rgbd_fusion_v3` 分支根目录运行以下命令。已在 Linux、Python 3.12 和 PyTorch 2.8 CPU 环境验证。仅做推理时，激活虚拟环境后运行 `python -m pip install -r requirements-infer.txt` 即可。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

首次运行用生成脚本创建 64 对合成训练图。已有演示数据时跳过生成步骤。脚本不会覆盖非空数据目录。仓库不附带训练权重，已有 V3 模型时可直接执行识别命令。

```bash
python demo_data.py
python train.py --config data/demo/dataset.json --epochs 48 --size 128 --batch 8 --output runs/demo
python predict.py --model runs/demo/model.onnx --rgb data/demo/example/rgb.png \
  --depth data/demo/example/depth.png --output runs/demo/paired
python predict.py --model runs/demo/model.onnx --rgb data/demo/example/rgb.png --output runs/demo/rgb_only
```

演示图中有一个小红方块和一个大蓝圆形。对比 `runs/demo/paired/` 和 `runs/demo/rgb_only/` 中的 `detections.png` 与 `fusion.json`，确认仅 RGB 模式的深度权重为 0。演示用于验证训练和识别流程，实际检测效果取决于训练数据。

如需比较三头配置，运行 `cp data/demo/dataset.json data/demo/all_heads.json`，将副本中 `large` 的值改为 `true`，然后运行以下命令。两组训练结果会保存在不同目录。

```bash
python train.py --config data/demo/all_heads.json --epochs 48 --size 128 --batch 8 --output runs/all_heads
python check_demo.py --model runs/all_heads/model.onnx
```

## 选择检测头

使用自己的数据时修改 [configs/dataset.json](configs/dataset.json)。运行演示时修改生成的 `data/demo/dataset.json`。训练以 `--config` 指定的文件为准。

```json
{
  "labels": "../data/labels",
  "rgb-pic": "../data/rgb-pic",
  "depth-pic": "../data/depth-pic",
  "label.txt": "../data/label.txt",
  "depth_offset_px": [0, 0],
  "rgb_weight": 0.6,
  "depth_weight": 0.4,
  "dynamic_weights": true,
  "detection_heads": {
    "small": true,
    "medium": true,
    "large": false
  }
}
```

| 开关 | 步长 | 320 × 320 输入的网格 | 三头全开时的目标等效边长 |
| --- | ---: | ---: | --- |
| `small` | 4 | 80 × 80 | 约 45 像素以下 |
| `medium` | 8 | 40 × 40 | 约 45 至 91 像素 |
| `large` | 16 | 20 × 20 | 约 91 像素以上 |

等效边长是缩放到网络输入后框面积的平方根。小、中、大的参考边长分别为输入边长的 10%、20%、40%。训练将每个目标分给对数尺度最接近的已开启检测头。默认组合中，大物体也会分给中检测头。仅开启一个检测头时，所有物体都由该头学习。两个同类目标在同一头的同一网格内发生中心冲突时会报告标注位置，可增大输入尺寸或检查重复标注。

- 开关只能填 JSON 布尔值。省略某个字段时采用该字段的默认值。拼写错误、非布尔值和全部关闭会报错。
- 关闭某个头会移除对应的预测层、损失项和 ONNX 输出。各头共用特征金字塔，关闭大目标头后仍可利用粗尺度上下文。
- 开关在训练前生效。改变组合要重新训练和导出，建议每组实验使用不同的输出目录。推理自动读取 ONNX 元数据，不需要额外的配置文件。V1、V2 模型请用原版程序运行。

## 深度输入与融合

[预处理](rgbd_fusion/features.py) 在缩放前校正固定偏移。令 `dx = x_depth - x_rgb`、`dy = y_depth - y_rgb`，例如深度向右偏 6、向上偏 3 像素时填写 `[6, -3]`。程序反向平移，排除越界填充区。RGB 和深度图应同步、同尺寸，随距离改变的视差应由相机标定和配准处理。

| 深度来源 | 原始深度分支 | 轮廓分支 |
| --- | --- | --- |
| 16 位单通道 PNG | 推荐毫米值。数值除以 10000，零值视为无效 | 使用深度突变 |
| 8 位单通道图 | 数值除以 255，保留相对灰度，零值可用 | 使用灰度突变 |
| 三通道伪彩色图 | 关闭原始深度输入 | 使用最大通道色差 |
| 缺失、损坏、尺寸错误、无轮廓、严重噪声 | 关闭 | 关闭，回退到纯 RGB |

原始深度输入由深度值和有效像素掩码组成。下采样时只对有效像素求平均，掩码记录有效覆盖比例。训练和部署须使用相同的单位和编码。伪彩色图无法可靠恢复物理距离。

深度值和轮廓特征合并后，与 RGB 特征进行注意力融合。`rgb_weight` 和 `depth_weight` 是非负基础权重，总和必须大于零。`dynamic_weights` 开启时会根据深度质量和特征内容逐帧调整，关闭时采用归一化的固定比例。深度完全失效时，始终强制使用 RGB。若没有可用的深度训练数据，建议把权重设为 1 和 0。

## 使用自己的标注

配置中的路径相对于 JSON 所在目录，也可填写绝对路径。每个标注文件对应同名的 RGB 图和可选深度图，例如 `labels/0001.txt`、`rgb-pic/0001.jpg` 和 `depth-pic/0001.png`。类别表 `label.txt` 每行一个名称，从第 0 类开始。每幅图可有多个目标，空 TXT 表示背景图。

默认每行使用 `类别编号 中心x 中心y 宽 高`，横向值除以 RGB 原图宽度，纵向值除以原图高度。使用像素角点 `类别编号 x1 y1 x2 y2` 时添加 `--box-format xyxy`。

```bash
python train.py --config configs/dataset.json --epochs 60 --size 320 --batch 8 --output runs/train
```

输入边长至少为 32 且是 16 的倍数。终端显示实际启用的头、训练进度和各项损失。输出包括 `last.pt`、`model.onnx`、`loss.csv` 和 `loss.png`。每个头的损失包含该头的分类、中心和尺寸损失，按同批次全部目标数归一化。各头损失之和加 0.5 倍轮廓损失即为总损失。

## 推理与检查

```python
from rgbd_fusion.dataset import read_pair
from rgbd_fusion.inference import Predictor

predict = Predictor("runs/demo/model.onnx")
rgb, depth = read_pair("data/demo/example/rgb.png", "data/demo/example/depth.png")
objects, info = predict(rgb, depth, return_info=True)
print(objects, info)
objects_rgb = predict(rgb)
```

ONNX 输入为 `rgb`、`edges`、`raw_depth`、`quality`。每个已启用的头输出一组中心热图和框参数，另有共享的 `contour` 和 `weights`。识别程序将各尺度候选框还原到 RGB 原图坐标，再按类别统一做非极大值抑制。命令行输出 `detections.json`、`detections.png` 和 `fusion.json`，后者记录启用的检测头、是否使用原始深度、质量分数和实际权重。

```bash
python -m unittest discover -s tests -v
python check_demo.py --model runs/demo/model.onnx
```

测试覆盖 7 种有效组合、全关拒绝、原始深度与掩码、跨尺度去重、纯 RGB 回退和 ONNX 一致性。演示评估使用另外 32 张合成图，匹配条件为类别相同且 IoU 至少为 0.5，结果保存至模型同目录的 `depth_check.json`。实际相机的光照、深度误差、遮挡与目标密度可能不同，请另留真实数据验证。
