# RGB-D_Train_and_Recognition · RGB-D 融合训练与识别

结合 RGB 图像和深度信息训练多目标检测器，导出 ONNX 模型后，可在 RGB 原图上标出物体位置、类别和置信度。

`main` 维护版本导航。每个版本分支的根目录均包含完整程序、配置示例、测试和中文使用说明。

## 选择版本

目标大小差异较大，或需要利用原始深度值时，选择 **V3**。深度可能失效且只需要单尺度检测时，可用 **V2**。已有 V1 模型或需要复现原版流程时，选择 **V1**。

| 功能 | [V1 · rgbd_fusion_v1](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/tree/rgbd_fusion_v1) | [V2 · rgbd_fusion_v2](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/tree/rgbd_fusion_v2) | [V3 · rgbd_fusion_v3](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/tree/rgbd_fusion_v3) |
| --- | --- | --- | --- |
| 识别输入 | 同步的 RGB 图和深度图 | RGB 图必需，深度图可选 | RGB 图必需，建议配合 16 位单通道深度图 |
| 特征融合 | 深度轮廓引导 RGB 特征提取 | 动态权重、注意力和残差连接 | 在 V2 基础上融合原始深度值和有效像素掩码 |
| 深度失效 | 需要有效的深度输入 | 回退到纯 RGB | 回退到纯 RGB |
| 检测头 | 单尺度 | 单尺度 | 小、中、大可分别开关 |
| 验证与使用 | [V1 说明](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/blob/rgbd_fusion_v1/README.md) | [V2 说明](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/blob/rgbd_fusion_v2/README.md) | [V3 说明](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/blob/rgbd_fusion_v3/README.md) |

**V3 默认开启小、中检测头，关闭大检测头。** 在 [V3 配置](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/blob/rgbd_fusion_v3/configs/dataset.json) 的 `detection_heads` 中设置 `small`、`medium` 和 `large`，至少开启一个。关闭某个头后，训练会把对应的目标分给最合适的已启用检测头。更改组合后需重新训练和导出。

三个版本均支持一图多框、YOLO 归一化或像素角点标注、固定深度偏移校正、损失曲线和 ONNX 导出。可复用标注和图像，**模型需搭配对应版本的识别程序使用**。

## 获取程序

在准备存放项目的父目录中执行所选版本的命令，然后按该分支 README 安装依赖。不同版本使用独立目录，便于对比。

### V3 · 原始深度与多尺度检测

```bash
git clone --branch rgbd_fusion_v3 --single-branch https://github.com/gracilaria-none/RGB-D_Train_and_Recognition.git rgbd-v3
cd rgbd-v3
```

### V2 · 支持仅 RGB 识别

```bash
git clone --branch rgbd_fusion_v2 --single-branch https://github.com/gracilaria-none/RGB-D_Train_and_Recognition.git rgbd-v2
cd rgbd-v2
```

### V1 · 双路输入

```bash
git clone --branch rgbd_fusion_v1 --single-branch https://github.com/gracilaria-none/RGB-D_Train_and_Recognition.git rgbd-v1
cd rgbd-v1
```

## 第一次运行

1. 按所选版本的安装说明准备 Python 环境。在分支根目录运行 `python demo_data.py` 生成合成图像和标注，无需连接相机。
2. 按演示步骤运行 `train.py`，查看训练损失并生成 ONNX 模型，再用 `predict.py` 检查示例图上的检测框。V2 和 V3 还可运行 `check_demo.py` 比较不同深度故障场景。
3. 训练自己的类别时，准备同名图像和逐图标注，编辑 [V1 配置](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/blob/rgbd_fusion_v1/configs/dataset.json)、[V2 配置](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/blob/rgbd_fusion_v2/configs/dataset.json) 或 [V3 配置](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/blob/rgbd_fusion_v3/configs/dataset.json)。请另留真实场景图像评估精度。

仓库提供演示数据生成脚本，不附带本地数据集或训练权重。旧版 [rgbd_fusion](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/tree/rgbd_fusion) 分支保留，原有链接仍可使用。
