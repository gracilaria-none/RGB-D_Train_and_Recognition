# RGB-D_Train_and_Recognition · RGB-D 融合训练与识别

用 RGB 图像和深度轮廓训练多目标检测器，导出 ONNX 模型后，可在 RGB 原图上标出物体位置、类别和置信度。

`main` 维护版本导航。每个版本分支的根目录均包含完整程序、配置示例、测试和中文使用说明。

## 选择版本

如果深度相机会受强光、反光或丢帧影响，建议从 **V2** 开始。已有 V1 模型，或需要复现原版训练流程时，选择 **V1**。

| 功能 | [V1 · rgbd_fusion_v1](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/tree/rgbd_fusion_v1) | [V2 · rgbd_fusion_v2](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/tree/rgbd_fusion_v2) |
| --- | --- | --- |
| 识别输入 | 同步的 RGB 图和深度图 | RGB 图必需，深度图可选 |
| 特征融合 | 深度轮廓引导 RGB 特征提取 | 可配置基础权重，按帧结合深度质量与注意力调节，加入残差连接 |
| 深度失效 | 需要有效的深度输入 | 判定深度不可用时自动切换到纯 RGB |
| 验证与使用 | [安装、标注、训练和识别](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/blob/rgbd_fusion_v1/README.md) | [安装、动态权重、纯 RGB 识别和故障验证](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/blob/rgbd_fusion_v2/README.md) |

两个版本均支持一图多框、YOLO 归一化或像素角点标注、固定深度偏移校正、训练损失曲线和 ONNX 导出。**模型需搭配对应版本的识别程序使用。** 从 V1 切换到 V2 时，可复用原有标注和图像，需重新训练并导出 V2 模型。

## 获取程序

选择一个版本克隆，进入对应目录后按该分支 README 安装依赖。若需对比两个版本，可分别执行以下命令，在同一父目录下保留两个独立副本。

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
2. 按演示步骤运行 `train.py`，查看训练损失并生成 ONNX 模型，再用 `predict.py` 检查示例图上的检测框。V2 还可运行 `check_demo.py` 比较不同深度故障场景。
3. 训练自己的类别时，准备同名图像和逐图标注，编辑 [V1 配置](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/blob/rgbd_fusion_v1/configs/dataset.json) 或 [V2 配置](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/blob/rgbd_fusion_v2/configs/dataset.json)。请另留真实场景图像评估精度。

仓库提供演示数据生成脚本，不附带本地数据集或训练权重。旧版 [rgbd_fusion](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/tree/rgbd_fusion) 分支保留，原有链接仍可使用。
