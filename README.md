# RGB-D_Train_and_Recognition · RGB-D 融合训练与识别

使用已配准的彩色图和深度图进行多目标检测。模型从深度突变提取轮廓，用轮廓引导 RGB 特征提取，预测物体类别和位置。

## 选择版本

`main` 维护分支目录。训练、导出、识别和测试程序位于代码分支。

| 使用场景 | Git 分支 | 说明 |
| --- | --- | --- |
| 从逐图标注训练检测器，或使用已导出的 ONNX 模型识别多件物品 | [`rgbd_fusion`](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/tree/rgbd_fusion) | [安装、数据格式与无相机演示](https://github.com/gracilaria-none/RGB-D_Train_and_Recognition/blob/rgbd_fusion/README.md) |

## 获取程序

```bash
git clone --branch rgbd_fusion https://github.com/gracilaria-none/RGB-D_Train_and_Recognition.git
cd RGB-D_Train_and_Recognition
```

已克隆本仓库时，运行 `git fetch origin` 和 `git switch rgbd_fusion`。按该分支的说明安装依赖。真实训练需要自己提供配对图像、标注和类别名称，仓库附带可复现的合成数据演示。
