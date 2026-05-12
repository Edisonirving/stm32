# 项目进度记录

## 1. 当前项目状态

项目已经从最早的“按 3 款大疆机型 + 非无人机做四分类”的原型，演进为当前更实用的两阶段无人机识别系统：

- 第 1 阶段：`YOLO11n` 进行无人机目标检测
- 第 2 阶段：`MobileNetV3-Small` 进行 `drone / no_drone` 二分类复核
- 最终实时结果再结合多帧稳定策略输出

当前工程的目标已经明确为：

- 本地电脑可直接运行
- 适合实时摄像头识别
- 尽量降低误报
- 便于继续扩充数据和迭代训练

## 3. 当前保留的主线方案

当前项目实际使用的是下面这套方案：

### 3.1 二分类复核模型

用于判断图像或检测框内容是：

- `drone`
- `no_drone`

当前主要模型文件：

- [best_model.pt](C:/Users/18212/Desktop/ST比赛/outputs/binary_cls_airneg/best_model.pt)
- [drone_no_drone.onnx](C:/Users/18212/Desktop/ST比赛/outputs/binary_cls_airneg/drone_no_drone.onnx)
- [labels.json](C:/Users/18212/Desktop/ST比赛/outputs/binary_cls_airneg/labels.json)

这版模型已经加入了额外负样本继续训练，适合给实时检测结果做二次确认。

### 3.2 YOLO 检测模型

当前稳定可用、并且更推荐实际运行的检测模型是：

- [best.pt](C:/Users/18212/Desktop/ST比赛/outputs/yolo_detect/airneg_tune/weights/best.pt)
- [best.onnx](C:/Users/18212/Desktop/ST比赛/outputs/yolo_detect/airneg_tune/weights/best.onnx)

这是在 `robust_hardneg-2` 基础上，继续加入空中干扰负样本后得到的版本。

## 4. 数据集迭代过程

### 4.1 第一阶段

最开始项目使用的是分类数据集原型，用来快速验证：

- 轻量模型能不能训通
- 本地电脑能不能直接推理
- 摄像头实时识别链路能不能先跑起来

这一阶段的意义已经完成，但对应方案已经退役。

### 4.2 第二阶段

项目收敛到更实用的二分类任务：

- `drone`
- `no_drone`

保留下来的主数据集是：

- [data/cls_dataset_binary](C:/Users/18212/Desktop/ST比赛/data/cls_dataset_binary)

后面为了增强抗误报能力，又构建了新的二分类扩展数据集：

- [data/cls_dataset_binary_airneg](C:/Users/18212/Desktop/ST比赛/data/cls_dataset_binary_airneg)

这版数据集除了原来的 `drone / no_drone` 样本外，还额外加入了：

- 空中干扰负样本
- 从检测数据中抽样出的空标签背景图

### 4.3 第三阶段

引入 YOLO 检测数据集，用于解决“整帧分类不适合小目标实时识别”的问题。

基础检测数据集：

- [data/yolo_drone_detection](C:/Users/18212/Desktop/ST比赛/data/yolo_drone_detection)

第一版鲁棒检测数据集：

- [data/yolo_drone_detection_robust](C:/Users/18212/Desktop/ST比赛/data/yolo_drone_detection_robust)

这版主要加入了：

- 背景负样本
- 硬负样本裁剪

### 4.4 第四阶段

进一步加入“空中容易干扰识别”的负样本，形成新的检测数据集：

- [data/air_negatives_raw](C:/Users/18212/Desktop/ST比赛/data/air_negatives_raw)
- [data/yolo_drone_detection_airneg](C:/Users/18212/Desktop/ST比赛/data/yolo_drone_detection_airneg)

这一步补充的目标包括：

- 鸟类
- 直升机
- 电线杆
- 航模
- 滑翔伞

说明：
当前实际公开源抓取到的新增样本里，鸟类和少量直升机补得最多；电线杆、航模、滑翔伞这几类脚本已支持，但公开可直接抓取到的数量还不够理想，后续仍建议继续人工补图。

## 5. 当前训练流程

当前推荐的训练流程已经变成下面这条主线：

### 5.1 训练二分类复核模型

使用数据集：

- [data/cls_dataset_binary_airneg](C:/Users/18212/Desktop/ST比赛/data/cls_dataset_binary_airneg)

训练命令：

```powershell
.\run_train.cmd --data-dir data\cls_dataset_binary_airneg --output-dir outputs\binary_cls_airneg --class-config configs\binary_drone_2cls.json --epochs 8 --batch-size 16 --pretrained
```

导出 ONNX：

```powershell
.\run_export.cmd --checkpoint outputs\binary_cls_airneg\best_model.pt --out outputs\binary_cls_airneg\drone_no_drone.onnx
```

### 5.2 训练 YOLO 基础检测模型

```powershell
.\run_yolo_train.cmd --data configs\drone_detection.yaml --model yolo11n.pt --epochs 20 --imgsz 640 --batch 8 --project outputs\yolo_detect --name drone_binary --device cpu --workers 0
```

### 5.3 构建鲁棒检测数据集

```powershell
.\run_prepare_detection.cmd --source data\yolo_drone_detection --background-dir data\cls_dataset_binary --output data\yolo_drone_detection_robust --train-hard-negatives-per-image 1 --background-crops-per-image 3
```

### 5.4 训练抗误报检测模型

```powershell
.\run_yolo_train.cmd --data data\yolo_drone_detection_robust\data.yaml --model outputs\yolo_detect\quickstart_3e-2\weights\best.pt --epochs 5 --imgsz 640 --batch 8 --project outputs\yolo_detect --name robust_hardneg --device cpu --workers 0
```

### 5.5 加入空中干扰负样本继续训练

```powershell
.\run_download_air_negatives.cmd --output data\air_negatives_raw --per-class 24 --timeout 30
.\run_prepare_detection.cmd --source data\yolo_drone_detection --background-dir data\cls_dataset_binary --extra-negative-dir data\air_negatives_raw --output data\yolo_drone_detection_airneg --train-hard-negatives-per-image 1 --background-crops-per-image 3 --min-crop-size 160
.\run_yolo_train.cmd --data data\yolo_drone_detection_airneg\data.yaml --model outputs\yolo_detect\robust_hardneg-2\weights\best.pt --epochs 5 --imgsz 640 --batch 8 --project outputs\yolo_detect --name airneg_tune --device cpu --workers 0
```

## 6. 当前最推荐运行方式

现在最推荐的实时运行入口是“检测 + 新复核器”组合：

```powershell
cd "C:\Users\18212\Desktop\ST比赛"
.\run_yolo_camera.cmd --weights outputs\yolo_detect\airneg_tune\weights\best.pt --cls-onnx outputs\binary_cls_airneg\drone_no_drone.onnx --cls-labels outputs\binary_cls_airneg\labels.json --conf 0.45 --cls-threshold 0.7 --stable-frames 3 --release-frames 4 --min-box-area-ratio 0.0025
```

如果你后续自己又训练出了新的 YOLO 权重，并且结果保存在外部目录，例如：

- `C:\Users\18212\Desktop\ST\outputs\yolo_detect\airneg_tune-2`

那么当前工程也可以直接调用这个外部 `best.pt`：

```powershell
cd "C:\Users\18212\Desktop\ST比赛"
.\run_yolo_camera.cmd --weights "C:\Users\18212\Desktop\ST\outputs\yolo_detect\airneg_tune-2\weights\best.pt" --cls-onnx outputs\binary_cls_airneg\drone_no_drone.onnx --cls-labels outputs\binary_cls_airneg\labels.json --conf 0.45 --cls-threshold 0.7 --stable-frames 3 --release-frames 4 --min-box-area-ratio 0.0025
```

单图检测命令：

```powershell
.\run_yolo_predict.cmd --source "你的图片路径.jpg" --weights outputs\yolo_detect\airneg_tune\weights\best.pt --conf 0.45
```

如果你要运行外部目录里的 `airneg_tune-2`：

```powershell
.\run_yolo_predict.cmd --source "你的图片路径.jpg" --weights "C:\Users\18212\Desktop\ST\outputs\yolo_detect\airneg_tune-2\weights\best.pt" --conf 0.45
```

导出这版模型的 ONNX：

```powershell
.\run_yolo_export.cmd --weights "C:\Users\18212\Desktop\ST\outputs\yolo_detect\airneg_tune-2\weights\best.pt" --imgsz 640
```

导出完成后，文件通常会出现在：

- `C:\Users\18212\Desktop\ST\outputs\yolo_detect\airneg_tune-2\weights\best.onnx`

如果只想跑简单的二分类实时版：

```powershell
.\run_camera.cmd --onnx outputs\binary_cls_airneg\drone_no_drone.onnx --labels outputs\binary_cls_airneg\labels.json --threshold 0.7 --smoothing 8
```

## 7. 当前结果总结

### 7.1 二分类复核模型

当前 `binary_cls_airneg` 训练结果：

- 验证集准确率：`1.0000`
- 测试集准确率：`1.0000`

说明：
这组数字是在当前本地数据划分上的结果，能说明这版复核器对新增负样本学习得更稳定，但后续仍然应该继续用真实摄像头误报样本做增强。

### 7.2 YOLO 检测模型

当前 `airneg_tune` 验证结果约为：

- `Precision(B) = 0.872`
- `Recall(B) = 0.859`
- `mAP50(B) = 0.905`
- `mAP50-95(B) = 0.522`

说明：
这版模型的重点不是追求单一指标极致，而是提升真实场景下对空中干扰物的抗误报能力。

## 8. 当前工程的重要变化

和项目早期相比，现在已经发生的关键变化有：

1. 删除了第一版四分类模型及其相关旧数据、旧输出和旧流程。
2. 不再以具体无人机机型识别作为当前主线。
3. 当前主线变成 `YOLO 检测 + 二分类复核 + 多帧稳定`。
4. 检测数据中加入了背景负样本、硬负样本和空中干扰负样本。
5. 二分类复核数据中也加入了额外 `no_drone` 干扰样本。
6. 实时脚本默认已经改为优先使用新的 `binary_cls_airneg` 复核器。

## 9. 当前仍然存在的问题

虽然当前版本已经明显比最早原型更实用，但仍然有这些限制：

- 鸟类依然是最强干扰项之一
- 电线杆、航模、滑翔伞的真实样本数量还不够多
- 当前训练环境是 `CPU`，训练速度较慢
- 模型仍然更适合本地原型验证，不是工业级成熟方案

## 10. 下一步建议

后续最有价值的继续优化方向是：

1. 收集你自己摄像头场景下的误报截图，做针对性硬负样本。
2. 继续补鸟类、电线、电线杆、航模、滑翔伞、直升机等真实负样本。
3. 增加远距离小目标无人机样本。
4. 如果要嵌入式部署，优先考虑移植二分类模型，而不是直接移植当前 YOLO。

## 11. 当前文档同步情况

当前已经同步更新的文档：

- [README.md](C:/Users/18212/Desktop/ST比赛/README.md)
- [Progress.md](C:/Users/18212/Desktop/ST比赛/Progress.md)

后续如果训练流程继续变化，优先以这两份文档为准。
