# 无人机识别项目 README

## 1. 项目概况

这是一个可以在本地电脑上运行的轻量化无人机识别项目，当前工程包含两条主要路线：

- `drone / no_drone` 二分类模型
- `YOLO11n` 轻量目标检测模型

目前项目已经从“整帧分类”升级为“检测 + 二分类复核”的实时方案，更适合真实摄像头场景。

## 2. 当前跑得最好的模型

这里要分成两种“最好”。

### 2.1 纯 YOLO 检测指标最好的模型

如果只看原始 YOLO 检测验证指标，目前工程里表现最好的轻量检测模型是：

- [outputs/yolo_detect/quickstart_3e-2/weights/best.pt](C:/Users/18212/Desktop/ST比赛/outputs/yolo_detect/quickstart_3e-2/weights/best.pt)
- [outputs/yolo_detect/quickstart_3e-2/weights/best.onnx](C:/Users/18212/Desktop/ST比赛/outputs/yolo_detect/quickstart_3e-2/weights/best.onnx)

对应训练结果大约为：

- `Precision(B) = 0.917`
- `Recall(B) = 0.824`
- `mAP50(B) = 0.879`
- `mAP50-95(B) = 0.490`

这说明它在“检测无人机”这件事上已经不错，但它的原始检测数据集几乎没有背景负样本，所以抗误报能力一般。

### 2.2 实际使用时综合效果最好的模型

如果看真实摄像头使用体验和抗误报能力，目前工程里更推荐的是：

- [outputs/yolo_detect/airneg_tune/weights/best.pt](C:/Users/18212/Desktop/ST比赛/outputs/yolo_detect/airneg_tune/weights/best.pt)
- [outputs/yolo_detect/airneg_tune/weights/best.onnx](C:/Users/18212/Desktop/ST比赛/outputs/yolo_detect/airneg_tune/weights/best.onnx)
- 配合二分类复核模型：
  - [outputs/binary_cls_airneg/drone_no_drone.onnx](C:/Users/18212/Desktop/ST比赛/outputs/binary_cls_airneg/drone_no_drone.onnx)
  - [outputs/binary_cls_airneg/labels.json](C:/Users/18212/Desktop/ST比赛/outputs/binary_cls_airneg/labels.json)

原因是这套方案额外做了：

- 背景负样本训练
- 硬负样本训练
- 空中干扰负样本训练
- 二分类复核
- 多帧确认
- 最小目标面积过滤

这一版是在 `robust_hardneg-2` 的基础上，进一步加入了鸟类、直升机等空中干扰负样本后继续微调得到的，当前验证结果约为：

- `Precision(B) = 0.872`
- `Recall(B) = 0.859`
- `mAP50(B) = 0.905`
- `mAP50-95(B) = 0.522`

因此它更适合你现在的真实使用需求，也更不容易把眼睛、脸部、小高对比区域误报成无人机。

### 2.3 一句话结论

- 只看纯检测指标：`quickstart_3e-2`
- 看实际鲁棒性和摄像头体验：`airneg_tune + binary_cls_airneg` 最好

## 3. 当前推荐使用规则

### 3.1 如果你现在只是想“直接跑起来”

优先使用下面这条命令：

```powershell
.\run_yolo_camera.cmd --weights outputs\yolo_detect\airneg_tune\weights\best.pt --cls-onnx outputs\binary_cls_airneg\drone_no_drone.onnx --cls-labels outputs\binary_cls_airneg\labels.json --conf 0.45 --cls-threshold 0.7 --stable-frames 3 --release-frames 4 --min-box-area-ratio 0.0025
```

这是当前项目里最推荐的实时识别入口。

### 3.1.1 如果你最新训练结果保存在外部目录 `airneg_tune-2`

如果你新跑的 `epoch-30` 结果保存在：

- `C:\Users\18212\Desktop\ST\outputs\yolo_detect\airneg_tune-2`

那你可以直接用这个目录下的 `weights\best.pt` 运行，而不需要先把文件拷回当前工程。

实时识别：

```powershell
cd "C:\Users\18212\Desktop\ST比赛"
.\run_yolo_camera.cmd --weights outputs\yolo_detect\airneg_tune-2\weights\best.pt --cls-onnx outputs\binary_cls_airneg\drone_no_drone.onnx --cls-labels outputs\binary_cls_airneg\labels.json --conf 0.45 --cls-threshold 0.7 --stable-frames 3 --release-frames 4 --min-box-area-ratio 0.0025
```

单图检测：

```powershell
.\run_yolo_predict.cmd --source "你的图片路径.jpg" --weights "C:\Users\18212\Desktop\ST比赛\outputs\yolo_detect\airneg_tune-2\weights\best.pt" --conf 0.45
```

导出 ONNX：

```powershell
.\run_yolo_export.cmd --weights "C:\Users\18212\Desktop\ST比赛\outputs\yolo_detect\airneg_tune-2\weights\best.pt" --imgsz 640
```

导出完成后，ONNX 一般会在：

- `C:\Users\18212\Desktop\ST\outputs\yolo_detect\airneg_tune-2\weights\best.onnx`

说明：

- 平时直接运行，优先用 `best.pt`
- 如果你想继续接着训练，再考虑 `last.pt`
- 这版 `airneg_tune-2` 目前是你个人新训练出的外部结果，不自动替换仓库里默认推荐的 `airneg_tune`

### 3.2 如果你只想检测一张图片

推荐用：

```powershell
.\run_yolo_predict.cmd --source "你的图片路径.jpg" --weights outputs\yolo_detect\airneg_tune\weights\best.pt --conf 0.45
```

如果你明确想测试“纯 YOLO 指标最好”的那一版，也可以改成：

```powershell
.\run_yolo_predict.cmd --source "你的图片路径.jpg" --weights outputs\yolo_detect\quickstart_3e-2\weights\best.pt --conf 0.25
```

### 3.3 如果你只想跑更简单的二分类版本

可以用：

```powershell
.\run_camera.cmd --onnx outputs\binary_cls\drone_no_drone.onnx --labels outputs\binary_cls\labels.json --threshold 0.7 --smoothing 8
```

但要注意，这个版本不会画检测框，也更容易受整帧背景影响。

### 3.4 如果你想重新训练模型

二分类训练：

```powershell
.\run_train.cmd --data-dir data\cls_dataset_binary --output-dir outputs\binary_cls --class-config configs\binary_drone_2cls.json --epochs 8 --batch-size 16 --pretrained
```

加入空中干扰负样本后的二分类复核训练：

```powershell
.\run_train.cmd --data-dir data\cls_dataset_binary_airneg --output-dir outputs\binary_cls_airneg --class-config configs\binary_drone_2cls.json --epochs 8 --batch-size 16 --pretrained
.\run_export.cmd --checkpoint outputs\binary_cls_airneg\best_model.pt --out outputs\binary_cls_airneg\drone_no_drone.onnx
```

YOLO 原始检测训练：

```powershell
.\run_yolo_train.cmd --data configs\drone_detection.yaml --model yolo11n.pt --epochs 20 --imgsz 640 --batch 8 --project outputs\yolo_detect --name drone_binary --device cpu --workers 0
```

YOLO 抗误报微调训练：

```powershell
.\run_prepare_detection.cmd --source data\yolo_drone_detection --background-dir data\cls_dataset_binary --output data\yolo_drone_detection_robust --train-hard-negatives-per-image 1 --background-crops-per-image 3
.\run_yolo_train.cmd --data data\yolo_drone_detection_robust\data.yaml --model outputs\yolo_detect\quickstart_3e-2\weights\best.pt --epochs 5 --imgsz 640 --batch 8 --project outputs\yolo_detect --name robust_hardneg --device cpu --workers 0
```

YOLO 加入空中干扰负样本后的继续训练：

```powershell
.\run_download_air_negatives.cmd --output data\air_negatives_raw --per-class 24 --timeout 30

.\run_prepare_detection.cmd --source data\yolo_drone_detection --background-dir data\cls_dataset_binary --extra-negative-dir data\air_negatives_raw --output data\yolo_drone_detection_airneg --train-hard-negatives-per-image 1 --background-crops-per-image 3 --min-crop-size 160

.\run_yolo_train.cmd --data data\yolo_drone_detection_airneg\data.yaml --model outputs\yolo_detect\robust_hardneg-2\weights\best.pt --epochs 5 --imgsz 640 --batch 8 --project outputs\yolo_detect --name airneg_tune --device cpu --workers 0
```

## 4. 项目完整流程

本项目是按下面这条路线逐步做出来的。

### 第 1 步：确定目标

目标不是做超大模型，而是做一套：

- 本地可运行
- 轻量
- 可训练
- 可演示
- 可继续迭代

### 第 2 步：准备二分类数据

当前保留并继续使用的是 `drone / no_drone` 二分类数据集，整理后位于：

- `data\cls_dataset_binary`
- `data\cls_dataset_binary_airneg`

目的：

- 让模型先稳定学会“是不是无人机”
- 降低任务难度
- 为后续检测复核做准备

### 第 3 步：训练二分类模型

使用 `MobileNetV3-Small` 训练 `drone / no_drone` 二分类模型，并导出 ONNX。

目的：

- 得到一版轻量、可本地部署的复核模型
- 为后续实时检测系统提供第二道判断

### 第 4 步：发现整帧分类不适合复杂实时场景

实际测试发现整帧分类容易受背景干扰。

目的：

- 明确需要从“整帧分类”升级到“目标检测”

### 第 5 步：引入 YOLO11n 轻量检测

使用 `YOLO11n` 训练无人机检测模型。

目的：

- 让模型先找到“画面中哪里像无人机”
- 更适合小目标和复杂背景

### 第 6 步：发现误报问题并增加鲁棒训练

实际使用时发现，模型会把眼睛、脸部、小黑点等误报为无人机。

为此加入了：

- 背景负样本
- 硬负样本
- 鲁棒检测数据集 `data\yolo_drone_detection_robust`

目的：

- 降低误报
- 提高真实场景稳定性

### 第 6.5 步：加入空中干扰负样本继续微调

在上一版鲁棒检测集的基础上，又额外加入了鸟类、直升机等空中干扰负样本，新的数据和权重位于：

- `data\air_negatives_raw`
- `data\yolo_drone_detection_airneg`
- `outputs\yolo_detect\airneg_tune`

目的：

- 进一步降低把空中目标误判成无人机的概率
- 让模型更适应真实天空背景

### 第 7 步：做成“检测 + 二分类复核”

当前实时方案是：

1. YOLO 检测候选框
2. 二分类模型复核框内内容
3. 连续多帧确认后再显示为 `drone`

目的：

- 让检测更稳
- 拦截假阳性
- 提升实战效果

## 5. 数据集说明

### 5.1 分类数据

当前保留的分类数据：

- `data\cls_dataset_binary`

### 5.2 检测数据

原始检测数据：

- `data\yolo_drone_detection`

鲁棒检测数据：

- `data\yolo_drone_detection_robust`

加入空中干扰负样本后的检测数据：

- `data\air_negatives_raw`
- `data\yolo_drone_detection_airneg`

鲁棒版相对原始版额外增加了大量负样本，因此更适合真实摄像头场景。

## 6. 文件作用

- [train.py](C:/Users/18212/Desktop/ST比赛/train.py:1)
  训练分类模型

- [predict.py](C:/Users/18212/Desktop/ST比赛/predict.py:1)
  单图分类推理

- [webcam_realtime.py](C:/Users/18212/Desktop/ST比赛/webcam_realtime.py:1)
  分类版实时识别

- [train_yolo.py](C:/Users/18212/Desktop/ST比赛/train_yolo.py:1)
  训练 YOLO 检测模型

- [predict_yolo.py](C:/Users/18212/Desktop/ST比赛/predict_yolo.py:1)
  单图 YOLO 检测

- [webcam_yolo.py](C:/Users/18212/Desktop/ST比赛/webcam_yolo.py:1)
  检测 + 二分类复核版实时识别

- [prepare_dataset.py](C:/Users/18212/Desktop/ST比赛/prepare_dataset.py:1)
  分类数据整理

- [prepare_detection_dataset.py](C:/Users/18212/Desktop/ST比赛/prepare_detection_dataset.py:1)
  构建鲁棒检测数据集

## 7. 模型文件位置

二分类模型：

- [outputs/binary_cls/best_model.pt](C:/Users/18212/Desktop/ST比赛/outputs/binary_cls/best_model.pt)
- [outputs/binary_cls/drone_no_drone.onnx](C:/Users/18212/Desktop/ST比赛/outputs/binary_cls/drone_no_drone.onnx)
- [outputs/binary_cls_airneg/best_model.pt](C:/Users/18212/Desktop/ST比赛/outputs/binary_cls_airneg/best_model.pt)
- [outputs/binary_cls_airneg/drone_no_drone.onnx](C:/Users/18212/Desktop/ST比赛/outputs/binary_cls_airneg/drone_no_drone.onnx)

纯检测指标最好的一版：

- [outputs/yolo_detect/quickstart_3e-2/weights/best.pt](C:/Users/18212/Desktop/ST比赛/outputs/yolo_detect/quickstart_3e-2/weights/best.pt)
- [outputs/yolo_detect/quickstart_3e-2/weights/best.onnx](C:/Users/18212/Desktop/ST比赛/outputs/yolo_detect/quickstart_3e-2/weights/best.onnx)

综合实际使用更推荐的一版：

- [outputs/yolo_detect/airneg_tune/weights/best.pt](C:/Users/18212/Desktop/ST比赛/outputs/yolo_detect/airneg_tune/weights/best.pt)
- [outputs/yolo_detect/airneg_tune/weights/best.onnx](C:/Users/18212/Desktop/ST比赛/outputs/yolo_detect/airneg_tune/weights/best.onnx)

## 8. 使用注意事项

- 所有命令都建议在项目根目录执行：

```powershell
cd "C:\Users\18212\Desktop\ST比赛"
```

- 路径里如果有空格，一定加双引号
- 你的电脑当前是 `CPU` 训练，因此 YOLO 训练会比较慢
- 平时直接运行时，优先使用 `best.pt`
- 想继续接着训练时，再考虑 `last.pt`
- 如果只是想看效果，优先用 `run_yolo_camera.cmd`
- 如果想做嵌入式分析，优先用 `ONNX`

## 9. 最常用命令汇总

进入目录：

```powershell
cd "C:\Users\18212\Desktop\ST比赛"
```

当前最推荐的实时识别命令：

```powershell
.\run_yolo_camera.cmd --weights outputs\yolo_detect\airneg_tune\weights\best.pt --cls-onnx outputs\binary_cls_airneg\drone_no_drone.onnx --cls-labels outputs\binary_cls_airneg\labels.json --conf 0.45 --cls-threshold 0.7 --stable-frames 3 --release-frames 4 --min-box-area-ratio 0.0025
```

如果你要运行自己新训练在外部目录的 `airneg_tune-2`：

```powershell
.\run_yolo_camera.cmd --weights "C:\Users\18212\Desktop\ST比赛\outputs\yolo_detect\airneg_tune-2\weights\best.pt" --cls-onnx outputs\binary_cls_airneg\drone_no_drone.onnx --cls-labels outputs\binary_cls_airneg\labels.json --conf 0.45 --cls-threshold 0.7 --stable-frames 3 --release-frames 4 --min-box-area-ratio 0.0025
```

单图检测：

```powershell
.\run_yolo_predict.cmd --source "你的图片路径.jpg" --weights outputs\yolo_detect\airneg_tune\weights\best.pt --conf 0.45
```

如果你要检测 `airneg_tune-2`：

```powershell
.\run_yolo_predict.cmd --source "你的图片路径.jpg" --weights "C:\Users\18212\Desktop\ST\outputs\yolo_detect\airneg_tune-2\weights\best.pt" --conf 0.45
```

导出 `airneg_tune-2` 的 ONNX：

```powershell
.\run_yolo_export.cmd --weights "C:\Users\18212\Desktop\ST比赛\outputs\yolo_detect\airneg_tune-2\weights\best.pt" --imgsz 640
```

二分类实时识别：

```powershell
.\run_camera.cmd --onnx outputs\binary_cls_airneg\drone_no_drone.onnx --labels outputs\binary_cls_airneg\labels.json --threshold 0.7 --smoothing 8
```

重新训练 YOLO：

```powershell
.\run_yolo_train.cmd --data configs\drone_detection.yaml --model yolo11n.pt --epochs 20 --imgsz 640 --batch 8 --project outputs\yolo_detect --name drone_binary --device cpu --workers 0
```
