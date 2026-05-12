# XIAO ESP32-S3 Sense 部署说明

## 1. 当前应该用哪个模型

XIAO ESP32-S3 Sense 更适合部署当前的二分类模型，而不是 YOLO 检测模型。

- 推荐模型源文件：
  - `outputs/binary_cls_airneg/drone_no_drone.onnx`
- 已导出的 TFLite 文件：
  - `outputs/binary_cls_airneg/tflite_export/drone_no_drone_dynamic_range_quant.tflite`
  - `outputs/binary_cls_airneg/tflite_export/drone_no_drone_float32.tflite`
  - `outputs/binary_cls_airneg/tflite_export/drone_no_drone_float16.tflite`
- 已生成的模型头文件：
  - `outputs/binary_cls_airneg/tflite_export/drone_no_drone_model.h`

说明：
- `dynamic_range_quant.tflite` 体积最小，当前约 `1.7 MB`，优先尝试。
- 如果你的 TFLite Micro 工程出现量化算子兼容问题，再退回 `float32.tflite`。
- 标签顺序为：
  - `0 = drone`
  - `1 = no_drone`

## 2. 一键重新导出

在项目根目录执行：

```powershell
cd "C:\Users\18212\Desktop\ST比赛"
.\run_export_tflite.cmd --onnx outputs\binary_cls_airneg\drone_no_drone.onnx --dataset-dir data\cls_dataset_binary_airneg\train --output-dir outputs\binary_cls_airneg\tflite_export --num-calibration 32 --prefer dynamic
```

导出后最常用的文件是：

- `outputs/binary_cls_airneg/tflite_export/drone_no_drone_dynamic_range_quant.tflite`
- `outputs/binary_cls_airneg/tflite_export/drone_no_drone_model.h`

## 3. 部署方式

最推荐的是 `ESP-IDF + esp-tflite-micro`。

原因：
- XIAO ESP32-S3 Sense 官方规格带 `8MB PSRAM + 8MB Flash`，适合跑轻量 TFLite Micro 分类模型。
- 它自带摄像头和数字麦克风，适合你的视觉识别项目继续扩展。

## 4. 上板流程

### 4.1 安装环境

1. 安装 Arduino ESP32 开发环境或 ESP-IDF。
2. 如果你走 ESP-IDF，建议使用 Espressif 的 `esp-tflite-micro` 组件。
3. 板卡选择 `XIAO_ESP32S3`。

### 4.2 准备模型

你有两种放模型的方式：

1. 直接把 `.tflite` 放进工程，再转成数组。
2. 直接使用当前已经生成好的：

```text
outputs/binary_cls_airneg/tflite_export/drone_no_drone_model.h
```

更省事的是第 2 种。

### 4.3 摄像头输入

当前模型训练时的输入规范是：

- 尺寸：`224 x 224`
- 通道：`RGB`
- 输入范围：`0.0 ~ 1.0`
- 归一化：
  - mean = `[0.485, 0.456, 0.406]`
  - std = `[0.229, 0.224, 0.225]`

所以你在板端要做这几步：

1. 从摄像头取一帧。
2. resize 到 `224x224`。
3. 转成 `RGB`。
4. 每个像素先除以 `255.0`。
5. 再做 `(x - mean) / std`。
6. 送入 TFLite 模型。

## 5. 推理输出逻辑

模型输出 2 个 logit：

- `index 0 -> drone`
- `index 1 -> no_drone`

板端逻辑建议：

1. 读取两个输出值。
2. 做 softmax。
3. 如果 `drone` 概率大于阈值，例如 `0.75`，判为无人机。
4. 连续 `3` 帧都满足，再真正输出 `drone`。
5. 否则输出 `no_drone`。

## 6. 你现在不建议上板的模型

当前不建议直接放到 XIAO ESP32-S3 Sense 上的模型：

- `outputs/yolo_detect/airneg_tune/weights/best.pt`
- `outputs/yolo_detect/airneg_tune/weights/best.onnx`

原因：
- 这是检测模型，不是轻量分类模型。
- 需要框选、后处理、NMS，板端负担明显更重。
- 对当前 XIAO ESP32-S3 Sense 来说，实际落地成本和时延都不划算。

## 7. 结论

如果你的目标是“把现在这个加了负样本训练的模型上到 XIAO ESP32-S3 Sense”：

- 可以做。
- 但应该上的是 `binary_cls_airneg` 二分类模型。
- 当前已经给你准备好了 TFLite 文件和模型头文件。
- 不建议把 YOLO 检测模型直接搬到这块板子上。

