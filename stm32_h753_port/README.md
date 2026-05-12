# STM32H753 移植说明

## 当前结论

你的 `drone_no_drone.onnx` 适合移植到 `STM32H753` 的方式是：

1. 在 `STM32CubeMX + X-CUBE-AI` 中导入 `ONNX`
2. 让 `X-CUBE-AI` 自动生成网络推理代码
3. 再把本目录里的预处理、后处理、判定逻辑接进去

注意：
- 当前这台电脑里只找到了 `X-CUBE-AI` 的仓库包，没有找到 `STM32CubeMX.exe` 或 `stm32ai` 命令行入口。
- 所以我没法在这里替你直接跑出 ST 官方自动生成的 `network.c / network_data.c`。
- 但我已经把 H753 端实际需要的配套 C 代码准备好了。

## 你要导入的模型

优先导入：

- `outputs/binary_cls_airneg/drone_no_drone.onnx`

如果你后面想试量化模型，也可以试：

- `outputs/binary_cls_airneg/tflite_export/drone_no_drone_int8.tflite`

当前更稳的主路线仍然建议先用 `ONNX` 导入。

## CubeMX 里的操作步骤

1. 打开 `STM32CubeMX`
2. 新建 `STM32H753ZI` 或你的开发板工程
3. 配置时钟、串口、摄像头接口
4. 打开 `X-CUBE-AI`
5. 选择 `Add network`
6. 导入：
   - `outputs/binary_cls_airneg/drone_no_drone.onnx`
7. 先点击 `Analyze`
8. 查看：
   - Flash 占用
   - RAM / Activations 占用
   - 是否有不支持算子
9. 如果能通过，再点击 `Generate Code`

生成后你通常会得到类似这些文件：

- `app_x-cube-ai.c`
- `app_x-cube-ai.h`
- `network.c`
- `network.h`
- `network_data.c`
- `network_data.h`

## 你接下来要移植的文件

把本目录里这些文件加入你的 STM32 工程：

- `drone_preprocess.c`
- `drone_preprocess.h`
- `drone_postprocess.c`
- `drone_postprocess.h`
- `drone_labels.h`

## 你的板端识别流程

1. 摄像头采集一帧 RGB 图像
2. 缩放到 `224x224`
3. 调 `drone_preprocess_rgb888_to_chw_f32()`
4. 把输出喂给 `X-CUBE-AI` 生成的网络输入
5. 跑推理
6. 调 `drone_postprocess_from_logits()`
7. 得到最终类别和概率

## 输入输出约定

当前按训练模型的约定：

- 输入尺寸：`224 x 224`
- 通道：`RGB`
- 布局：`CHW`
- 归一化：
  - mean = `[0.485, 0.456, 0.406]`
  - std = `[0.229, 0.224, 0.225]`

输出是 2 个 logits：

- `0 = drone`
- `1 = no_drone`

## 建议的运行策略

为了减少误报，建议板端不要单帧直接报警，而是：

1. 如果 `drone_prob >= 0.75`，记为一帧命中
2. 连续 `3` 帧命中，才真正输出 `drone`
3. 否则输出 `no_drone`

## 你现在最该做的事

1. 在你本机打开 `CubeMX`
2. 用 `drone_no_drone.onnx` 做 `Analyze`
3. 如果分析能通过，再 `Generate Code`
4. 把生成出来的 `network*.c/h` 和本目录代码接起来

如果你把生成后的 `network.h`、`app_x-cube-ai.c` 贴给我，我可以继续帮你把调用部分改成能直接编译的版本。

