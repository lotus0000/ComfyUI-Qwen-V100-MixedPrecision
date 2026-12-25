# Tesla V100 加速 · ComfyUI 节点

[English](README.md)

给 ComfyUI 用的节点，让 NVIDIA Tesla V100（Volta，sm_70）跑 Qwen Image、Qwen Image 2.1、Qwen Rapid，以及 MiniMax-H3 图生视频更快。

![Tesla V100 32GB 加速前后耗时](docs/images/speed-zh.svg)

| 任务 | 加速前 | 加速后 | 画面 |
| --- | ---: | ---: | --- |
| Qwen Image 2.1 编辑 | 43.51 秒 | 23.53 秒 | 很难看出差别（42.7 dB PSNR）。 |
| MiniMax-H3 5 秒视频 | 197.3 秒 | 125.5 秒 | 比以前更接近完整精度。同一 seed 可能略有不同。 |
| Qwen Rapid | 92.1 秒 | 64.7 秒 | 画面正常，没有 NaN 或黑图。 |

<!-- H3: 若节点最终数字不是 197.3 秒 → 125.5 秒，改这一行和柱状图 -->
<!-- H3: 图片 docs/images/h3* -->

## 安装

还没上架 ComfyUI Manager 之前，先用 git clone 安装。<!-- ComfyUI Manager：上架后搜索 Tesla V100 Speed-up。 -->

克隆到 `ComfyUI/custom_nodes`，再重启 ComfyUI：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/lotus0000/ComfyUI-Qwen-V100-MixedPrecision.git
```

不用再装别的 Python 包。

## 用法

**Qwen Image 2.1 编辑。**

加载模型（FP16） → LoRA → QwenImage21Cache → **Qwen Image 2.1 TeaCache (V100)** → KSampler

把 `Text Encode Qwen Image 2.1` 换成 `Text Encode Qwen Image 2.1 (Fast V100)`。只有纯 FP16 出现 NaN、Inf 或黑图时，再加 `Qwen V100 Mixed Precision`。

**MiniMax-H3 图生视频。**

加载模型 → LoRA → **MiniMax-H3 V100 Speed-up** → KSampler

MODEL 进，MODEL 出。`enabled` 保持打开。不用编译。
<!-- H3: 示例工作流 example_workflows/minimax_h3_image_to_video.json -->

**Qwen Rapid / Qwen Image。**

加载模型 → LoRA → **Qwen V100 Mixed Precision** → KSampler

不要再加一个把计算精度设成 fp16 的 `ModelComputeDtype`。

ComfyUI 会把示例工作流列在模板里：`example_workflows/qwen_image_21_edit.json` 和 `example_workflows/minimax_h3_image_to_video.json`。

## 不改什么

节点不改 ComfyUI 核心，也不改你的模型文件。关掉某个节点用它自己的 `enabled`；快速编码把 `skip_negative` 设为 false。不是 sm_70 的显卡上，混合精度会直接报错，MiniMax-H3 加速保持关闭。

## 环境和限制

只在一台 Linux 上的 Tesla V100 32GB 测过。MiniMax-H3 的数字是在 ComfyUI 0.38 上测的。没测过：16GB 显卡、Titan V、Windows。Qwen Image 2.1 需要 ComfyUI 0.37.0 或更新。CUDA 13 已经不再支持 sm_70。

完整表格和测试条件见 [docs/benchmarks.md](docs/benchmarks.md)。原理和全部节点输入见 [docs/how-it-works.md](docs/how-it-works.md)。

## 许可证和致谢

本项目使用 [GPL-3.0](LICENSE)，和 ComfyUI 相同。节点会 import ComfyUI。

- [ComfyUI](https://github.com/comfyanonymous/ComfyUI)，GPL-3.0
- [TeaCache](https://github.com/ali-vilab/TeaCache)，Apache-2.0
- [ComfyUI-TeaCache](https://github.com/welltop-cn/ComfyUI-TeaCache)，Apache-2.0
- [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF)，Apache-2.0
- [llama.cpp](https://github.com/ggerganov/llama.cpp) / GGML，MIT

点个 star，其他 V100 用户更容易搜到。
