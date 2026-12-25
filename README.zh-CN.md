# Tesla V100 加速 · ComfyUI 节点

[English](README.md)

给 NVIDIA Tesla V100（Volta，sm_70）用的 ComfyUI 加速节点，加快 MiniMax-H3 图生视频、Qwen Image、Qwen Image 2.1 和 Qwen Rapid。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-zh-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/speed-zh-light.svg">
  <img alt="Tesla V100 32GB 加速前后耗时" src="docs/images/speed-zh-light.svg" width="480">
</picture>

| 任务 | 加速前 | 加速后 | 画质 |
| --- | ---: | ---: | --- |
| MiniMax-H3 5 秒视频 | 590&nbsp;秒 | 127&nbsp;秒 | 与 FP32 全精度的接近程度不输原版 ComfyUI（PSNR 38.2 dB，原版 36.9 dB），但不是逐位相同。 |
| Qwen Image 2.1 图像编辑 | 43.51&nbsp;秒 | 23.53&nbsp;秒 | 肉眼几乎看不出差别（PSNR 42.7 dB）。 |
| Qwen Rapid | 92.1&nbsp;秒 | 64.7&nbsp;秒 | 画面正常，没有 NaN 或黑图。 |

加速前分别是：MiniMax-H3 用原版 ComfyUI 0.38.0（在这张卡上默认按 FP32 计算），Qwen Image 2.1 编辑用 FP16，Qwen Rapid 用 FP32。完整表格见 [docs/benchmarks.md](docs/benchmarks.md)。

同一段 MiniMax-H3 视频，相同 seed，左边不用节点，右边使用节点（[带声音的 MP4](docs/images/h3_comparison.mp4)）：

![红色蒸汽火车：左边不用节点 590 秒，右边使用节点 127 秒](docs/images/h3_comparison.webp)

## 安装

尚未上架 ComfyUI Manager，先用 git clone 安装。<!-- ComfyUI Manager：上架后搜索 Tesla V100 Speed-up。 -->

克隆到 `ComfyUI/custom_nodes`，再重启 ComfyUI：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/lotus0000/ComfyUI-Qwen-V100-MixedPrecision.git
```

本节点包无需额外安装 Python 依赖，也不需要编译器。使用 GGUF 格式的 MiniMax-H3 时，还要安装 [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) 及其 `requirements.txt`。

## 用法

### MiniMax-H3 图生视频

Unet Loader (GGUF) → 可选 LoRA → **MiniMax-H3 V100 Speed-up** → `BasicGuider` 和 `BasicScheduler` → `SamplerCustomAdvanced`

节点接在最后一个 LoRA 之后。输入 MODEL，输出 MODEL。保持 `enabled` 打开。第一次生成时会自动编译 CUDA 内核，约 2 秒，只需一次。请使用 Q4_K_M 的 GGUF 文件，上面的数据就是用它测的。

### Qwen Image 2.1 图像编辑

加载模型（FP16 计算） → 可选 LoRA → `Qwen Image 2.1 Cache` → **Qwen Image 2.1 TeaCache (V100)** → KSampler

把 `Text Encode Qwen Image 2.1` 换成 **`Text Encode Qwen Image 2.1 (Fast V100)`**。`skip_negative=true` 用于 `cfg=1.0`；若 `cfg > 1.0`，把 `skip_negative` 设为 `false`。只有纯 FP16 出现 NaN、Inf 或黑图时，才在 LoRA 之后、`Qwen Image 2.1 Cache` 之前插入 **`Qwen V100 Mixed Precision`**。

### Qwen Rapid / Qwen Image

加载模型 → 可选 LoRA → **Qwen V100 Mixed Precision** → KSampler

不要再接一个设成 `fp16` 的 `ModelComputeDtype`。

### 示例工作流

在 ComfyUI 里打开 Templates（模板）→ ComfyUI-Qwen-V100-MixedPrecision。文件是 `example_workflows/minimax_h3_image_to_video.json` 和 `example_workflows/qwen_image_21_edit.json`，里面的说明写有模型下载链接。

## 会改动 ComfyUI 吗？

不改 ComfyUI 本体，也不改模型文件。关闭节点把 `enabled` 设为 `false`；快速编码把 `skip_negative` 设为 `false`。非 `sm_70` 显卡上，混合精度会报错，MiniMax-H3 加速会跳过并原样输出模型。

## 环境和限制

仅在 Linux 的一张 Tesla V100-PCIE-32GB 上测过。MiniMax-H3 节点在 ComfyUI 0.38.0 和 0.50.0、CUDA 12.6 版 PyTorch（cu126）上测过。未测：16GB 显卡、SXM2 显卡、Titan V、Windows。在 Windows 上，MiniMax-H3 节点会原样输出模型。Qwen Image 2.1 需要 ComfyUI 0.37.0 及以上。CUDA 13 已不再支持 `sm_70`。

完整测试数据和条件见 [docs/benchmarks.md](docs/benchmarks.md)。原理和全部节点参数见 [docs/how-it-works.md](docs/how-it-works.md)（英文）。

## 许可证和致谢

本项目采用与 ComfyUI 相同的 [GPL-3.0](LICENSE)。节点会导入 ComfyUI。

- [ComfyUI](https://github.com/Comfy-Org/ComfyUI)，GPL-3.0
- [TeaCache](https://github.com/ali-vilab/TeaCache)，Apache-2.0
- [ComfyUI-TeaCache](https://github.com/welltop-cn/ComfyUI-TeaCache)，Apache-2.0
- [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF)，Apache-2.0
- [llama.cpp](https://github.com/ggml-org/llama.cpp) / GGML，MIT

有帮助的话，欢迎点个 Star。
