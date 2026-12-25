# Tesla V100 加速 · ComfyUI 节点

[English](README.md)

给 NVIDIA Tesla V100（Volta，sm_70）用的 ComfyUI 加速节点，加快 Qwen Image、Qwen Image 2.1、Qwen Rapid 和 MiniMax-H3 图生视频。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-zh-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/speed-zh-light.svg">
  <img alt="Tesla V100 32GB 加速前后耗时" src="docs/images/speed-zh-light.svg" width="480">
</picture>

| 任务 | 加速前 | 加速后 | 画质 |
| --- | ---: | ---: | --- |
| Qwen Image 2.1 图像编辑 | 43.51 秒 | 23.53 秒 | 肉眼几乎看不出差别（PSNR 42.7 dB）。 |
| MiniMax-H3 5 秒视频 | 197.3 秒 | 125.5 秒 | 比之前更接近 FP32 全精度。相同 seed 下画面可能略有不同。 |
| Qwen Rapid | 92.1 秒 | 64.7 秒 | 画面正常，没有 NaN 或黑图。 |

加速前分别是：Qwen Image 2.1 编辑用 FP16，MiniMax-H3 用 ComfyUI 0.38 加 FP16/FP32 补丁，Qwen Rapid 用 FP32。完整表格见 [docs/benchmarks.md](docs/benchmarks.md)。

<!-- H3: 若节点最终数字不是 197.3 秒 → 125.5 秒，改这一行和柱状图 -->
<!-- H3: 图片 docs/images/h3* -->

## 安装

尚未上架 ComfyUI Manager，先用 git clone 安装。<!-- ComfyUI Manager：上架后搜索 Tesla V100 Speed-up。 -->

克隆到 `ComfyUI/custom_nodes`，再重启 ComfyUI：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/lotus0000/ComfyUI-Qwen-V100-MixedPrecision.git
```

无需额外安装 Python 依赖。

## 用法

### Qwen Image 2.1 图像编辑

加载模型（FP16 计算） → 可选 LoRA → `Qwen Image 2.1 Cache` → **Qwen Image 2.1 TeaCache (V100)** → KSampler

把 `Text Encode Qwen Image 2.1` 换成 **`Text Encode Qwen Image 2.1 (Fast V100)`**。`skip_negative=true` 用于 `cfg=1.0`；若 `cfg > 1.0`，把 `skip_negative` 设为 `false`。只有纯 FP16 出现 NaN、Inf 或黑图时，才在 LoRA 之后、`Qwen Image 2.1 Cache` 之前插入 **`Qwen V100 Mixed Precision`**。

### MiniMax-H3 图生视频

加载模型 → 可选 LoRA → **MiniMax-H3 V100 Speed-up** → KSampler

输入 MODEL，输出 MODEL。保持 `enabled` 打开。不用手动编译。

### Qwen Rapid / Qwen Image

加载模型 → 可选 LoRA → **Qwen V100 Mixed Precision** → KSampler

不要再接一个设成 `fp16` 的 `ModelComputeDtype`。

<!-- H3: 等 example_workflows/ 合并后再取消注释
示例工作流可在 ComfyUI 的工作流模板中找到：`example_workflows/qwen_image_21_edit.json` 和 `example_workflows/minimax_h3_image_to_video.json`。
-->

## 会改动 ComfyUI 吗？

不改 ComfyUI 本体，也不改模型文件。关闭节点把 `enabled` 设为 `false`；快速编码把 `skip_negative` 设为 `false`。非 `sm_70` 显卡上，混合精度会报错，MiniMax-H3 加速会跳过并原样输出模型。

## 环境和限制

仅在 Linux 的 Tesla V100 32GB 上测过（MiniMax-H3 数据来自 ComfyUI 0.38）。未测：16GB 显卡、Titan V、Windows。Qwen Image 2.1 需要 ComfyUI 0.37.0 及以上。CUDA 13 已不再支持 `sm_70`。

完整测试数据和条件见 [docs/benchmarks.md](docs/benchmarks.md)。原理和全部节点参数见 [docs/how-it-works.md](docs/how-it-works.md)（英文）。

## 许可证和致谢

本项目采用与 ComfyUI 相同的 [GPL-3.0](LICENSE)。节点会导入 ComfyUI。

- [ComfyUI](https://github.com/Comfy-Org/ComfyUI)，GPL-3.0
- [TeaCache](https://github.com/ali-vilab/TeaCache)，Apache-2.0
- [ComfyUI-TeaCache](https://github.com/welltop-cn/ComfyUI-TeaCache)，Apache-2.0
- [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF)，Apache-2.0
- [llama.cpp](https://github.com/ggml-org/llama.cpp) / GGML，MIT

有帮助的话，欢迎点个 Star。
