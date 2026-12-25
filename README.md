# Tesla V100 Speed-up for ComfyUI

[简体中文](README.zh-CN.md)

Custom nodes that make Qwen Image, Qwen Image 2.1, Qwen Rapid, and MiniMax-H3 image to video faster in ComfyUI on an NVIDIA Tesla V100 (Volta, sm_70).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/speed-light.svg">
  <img alt="Before and after times on a Tesla V100 32GB" src="docs/images/speed-light.svg" width="480">
</picture>

| Work | Before | After | Picture |
| --- | ---: | ---: | --- |
| Qwen Image 2.1 edit | 43.51 s | 23.53 s | Hard to tell apart (42.7 dB PSNR). |
| MiniMax-H3 5-second clip | 197.3 s | 125.5 s | Closer to full precision than before. The same seed can look slightly different. |
| Qwen Rapid | 92.1 s | 64.7 s | Normal picture, no NaN or black output. |

Before is FP16 for Qwen Image 2.1 edit, ComfyUI 0.38 with the FP16/FP32 patch for MiniMax-H3, and FP32 for Qwen Rapid. Full tables: [docs/benchmarks.md](docs/benchmarks.md).

<!-- H3: replace the MiniMax-H3 row and the chart if the node's final numbers differ from 197.3 s → 125.5 s -->
<!-- H3: picture docs/images/h3* -->

## Install

Until this pack is listed in ComfyUI Manager, install with git clone. <!-- ComfyUI Manager: search for Tesla V100 Speed-up after it is listed. -->

Clone into `ComfyUI/custom_nodes` and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/lotus0000/ComfyUI-Qwen-V100-MixedPrecision.git
```

No extra Python package is required.

## Use

**Qwen Image 2.1 edit.**

Load model (FP16 compute) → optional LoRA → `Qwen Image 2.1 Cache` → **Qwen Image 2.1 TeaCache (V100)** → KSampler

Replace `Text Encode Qwen Image 2.1` with **`Text Encode Qwen Image 2.1 (Fast V100)`** (`skip_negative=true` is for `cfg=1.0`; set `skip_negative=false` if `cfg > 1.0`). Insert **`Qwen V100 Mixed Precision`** after the LoRA and before `Qwen Image 2.1 Cache` only if pure FP16 gives NaN, Inf, or a black image.

**MiniMax-H3 image to video.**

Load model → optional LoRA → **MiniMax-H3 V100 Speed-up** → KSampler

MODEL in, MODEL out. Leave `enabled` on. No build step.

**Qwen Rapid / Qwen Image.**

Load model → optional LoRA → **Qwen V100 Mixed Precision** → KSampler

Do not also add `ModelComputeDtype` set to fp16.

<!-- H3: uncomment once example_workflows/ is merged
ComfyUI lists the example workflows under its templates: `example_workflows/qwen_image_21_edit.json` and `example_workflows/minimax_h3_image_to_video.json`.
-->

## What it leaves alone

The nodes do not change ComfyUI core or your checkpoint files. Switch a node off with its `enabled` switch, or set `skip_negative` to false on the fast encoder. On a graphics card that is not sm_70, mixed precision refuses to run, and the MiniMax-H3 speed-up stays off.

## Requirements and limits

Tested on one Tesla V100 32GB on Linux, with ComfyUI 0.38 for the MiniMax-H3 numbers. Not tested: 16GB cards, Titan V, Windows. Qwen Image 2.1 needs ComfyUI 0.37.0 or newer. CUDA 13 no longer supports sm_70.

Full tables and test conditions: [docs/benchmarks.md](docs/benchmarks.md). How the nodes work, and every input: [docs/how-it-works.md](docs/how-it-works.md).

## Licence and credits

This project is [GPL-3.0](LICENSE), the same licence as ComfyUI. The nodes import ComfyUI.

- [ComfyUI](https://github.com/Comfy-Org/ComfyUI), GPL-3.0
- [TeaCache](https://github.com/ali-vilab/TeaCache), Apache-2.0
- [ComfyUI-TeaCache](https://github.com/welltop-cn/ComfyUI-TeaCache), Apache-2.0
- [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF), Apache-2.0
- [llama.cpp](https://github.com/ggml-org/llama.cpp) / GGML, MIT

A star helps other V100 owners find this.
