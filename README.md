# Tesla V100 Speed-up

[简体中文](README.zh-CN.md)

Custom nodes that make Qwen Image, Qwen Image 2.1, Qwen Rapid, and MiniMax-H3 image to video faster in ComfyUI on an NVIDIA Tesla V100 (Volta, sm_70).

![Before and after times on a Tesla V100 32GB](docs/images/speed.svg)

| Work | Before | After | Picture |
| --- | ---: | ---: | --- |
| Qwen Image 2.1 edit | 43.51 s | 23.53 s | Default TeaCache: 42.69 dB PSNR vs the uncached edit. Fast encode alone is bit-exact. |
| MiniMax-H3 5-second clip | 197.3 s | 125.5 s | Same seed can look slightly different. Clips stay closer to a full FP32 render. |
| Qwen Rapid | 92.1 s | 64.7 s | Image stays valid. No NaN or Inf in the mixed-precision run. |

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

**Qwen Image 2.1 edit.** Load the model in FP16. Keep `QwenImage21Cache`. Put `Qwen Image 2.1 TeaCache (V100)` after the last LoRA. Replace `Text Encode Qwen Image 2.1` with `Text Encode Qwen Image 2.1 (Fast V100)` and leave `skip_negative` on when `cfg` is 1. Add `Qwen V100 Mixed Precision` only if pure FP16 gives NaN, Inf, or a black image. Example workflow: `example_workflows/qwen_image_21_edit.json`.

**MiniMax-H3 image to video.** Put `MiniMax-H3 V100 Speed-up` (`MiniMaxH3V100`) between the last LoRA loader and the sampler. MODEL in, MODEL out. Leave `enabled` on. No build step.
<!-- H3: example workflows under example_workflows/ -->

**Qwen Rapid / Qwen Image.** Put `Qwen V100 Mixed Precision` after the last model patch or LoRA and before the sampler. Do not also add `ModelComputeDtype` set to fp16. Example workflow: `example_workflows/qwen_rapid.json`.

## What it leaves alone

The nodes do not change ComfyUI core or your checkpoint files. Switch a node off with its `enabled` switch, or set `skip_negative` to false on the fast encoder. On a graphics card that is not sm_70, mixed precision refuses to run, and the MiniMax-H3 speed-up stays off.

## Requirements and limits

Tested on one Tesla V100 32GB on Linux, with ComfyUI 0.38 for the MiniMax-H3 numbers. Not tested: 16GB cards, Titan V, Windows. Qwen Image 2.1 needs ComfyUI 0.37.0 or newer. CUDA 13 no longer supports sm_70.

Full tables and test conditions: [docs/benchmarks.md](docs/benchmarks.md). How the nodes work, and every input: [docs/how-it-works.md](docs/how-it-works.md).

## Licence and credits

This project is [GPL-3.0](LICENSE), the same licence as ComfyUI. The nodes import ComfyUI.

- ComfyUI, GPL-3.0. `Text Encode Qwen Image 2.1 (Fast V100)` follows ComfyUI's `TextEncodeQwenImage21`. The mixed-precision forwards follow ComfyUI's Qwen Image and Qwen Image 2.1 blocks.
- [TeaCache](https://github.com/ali-vilab/TeaCache), Apache-2.0, and [ComfyUI-TeaCache](https://github.com/welltop-cn/ComfyUI-TeaCache), Apache-2.0. `Qwen Image 2.1 TeaCache (V100)` uses the TeaCache idea: skip a step when the residual barely changed. The code is written for Qwen Image 2.1 on a V100.
- [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF), Apache-2.0, and the Q4_K layout from [llama.cpp](https://github.com/ggerganov/llama.cpp) / GGML, MIT. The MiniMax-H3 path dequantizes Q4_K weights. One mode matches ComfyUI-GGUF's FP16 rounding.

Apache-2.0 and MIT code can sit inside a GPL-3.0 project.

A star helps other V100 owners find this.
