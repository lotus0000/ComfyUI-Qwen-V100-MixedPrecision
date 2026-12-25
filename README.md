# Tesla V100 Speed-up for ComfyUI

[简体中文](README.zh-CN.md)

Custom nodes that make MiniMax-H3 image to video, Qwen Image, Qwen Image 2.1, and Qwen Rapid faster in ComfyUI on an NVIDIA Tesla V100 (Volta, sm_70).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/speed-light.svg">
  <img alt="Before and after times on a Tesla V100 32GB" src="docs/images/speed-light.svg" width="480">
</picture>

| Work | Before | After | Picture |
| --- | ---: | ---: | --- |
| MiniMax-H3 5-second clip | 590&nbsp;s | 127&nbsp;s | As close to full precision as plain ComfyUI (38.2 dB against 36.9 dB PSNR), not bit-identical. |
| Qwen Image 2.1 edit | 43.51&nbsp;s | 23.53&nbsp;s | Hard to tell apart (42.7 dB PSNR). |
| Qwen Rapid | 92.1&nbsp;s | 64.7&nbsp;s | Normal picture, no NaN or black output. |

Before is plain ComfyUI 0.38.0 for MiniMax-H3 (it computes in FP32 on this card), FP16 for Qwen Image 2.1 edit, and FP32 for Qwen Rapid. Full tables: [docs/benchmarks.md](docs/benchmarks.md).

The same MiniMax-H3 clip without and with the node, same seed ([MP4 with sound](docs/images/h3_comparison.mp4)):

![A red steam train, left without the node in 590 s, right with the node in 127 s](docs/images/h3_comparison.webp)

## Install

Until this pack is listed in ComfyUI Manager, install with git clone. <!-- ComfyUI Manager: search for Tesla V100 Speed-up after it is listed. -->

Clone into `ComfyUI/custom_nodes` and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/lotus0000/ComfyUI-Qwen-V100-MixedPrecision.git
```

This pack needs no extra Python package and no compiler. MiniMax-H3 as a GGUF file also needs [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) and its `requirements.txt`.

## Use

**MiniMax-H3 image to video.**

Unet Loader (GGUF) → optional LoRAs → **MiniMax-H3 V100 Speed-up** → `BasicGuider` and `BasicScheduler` → `SamplerCustomAdvanced`

Put the node after the last LoRA loader. MODEL in, MODEL out. Leave `enabled` on. The first clip compiles the CUDA kernels by itself, which takes about 2 seconds once. Use a Q4_K_M GGUF file: that is the type the numbers were measured with.

**Qwen Image 2.1 edit.**

Load model (FP16 compute) → optional LoRA → `Qwen Image 2.1 Cache` → **Qwen Image 2.1 TeaCache (V100)** → KSampler

Replace `Text Encode Qwen Image 2.1` with **`Text Encode Qwen Image 2.1 (Fast V100)`** (`skip_negative=true` is for `cfg=1.0`; set `skip_negative=false` if `cfg > 1.0`). Insert **`Qwen V100 Mixed Precision`** after the LoRA and before `Qwen Image 2.1 Cache` only if pure FP16 gives NaN, Inf, or a black image.

**Qwen Rapid / Qwen Image.**

Load model → optional LoRA → **Qwen V100 Mixed Precision** → KSampler

Do not also add `ModelComputeDtype` set to fp16.

**Example workflows.** In ComfyUI, open Templates → ComfyUI-Qwen-V100-MixedPrecision. The files are `example_workflows/minimax_h3_image_to_video.json` and `example_workflows/qwen_image_21_edit.json`. Each has a note with the download links of its models.

## What it leaves alone

The nodes do not change ComfyUI core or your checkpoint files. Switch a node off with its `enabled` switch, or set `skip_negative` to false on the fast encoder. On a graphics card that is not sm_70, mixed precision refuses to run, and the MiniMax-H3 speed-up stays off.

## Requirements and limits

Tested on one Tesla V100-PCIE-32GB on Linux. The MiniMax-H3 node was tested with ComfyUI 0.38.0 and 0.50.0 and PyTorch for CUDA 12.6 (cu126). Not tested: 16GB cards, SXM2 cards, Titan V, Windows. On Windows the MiniMax-H3 node returns the model unchanged. Qwen Image 2.1 needs ComfyUI 0.37.0 or newer. CUDA 13 no longer supports sm_70.

Full tables and test conditions: [docs/benchmarks.md](docs/benchmarks.md). How the nodes work, and every input: [docs/how-it-works.md](docs/how-it-works.md).

## Licence and credits

This project is [GPL-3.0](LICENSE), the same licence as ComfyUI. The nodes import ComfyUI.

- [ComfyUI](https://github.com/Comfy-Org/ComfyUI), GPL-3.0
- [TeaCache](https://github.com/ali-vilab/TeaCache), Apache-2.0
- [ComfyUI-TeaCache](https://github.com/welltop-cn/ComfyUI-TeaCache), Apache-2.0
- [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF), Apache-2.0
- [llama.cpp](https://github.com/ggml-org/llama.cpp) / GGML, MIT

A star helps other V100 owners find this.
