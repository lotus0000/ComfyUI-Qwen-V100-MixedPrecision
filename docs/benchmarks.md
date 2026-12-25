# Benchmarks

The Qwen numbers are from the previous README, unchanged. The MiniMax-H3 numbers were measured with the node in this pack.

## Qwen Image 2.1 Fast Encode + TeaCache on Tesla V100 32GB

Qwen Image 2.1 edit workflow (a Qwen Image 2.1 fine-tune in FP16, `qwen3vl_8b_bf16`, `QwenImage21Cache`, 25 steps `euler/simple`, `cfg=1.0`, `896x1184`, warm runs, identical reference image and seed):

| Configuration | Computed Steps | Total Prompt Time | Speedup / Time Saved | MAE (`/255`) | PSNR vs Baseline |
| --- | :---: | ---: | ---: | ---: | ---: |
| **Baseline** (`TextEncodeQwenImage21`, 25 steps) | `25 / 25` | `43.51 s` | `1.00x` | `0.0000` | — |
| **`TextEncodeQwenImage21Fast` only** (`skip_negative=true`) | `25 / 25` | `40.38 s` | `1.08x` (**`-3.13 s`**) | **`0.0000`** | **`INF` (Bit-Exact)** |
| **Fast Encode + TeaCache Quality** (`rel_l1_thresh=0.11`, `skip<=1`) | `18 / 25` | `27.71 s` | `1.57x` (**`-15.80 s`**) | `0.4012` | **`47.50 dB`** |
| **Fast Encode + TeaCache Balanced** (`rel_l1_thresh=0.14`, `skip<=2`, default) | `15 / 25` | **`23.53 s`** | **`1.85x` (`-19.98 s`)** | `0.7856` | **`42.69 dB`** |
| **Fast Encode + TeaCache Fast** (`rel_l1_thresh=0.19`, `skip<=2`) | `13 / 25` | **`20.78 s`** | **`2.09x` (`-22.73 s`)** | `1.8996` | `32.48 dB` |

## Tesla V100 32GB + Qwen Rapid (Mixed Precision)

| Metric | FP32 baseline | V100 Mixed Precision |
| --- | ---: | ---: |
| Total time | 92.087 s | **64.658 s** |
| Sampling time | 91.378 s | **63.923 s** |
| Time per step | 18.276 s | **12.785 s** |
| Peak VRAM | 29.13 GB | **28.63 GB** |
| Peak system RAM | 12.02 GB | 12.93 GB |
| Average GPU utilization | 99.1% | 81.8% |
| Peak GPU utilization | 100% | 100% |
| NaN / Inf | — | **0 / 0** |
| Image valid | Yes | **Yes** |

**Result: 1.42x faster total time, 1.43x faster sampling, and 29.8% lower total latency.**

The front-page table rounds these Rapid times to 92.1 s → 64.7 s.

## Qwen Image 2.1 Compute Precision Comparison

Qwen Image 2.1 edit workflow, 25 steps (without TeaCache), 896x1184, warm runs, same seed:

| Compute | Prompt time | PSNR vs FP32 |
| --- | ---: | ---: |
| FP32 (ComfyUI default on V100) | 168.2 s | — |
| Pure FP16 | **37.2 s** | 61.3 dB |
| V100 Mixed Precision | 71.8 s | **65.7 dB** |

In this workflow pure FP16 did not overflow and was 1.9x faster than the mixed path. For Qwen Image 2.1, try pure FP16 + `TextEncodeQwenImage21Fast` + `QwenImage21TeaCache` first, and insert `QwenV100MixedPrecision` only if a checkpoint/LoRA combination produces NaN/Inf or black output in pure FP16 (`QwenImage21TeaCache` works with both pure FP16 and `QwenV100MixedPrecision`).

The mixed-precision node is `1.42x` faster total time (`1.43x` faster sampling) than FP32 on Qwen Rapid and `2.3x` faster than FP32 on Qwen Image 2.1 (`168.2 s` → `71.8 s`).

## MiniMax-H3 V100 Speed-up

One Tesla V100-PCIE-32GB, Linux, PyTorch for CUDA 12.6. The workflow is `example_workflows/minimax_h3_image_to_video.json`: a 5-second clip at 960x544 (124 frames, 4 steps), pruned Q4_K_M GGUF, 4-step turbo LoRA. Off and on use the same files, seed, steps and size. Off is plain ComfyUI, which computes this model in FP32 on a V100.

| | 0.38.0 off | 0.38.0 on | 0.50.0 off | 0.50.0 on |
| --- | ---: | ---: | ---: | ---: |
| Whole clip, server warm | `590.0 s` | **`127.3 s`** (4.6x) | `591.2 s` | **`126.3 s`** (4.7x) |
| One sampling step | `135.7 s` | `22.2 s` | `136.0 s` | `22.2 s` |
| First clip after a start, with compiling the kernels (1.4 s) | not measured | `147.5 s` | not measured | `147.3 s` |

If you already run H3 through an FP16/FP32 patch, expect a smaller gain. An earlier version of this page compared `197.3 s` with `125.5 s`: that 197.3 s run already contained such a patch (FP16 matrix products on the tensor cores, FP32 sums), and used the unpruned Q4_K_M file with two more LoRAs.

### Accuracy

The clip with the node is not bit-identical to the clip without it. It is as close to an FP32 reference as plain ComfyUI is. The reference is the same seed with the weights unpacked, the LoRA added and everything computed in FP32. One clip:

| Against the FP32 reference | PSNR | SSIM | Sound, signal to noise |
| --- | ---: | ---: | ---: |
| Plain ComfyUI 0.38.0 | `36.9 dB` | `0.978` | `25.0 dB` |
| With the node, 0.38.0 | `38.2 dB` | `0.982` | `29.5 dB` |
| With the node, 0.50.0 | `37.6 dB` | `0.981` | `31.4 dB` |

With `enabled` off, or without the node in the workflow, the output is bit-identical to a ComfyUI without this pack, also after the node was used in the same session.

### Video memory

Highest use of the whole card (34.07 GB) during the first three transformer blocks, ComfyUI 0.38.0:

| Clip | Off | On |
| --- | ---: | ---: |
| 960x544, 124 frames (5 s) | `21.4 GB` | `18.6 GB` |
| 960x544, 362 frames (15 s) | `26.0 GB` | `28.1 GB` |
| 1344x768, 124 frames (5 s) | `25.1 GB` | `22.9 GB` |
| 1344x768, 243 frames (10 s) | `29.7 GB` | `28.1 GB` |
| 1344x768, 362 frames (15 s) | `32.3 GB` | `17.2 GB` |

ComfyUI moves part of the model to system memory when a clip needs the room, so the numbers do not rise evenly. The 15-second clip at 960x544 uses more with the node than without. None of these runs ran out of memory. The longer clips were stopped after the first blocks, not rendered to the end.

## Headline numbers used on the front page

| Work | Before | After |
| --- | ---: | ---: |
| MiniMax-H3 5-second clip | 590 s | 127 s |
| Qwen Image 2.1 edit | 43.51 s | 23.53 s |
| Qwen Rapid | 92.1 s | 64.7 s |
