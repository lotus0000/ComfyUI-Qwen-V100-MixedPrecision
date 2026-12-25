# Benchmarks

All times below are from the previous README. Numbers are unchanged.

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

## MiniMax-H3 fast path

CUDA kernels and caching for MiniMax-H3 image-to-video with the Q4_K GGUF UNet on a V100 32GB. Same model, LoRAs, steps, sampler and resolution; only the implementation changes. 5-second 960x544 clip (124 frames, 4 steps, turbo LoRA + 2 LoRAs):

| | ComfyUI 0.38 + FP16/FP32 patch | with `h3_v100` |
| --- | ---: | ---: |
| One sampling step | `36.7 s` | `22.0 s` |
| Single clip, server warm | `197.3 s` | `125.5 s` |
| Batch of 3 clips | `582.7 s` | `381.7 s` |

<!-- H3: replace this table if the node's final numbers differ -->

Accuracy against a full FP32 render of the same seeds (three clips):

| Clip | PSNR before | PSNR with `h3_v100` | SSIM before | SSIM with `h3_v100` |
| --- | ---: | ---: | ---: | ---: |
| 1 | `17.3 dB` | `30.8 dB` | `0.483` | `0.944` |
| 2 | `24.1 dB` | `32.3 dB` | `0.787` | `0.961` |
| 3 | `26.0 dB` | `31.8 dB` | `0.847` | `0.938` |

The same seed therefore gives a slightly different clip than before. A four-step sampler amplifies tiny rounding differences, and a seed can sit between two outcomes: clip 1 is such a case, so its jump overstates the gain. The steadier measure is the error per transformer block on captured inputs (8 blocks, 4 steps, against FP32): lower in all 32 cases, on average about a third of the previous error.

## Headline numbers used on the front page

| Work | Before | After |
| --- | ---: | ---: |
| Qwen Image 2.1 edit | 43.51 s | 23.53 s |
| MiniMax-H3 5-second clip | 197.3 s | 125.5 s |
| Qwen Rapid | 92.1 s | 64.7 s |
