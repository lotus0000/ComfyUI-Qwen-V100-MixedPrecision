# ComfyUI Qwen Image Mixed Precision & Acceleration for NVIDIA Tesla V100 (Volta / sm_70)

**Run Qwen Image and Qwen Image 2.1 significantly faster on an NVIDIA Tesla V100 32GB in ComfyUI.** This repository provides three targeted acceleration and numerical-stability custom nodes built specifically for **Qwen Image / Qwen Rapid and Qwen Image 2.1** on NVIDIA Volta (`sm_70`):

1. **`Qwen V100 Mixed Precision` (`QwenV100MixedPrecision`)** — FP16 Tensor Core GEMMs with FP32 accumulation and residuals when pure FP16 overflows (`1.43x` faster than FP32 on Qwen Rapid; `2.3x` faster than FP32 on Qwen Image 2.1).
2. **`Text Encode Qwen Image 2.1 (Fast V100)` (`TextEncodeQwenImage21Fast`)** — Drop-in replacement for `TextEncodeQwenImage21` that skips the redundant second 16.7 GB `Qwen3VL-8B` vision+text pass on `negative_prompt` when `cfg=1.0` (**`-3.13s` per prompt, 100% bit-exact `INF` PSNR**).
3. **`Qwen Image 2.1 TeaCache (V100)` (`QwenImage21TeaCache`)** — V100-calibrated Timestep Embedding Aware Cache that preserves ComfyUI's `QwenImage21Cache` prefix K/V cache and avoids PCIe Dynamic VRAM paging on skipped middle steps (**cutting 25-step Qwen Image 2.1 edit latency from `43.51s` to `23.53s` (`1.85x`) at `42.69 dB` PSNR, or `20.78s` (`2.09x`) in Fast mode**).

> Designed specifically for NVIDIA Volta `sm_70`. None of the nodes modify ComfyUI core or your checkpoint files, and every patch is reversible.

---

## Benchmark 1: Qwen Image 2.1 Fast Encode + TeaCache on Tesla V100 32GB

Qwen Image 2.1 edit workflow (`Noct Q v4.0` in FP16, `qwen3vl_8b_bf16`, `QwenImage21Cache`, 25 steps `euler/simple`, `cfg=1.0`, `896x1184`, warm runs, identical reference image and seed):

| Configuration | Computed Steps | Total Prompt Time | Speedup / Time Saved | MAE (`/255`) | PSNR vs Baseline |
| --- | :---: | ---: | ---: | ---: | ---: |
| **Baseline** (`TextEncodeQwenImage21`, 25 steps) | `25 / 25` | `43.51 s` | `1.00x` | `0.0000` | — |
| **`TextEncodeQwenImage21Fast` only** (`skip_negative=true`) | `25 / 25` | `40.38 s` | `1.08x` (**`-3.13 s`**) | **`0.0000`** | **`INF` (Bit-Exact)** |
| **Fast Encode + TeaCache Quality** (`rel_l1_thresh=0.11`, `skip<=1`) | `18 / 25` | `27.71 s` | `1.57x` (**`-15.80 s`**) | `0.4012` | **`47.50 dB`** |
| **Fast Encode + TeaCache Balanced** (`rel_l1_thresh=0.14`, `skip<=2`, default) | `15 / 25` | **`23.53 s`** | **`1.85x` (`-19.98 s`)** | `0.7856` | **`42.69 dB`** |
| **Fast Encode + TeaCache Fast** (`rel_l1_thresh=0.19`, `skip<=2`) | `13 / 25` | **`20.78 s`** | **`2.09x` (`-22.73 s`)** | `1.8996` | `32.48 dB` |

### Why these two nodes help so much on a 32GB V100

- **Zero wasted 16.7 GB VLM pass at `cfg=1.0`:** Built-in `TextEncodeQwenImage21` unconditionally runs `Qwen3VL-8B` twice (once for `prompt` + reference images, and again for `negative_prompt` + reference images). At `cfg=1.0`, `CFGGuider` discards the negative branch completely. `TextEncodeQwenImage21Fast` skips the second VLM pass and returns a minimal zeroed negative tensor, producing bit-for-bit identical latents and saving `~3.1s` plus Dynamic VRAM staging overhead.
- **`QwenImage21Cache` + `malloc_graph` safe TeaCache:** Hooking `blocks_replace` or `patches["single_block"]` in `QwenImage21Transformer2DModel` sets `hooked=True` and silently disables ComfyUI's reference/text prefix K/V cache (`QwenImage21Cache`). `QwenImage21TeaCache` instead wraps `WrappersMP.DIFFUSION_MODEL` and uses only permanently GPU-resident boundary layers (`img_in`, `time_text_embed`, `modulation`, parameterless `blocks[0].img_norm1`, `norm_out`, `proj_out`) on skipped steps—leaving `QwenImage21Cache` 100% active and avoiding PCIe Dynamic VRAM block transfers entirely when a step is skipped.
- **Calibrated on Qwen Image 2.1 residual telemetry:** Across steps `6..20` (`t` in `[0.33, 0.86]`), true 32-block residual relative L1 change drops to `0.046–0.069` even while raw modulated-input L1 rises to `~0.098`. `QwenImage21TeaCache` rescales per-step L1 deltas by an empirical timestep weighting curve fitted on Qwen Image 2.1 so smooth mid-trajectory steps are skipped while early structural steps and final detail steps run in full.

---

## Benchmark 2: Tesla V100 32GB + Qwen Rapid (Mixed Precision)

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

## Benchmark 3: Qwen Image 2.1 Compute Precision Comparison

Qwen Image 2.1 edit workflow, 25 steps (without TeaCache), 896x1184, warm runs, same seed:

| Compute | Prompt time | PSNR vs FP32 |
| --- | ---: | ---: |
| FP32 (ComfyUI default on V100) | 168.2 s | — |
| Pure FP16 | **37.2 s** | 61.3 dB |
| V100 Mixed Precision | 71.8 s | **65.7 dB** |

In this workflow pure FP16 did not overflow and was 1.9x faster than the mixed path. For Qwen Image 2.1, try pure FP16 + `TextEncodeQwenImage21Fast` + `QwenImage21TeaCache` first, and insert `QwenV100MixedPrecision` only if a checkpoint/LoRA combination produces NaN/Inf or black output in pure FP16 (`QwenImage21TeaCache` works with both pure FP16 and `QwenV100MixedPrecision`).

---

## Installation

Clone this repository into `ComfyUI/custom_nodes`, then restart ComfyUI:

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/lotus0000/ComfyUI-Qwen-V100-MixedPrecision.git
```

No additional Python package is required.

---

## ComfyUI workflow usage

### 1. Recommended Qwen Image 2.1 Edit workflow on V100

```text
Model Loader (fp16) → optional LoRA → QwenImage21Cache → QwenImage21TeaCache ↘
                                                                              KSampler
LoadImage(s) + CLIP + VAE → TextEncodeQwenImage21Fast (skip_negative=true) ──↗
```

- **`TextEncodeQwenImage21Fast` inputs:**
  - Identical `clip`, `prompt`, `negative_prompt`, `vae`, `resolution`, and autogrow `images.image_1 .. image_16` inputs as built-in `TextEncodeQwenImage21`.
  - `skip_negative=true` (default): skips encoding `negative_prompt` when `KSampler` runs at `cfg=1.0`. Set `skip_negative=false` if you use `cfg > 1.0`.
- **`QwenImage21TeaCache` inputs:**
  - `enabled=true`: toggle step caching without rewiring the graph.
  - `rel_l1_thresh`: `0.11` (Quality, ~`47.5 dB`), `0.14` (Balanced default, ~`42.7 dB`, `1.85x`), `0.19` (Fast, ~`32.5 dB`, `2.09x`), or `0.0` (disable skipping).
  - `start_step=4`: always computes steps `0..3` in full to populate the prefix K/V cache and lock pose/anatomy.
  - `end_steps_keep=3`: always computes the final 3 steps in full to preserve skin pores and fine edges.
  - `max_consecutive_skips=2`: caps consecutive skipped steps before forcing a full 32-block refresh.
  - `log_telemetry=false`: logs computed/skipped step indices per run when enabled.

> **Note on `DiffusionModelLoaderKJ` (`patch_cublaslinear`):** Keep `patch_cublaslinear=false` when ComfyUI Dynamic VRAM (`comfy-aimdo`) is active on a 32GB V100; replacing `comfy.ops` Linear modules with custom cuBLAS wrappers triggers an `aimdo memory compile error`.

### 2. Qwen V100 Mixed Precision (`QwenV100MixedPrecision`)

For Qwen Image / Qwen Rapid (or Qwen Image 2.1 checkpoints that overflow in pure FP16), add **Qwen V100 Mixed Precision** after the final model patch or LoRA node and before the cache/sampler:

```text
Checkpoint / LoRA / optional Flash controller
                    ↓
       Qwen V100 Mixed Precision
                    ↓
                 KSampler
```

Do **not** also add a separate `ModelComputeDtype fp16` node. This node sets the required compute policy itself (`enabled=true`, optional `validate_numerics=true` to pinpoint non-finite blocks).

---

## MiniMax-H3 fast path (`h3_v100/`)

CUDA kernels and caching for MiniMax-H3 image-to-video with the Q4_K GGUF UNet on a V100 32GB. Same model, LoRAs, steps, sampler and resolution; only the implementation changes. 5-second 960x544 clip (124 frames, 4 steps, turbo LoRA + 2 LoRAs):

| | ComfyUI 0.38 + FP16/FP32 patch | with `h3_v100` |
| --- | ---: | ---: |
| One sampling step | `36.7 s` | `22.0 s` |
| Single clip, server warm | `197.3 s` | `125.5 s` |
| Batch of 3 clips | `582.7 s` | `381.7 s` |

What it does:

- **Attention:** a Tensor Core (WMMA) kernel for `sm_70`: `58 TF` against `32 TF` for PyTorch SDPA at 19k tokens.
- **Weights:** Q4_K is dequantized and the LoRA delta added in FP32, then rounded to FP16 once. ComfyUI-GGUF works in FP16 and rounds after every LoRA.
- **AdaLN projections** (40 % of the checkpoint) depend only on the timestep, so their output is computed once and cached: 6.8 GB less VRAM.
- **Norm + modulation, q/k norm + RoPE, SwiGLU, gated residual:** one pass each. The residual stream stays in FP32.
- **Residency:** the UNet stays in VRAM while its own text encoder and VAEs load, and a changed LoRA set is exchanged in place instead of reloading the whole UNet.

Accuracy against a full FP32 render of the same seeds (three clips):

| Clip | PSNR before | PSNR with `h3_v100` | SSIM before | SSIM with `h3_v100` |
| --- | ---: | ---: | ---: | ---: |
| 1 | `17.3 dB` | `30.8 dB` | `0.483` | `0.944` |
| 2 | `24.1 dB` | `32.3 dB` | `0.787` | `0.961` |
| 3 | `26.0 dB` | `31.8 dB` | `0.847` | `0.938` |

The same seed therefore gives a slightly different clip than before. A four-step sampler amplifies tiny rounding differences, and a seed can sit between two outcomes: clip 1 is such a case, so its jump overstates the gain. The steadier measure is the error per transformer block on captured inputs (8 blocks, 4 steps, against FP32): lower in all 32 cases, on average about a third of the previous error.

Build and use (needs `nvcc` from CUDA 11 or 12; CUDA 13 dropped `sm_70`):

```bash
sh h3_v100/build.sh
```

```python
from . import h3_v100
from .h3_v100 import residency, vae
if h3_v100.available():
    residency.install()          # once, at import
    vae.install()
# in a MODEL -> MODEL node, on a cloned ModelPatcher whose H3 blocks run with an FP32 residual stream:
h3_v100.patch(patched, patched.model.diffusion_model)
```

It is a library for a mixed-precision H3 node, not a node of its own. Without the built library, or on another GPU, `available()` returns `False` and nothing changes.

Switch it off: `touch h3_v100/OFF` (next clip, no restart) or start ComfyUI with `H3_V100_FAST=0`. Single parts: `H3_V100_FAST_BLOCKS=0`, `H3_V100_ADALN_CACHE=0`, `H3_V100_FAST_VAE=0`, `H3_V100_RESIDENT=0`.

---

## Disable or uninstall

- Disable without changing the workflow: set `enabled=false` on `QwenV100MixedPrecision` / `QwenImage21TeaCache`, or `skip_negative=false` on `TextEncodeQwenImage21Fast`.
- Uninstall completely: remove this repository from `custom_nodes` and restart ComfyUI.

## Search keywords

NVIDIA Tesla V100, V100 32GB, Volta, sm_70, CUDA compute capability 7.0, ComfyUI V100, Qwen Image V100, Qwen Image 2.1 V100, QwenImage21 TeaCache, TextEncodeQwenImage21Fast, Qwen Rapid V100, Qwen Image ComfyUI, mixed precision, FP16 Tensor Core, FP32, PyTorch, generative AI.
