# How it works

Technical notes moved from the previous README. Node inputs are listed in full.

The pack is built for NVIDIA Volta `sm_70`. None of the nodes modify ComfyUI core or checkpoint files, and every patch is reversible.

## Nodes

1. **`Qwen V100 Mixed Precision` (`QwenV100MixedPrecision`)** — FP16 Tensor Core GEMMs with FP32 accumulation and residuals when pure FP16 overflows (`1.42x` faster total time / `1.43x` faster sampling than FP32 on Qwen Rapid; `2.3x` faster than FP32 on Qwen Image 2.1).
2. **`Text Encode Qwen Image 2.1 (Fast V100)` (`TextEncodeQwenImage21Fast`)** — Drop-in replacement for `TextEncodeQwenImage21` that skips the redundant second 16.7 GB `Qwen3VL-8B` vision+text pass on `negative_prompt` when `cfg=1.0` (**`-3.13s` per prompt, 100% bit-exact `INF` PSNR**).
3. **`Qwen Image 2.1 TeaCache (V100)` (`QwenImage21TeaCache`)** — V100-calibrated Timestep Embedding Aware Cache that preserves ComfyUI's `QwenImage21Cache` prefix K/V cache and avoids PCIe Dynamic VRAM paging on skipped middle steps (**cutting 25-step Qwen Image 2.1 edit latency from `43.51s` to `23.53s` (`1.85x`) at `42.69 dB` PSNR, or `20.78s` (`2.09x`) in Fast mode**).
4. **`MiniMax-H3 V100 Speed-up` (`MiniMaxH3V100`)** — MODEL in, MODEL out, with an `enabled` switch. Place it between the last LoRA loader and the sampler. No build step.

## Why the Qwen Image 2.1 nodes help on a 32GB V100

- **Zero wasted 16.7 GB VLM pass at `cfg=1.0`:** Built-in `TextEncodeQwenImage21` unconditionally runs `Qwen3VL-8B` twice (once for `prompt` + reference images, and again for `negative_prompt` + reference images). At `cfg=1.0`, `CFGGuider` discards the negative branch completely. `TextEncodeQwenImage21Fast` skips the second VLM pass and returns a minimal zeroed negative tensor, producing bit-for-bit identical latents and saving `~3.1s` plus Dynamic VRAM staging overhead.
- **`QwenImage21Cache` + `malloc_graph` safe TeaCache:** Hooking `blocks_replace` or `patches["single_block"]` in `QwenImage21Transformer2DModel` sets `hooked=True` and silently disables ComfyUI's reference/text prefix K/V cache (`QwenImage21Cache`). `QwenImage21TeaCache` instead wraps `WrappersMP.DIFFUSION_MODEL` and uses only permanently GPU-resident boundary layers (`img_in`, `time_text_embed`, `modulation`, parameterless `blocks[0].img_norm1`, `norm_out`, `proj_out`) on skipped steps—leaving `QwenImage21Cache` 100% active and avoiding PCIe Dynamic VRAM block transfers entirely when a step is skipped.
- **Calibrated on Qwen Image 2.1 residual telemetry:** Across steps `6..20` (`t` in `[0.33, 0.86]`), true 32-block residual relative L1 change drops to `0.046–0.069` even while raw modulated-input L1 rises to `~0.098`. `QwenImage21TeaCache` rescales per-step L1 deltas by an empirical timestep weighting curve fitted on Qwen Image 2.1 so smooth mid-trajectory steps are skipped while early structural steps and final detail steps run in full.

TeaCache here follows the published method from [ali-vilab/TeaCache](https://github.com/ali-vilab/TeaCache): estimate how much the residual changed, reuse the last residual when the change is small. The Qwen Image 2.1 node is a separate implementation, with a V100 calibration curve and a wrapper that leaves `QwenImage21Cache` on.

## Qwen Image 2.1 edit workflow on V100

```text
Model Loader (fp16) → optional LoRA → QwenImage21Cache → QwenImage21TeaCache ↘
                                                                              KSampler
LoadImage(s) + CLIP + VAE → TextEncodeQwenImage21Fast (skip_negative=true) ──↗
```

> **Note on `DiffusionModelLoaderKJ` (`patch_cublaslinear`):** Keep `patch_cublaslinear=false` when ComfyUI Dynamic VRAM (`comfy-aimdo`) is active on a 32GB V100; replacing `comfy.ops` Linear modules with custom cuBLAS wrappers triggers an `aimdo memory compile error`.

## `TextEncodeQwenImage21Fast` inputs

Identical `clip`, `prompt`, `negative_prompt`, `vae`, `resolution`, and autogrow `images.image_1 .. image_16` inputs as built-in `TextEncodeQwenImage21`.

- `clip`
- `prompt` (multiline)
- `negative_prompt` (multiline)
- `vae` (optional)
- `resolution` (default `1024`, min `0`, max `4096`, step `32`). Reference images are resized to about resolution × resolution pixels, at multiples of 32, preserving aspect ratio. `0` keeps each reference at its own size, rounded to a multiple of 32.
- `skip_negative` (default `true`, optional). When True (for cfg=1.0 workflows), skips running Qwen3VL-8B on `negative_prompt` and reference images, returning a minimal zeroed negative conditioning tensor. Set `skip_negative=false` if you use `cfg > 1.0`.
- `images.image_1` .. `images.image_16`. Reference images, seen by the text encoder and spliced into the sequence as VAE latents.

Outputs: `positive`, `negative`, and `latent` (empty latent on the first reference image's size, to match with sampling as any other size shifts the edit).

This node follows ComfyUI's `TextEncodeQwenImage21` (GPL-3.0) and adds the `skip_negative` path. Current ComfyUI also has an optional `targets` input on `TextEncodeQwenImage21`; this fast node does not expose `targets`.

## `QwenImage21TeaCache` inputs

- `model`
- `enabled=true` (optional): toggle step caching without rewiring the graph.
- `rel_l1_thresh`: default `0.14`, min `0.0`, max `1.0`, step `0.005`. `0.11` (Quality, ~`47.5 dB`), `0.14` (Balanced default, ~`42.7 dB`, `1.85x`), `0.19` (Fast, ~`32.5 dB`, `2.09x`), or `0.0` (disable skipping).
- `start_step=4` (min `1`, max `20`): always computes steps `0..3` in full to populate the prefix K/V cache and lock pose/anatomy.
- `end_steps_keep=3` (min `0`, max `10`): always computes the final 3 steps in full to preserve skin pores and fine edges.
- `max_consecutive_skips=2` (min `1`, max `6`): caps consecutive skipped steps before forcing a full 32-block refresh.
- `log_telemetry=false` (optional): logs computed/skipped step indices per run when enabled.

Output: `MODEL`.

The node only supports Qwen Image 2.1 (`QwenImage21Transformer2DModel`).

## `QwenV100MixedPrecision`

For Qwen Image / Qwen Rapid (or Qwen Image 2.1 checkpoints that overflow in pure FP16), add **Qwen V100 Mixed Precision** after the final model patch or LoRA node and before the cache/sampler:

```text
Checkpoint / LoRA / optional Flash controller
                    ↓
       Qwen V100 Mixed Precision
                    ↓
                 KSampler
```

Do **not** also add a separate `ModelComputeDtype fp16` node. This node sets the required compute policy itself.

Inputs:

- `model`
- `enabled` (default `true`)
- `validate_numerics` (default `false`)

Output: `MODEL`.

`validate_numerics` is a debug switch. Leave it off for normal runs. When it is on, each mixed-precision block records its index, then checks tensors after modulation, MLP, and attention for NaN or Inf. At the end of the block it logs `nan`, `inf`, and `max_abs`. The first non-finite value raises `FloatingPointError` and names the block index and the step that failed, for example `attention.softmax_value`. Use it to find which block overflowed. It does not change the picture when every value stays finite.

The node requires an NVIDIA `sm_70` GPU. It only supports `QwenImageTransformer2DModel` and `QwenImage21Transformer2DModel`. Forwards follow those ComfyUI blocks, with FP16 GEMM inputs and FP32 accumulation / residual.

On Qwen Image 2.1 the compute dtype stays FP32 so the residual and modulation are FP32 before the block loop, matching the per-block malloc graph.

## MiniMax-H3 fast path (`h3_v100/`)

CUDA kernels and caching for MiniMax-H3 image-to-video with a Q4_K GGUF UNet on a V100 32GB. Same model, LoRAs, steps, sampler and resolution; only the implementation changes. Numbers: [benchmarks.md](benchmarks.md).

What it does:

- **Attention:** a Tensor Core (WMMA) kernel for `sm_70`: `58 TF` against `32 TF` for PyTorch SDPA at 19k tokens.
- **Weights:** Q4_K is dequantized and the LoRA delta added in FP32, then rounded to FP16 once. ComfyUI-GGUF works in FP16 and rounds after every LoRA.
- **AdaLN projections** (40 % of the checkpoint) depend only on the timestep, so with an unpruned GGUF file their output is computed once and cached: 6.8 GB less VRAM. Pruned files hold small tables instead and do not need this.
- **Norm + modulation, q/k norm + RoPE, SwiGLU, gated residual:** one pass each. The residual stream stays in FP32.
- **Feed-forward, q, k and v** are computed in slices of at most 8192 tokens. The result is the same bit for bit, with a lower memory peak.
- **Residency:** while a workflow with the node runs, the UNet stays in VRAM beside its own text encoder and VAEs if there is room for both. If not, it is moved out as usual. Also, a changed LoRA set is exchanged in place instead of reloading the whole UNet.

The user-facing node is `MiniMaxH3V100` ("MiniMax-H3 V100 Speed-up"): MODEL in, MODEL out, `enabled` switch, placed between the last LoRA loader and the sampler, no build step.

```text
Unet Loader (GGUF) → LoRA loaders → MiniMax-H3 V100 Speed-up → BasicGuider   → SamplerCustomAdvanced
                                                             ↘ BasicScheduler ↗
```

Which files are fast: Q4_K (`Q4_K_M`) GGUF files, pruned or not. Other GGUF types and safetensors files take a slower PyTorch path; its speed has not been measured. Some GGUF files made for other programs carry no architecture entry, and ComfyUI-GGUF cannot load them, with or without this node. The MiniMax-H3 image model is not supported and is returned unchanged, and so is a model whose blocks another node has already changed.

On first use on an `sm_70` GPU, `h3_v100` compiles `h3_v100/kernels.cu` automatically with NVRTC (bundled in PyTorch's CUDA 11/12 wheels; CUDA 13 dropped `sm_70`) and caches the binary in `h3_v100/cache/` (or in the folder named by `H3_V100_CACHE`). Compiling takes about 2 seconds, once. No manual build step or `nvcc` is needed. If NVRTC is unavailable on a V100, `MiniMaxH3V100` falls back to the slower PyTorch FP16/FP32 path (`h3_v100/mixed.py`). On non-`sm_70` GPUs, on Windows, with non-H3 models, or when `enabled=false`, the node leaves the model unchanged and logs the reason once.

Switch the fast kernels off with `touch h3_v100/OFF` (next clip, no restart) or start ComfyUI with `H3_V100_FAST=0`. Single parts: `H3_V100_FAST_BLOCKS=0`, `H3_V100_ADALN_CACHE=0`, `H3_V100_FAST_VAE=0`, `H3_V100_RESIDENT=0`. With the kernels off, the node still uses the slower PyTorch path. The `MiniMaxH3V100` node also has `enabled`.

The attention kernel is a WMMA implementation written for this pack. It is not a copy of FlashAttention. Q4_K dequantization follows the public GGML / llama.cpp block layout (MIT). One mode reproduces ComfyUI-GGUF's FP16 arithmetic (Apache-2.0).

## Licence and origin

This pack is GPL-3.0, the same licence as ComfyUI. The nodes import ComfyUI.

- **ComfyUI** (GPL-3.0). `Text Encode Qwen Image 2.1 (Fast V100)` follows ComfyUI's `TextEncodeQwenImage21` and adds the `skip_negative` path. The mixed-precision forwards follow ComfyUI's Qwen Image and Qwen Image 2.1 blocks, with FP16 GEMM inputs and FP32 accumulation / residual.
- **TeaCache** ([ali-vilab/TeaCache](https://github.com/ali-vilab/TeaCache), Apache-2.0) and **ComfyUI-TeaCache** ([welltop-cn/ComfyUI-TeaCache](https://github.com/welltop-cn/ComfyUI-TeaCache), Apache-2.0). `Qwen Image 2.1 TeaCache (V100)` uses the TeaCache idea: skip a step when the residual barely changed. The code is written for Qwen Image 2.1 on a V100. It is not a copy of those repositories.
- **ComfyUI-GGUF** ([city96/ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF), Apache-2.0) and **llama.cpp / GGML** ([ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), MIT). The MiniMax-H3 path dequantizes Q4_K weights. One mode matches ComfyUI-GGUF's FP16 rounding.

## Disable or uninstall

- Disable without changing the workflow: set `enabled=false` on `QwenV100MixedPrecision` / `QwenImage21TeaCache` / `MiniMaxH3V100`, or `skip_negative=false` on `TextEncodeQwenImage21Fast`.
- Uninstall completely: remove this repository from `custom_nodes` and restart ComfyUI.
