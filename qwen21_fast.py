import logging
import math

import torch
import comfy.model_management
import comfy.patcher_extension
import comfy.utils
import node_helpers
from comfy_api.latest import io
from comfy.ldm.qwen_image21.model import _modulated_norm

logger = logging.getLogger(__name__)


class TextEncodeQwenImage21Fast(io.ComfyNode):
    """Drop-in replacement for TextEncodeQwenImage21 that skips the redundant 16.7 GB Qwen3VL-8B
    negative vision+text encode when KSampler runs at cfg=1.0 (bit-exact positive & latent output).
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TextEncodeQwenImage21Fast",
            display_name="Text Encode Qwen Image 2.1 (Fast V100)",
            category="model/conditioning/qwen image",
            inputs=[
                io.Clip.Input("clip"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.String.Input("negative_prompt", multiline=True, dynamic_prompts=True),
                io.Vae.Input("vae", optional=True),
                io.Int.Input(
                    "resolution",
                    default=1024,
                    min=0,
                    max=4096,
                    step=32,
                    tooltip="Reference images are resized to about resolution x resolution pixels, at multiples of 32, preserving aspect ratio. 0 keeps each reference at its own size, rounded to a multiple of 32.",
                ),
                io.Boolean.Input(
                    "skip_negative",
                    default=True,
                    optional=True,
                    tooltip="When True (for cfg=1.0 workflows), skips running Qwen3VL-8B on negative_prompt and reference images, returning a minimal zeroed negative conditioning tensor.",
                ),
                io.Autogrow.Input(
                    "images",
                    template=io.Autogrow.TemplateNames(
                        io.Image.Input("image"),
                        names=[f"image_{i}" for i in range(1, 17)],
                        min=0,
                    ),
                    tooltip="Reference images, seen by the text encoder and spliced into the sequence as VAE latents.",
                ),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Conditioning.Output(display_name="negative"),
                io.Latent.Output(
                    display_name="latent",
                    tooltip="Empty latent on the first reference image's size, to match with sampling as any other size shifts the edit.",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        clip,
        prompt,
        negative_prompt="",
        vae=None,
        resolution=1024,
        skip_negative=True,
        images: io.Autogrow.Type = None,
    ) -> io.NodeOutput:
        ref_latents = []
        images_vl = []
        images = images or {}
        latent_w = latent_h = resolution or 1024
        for name in sorted(images, key=lambda n: int(n.rsplit("_", 1)[-1])):
            image = images[name]
            if image is None:
                continue
            samples = image[:1].movedim(-1, 1)
            if resolution > 0:
                ratio = samples.shape[3] / samples.shape[2]
                width = round(math.sqrt(resolution * resolution * ratio) / 32) * 32
                height = round(math.sqrt(resolution * resolution / ratio) / 32) * 32
            else:
                width, height = round(samples.shape[3] / 32) * 32, round(samples.shape[2] / 32) * 32
            width, height = max(32, width), max(32, height)
            if (width, height) == (samples.shape[3], samples.shape[2]):
                s = image[:1]
            else:
                s = comfy.utils.common_upscale(samples, width, height, "lanczos", "disabled").movedim(1, -1)
            if not images_vl:
                latent_w, latent_h = width, height
            rgb = s[:, :, :, :3]
            if s.shape[-1] > 3:
                rgb = rgb * s[:, :, :, 3:] + (1.0 - s[:, :, :, 3:])
            images_vl.append(rgb)
            if vae is not None:
                ref_latents.append(vae.encode(s))

        keep_vision = len(ref_latents) == 0
        positive = clip.encode_from_tokens_scheduled(
            clip.tokenize(prompt, images=images_vl, keep_vision=keep_vision, prevent_empty_text=True)
        )
        if skip_negative:
            pos_tensor = positive[0][0]
            neg_tensor = torch.zeros(
                (pos_tensor.shape[0], 1, pos_tensor.shape[2]),
                dtype=pos_tensor.dtype,
                device=pos_tensor.device,
            )
            negative = [[neg_tensor, {}]]
        else:
            negative = clip.encode_from_tokens_scheduled(
                clip.tokenize(negative_prompt, images=images_vl, keep_vision=keep_vision, prevent_empty_text=True)
            )
            if len(ref_latents) > 0:
                negative = node_helpers.conditioning_set_values(negative, {"reference_latents": ref_latents}, append=True)

        if len(ref_latents) > 0:
            positive = node_helpers.conditioning_set_values(positive, {"reference_latents": ref_latents}, append=True)

        latent = torch.zeros(
            [1, 64, latent_h // 16, latent_w // 16],
            device=comfy.model_management.intermediate_device(),
        )
        return io.NodeOutput(positive, negative, {"samples": latent})


def _compute_mod_inp_and_temb(diffusion_model, x, timesteps):
    """Computes target image embedding, timestep embedding, and first-block modulated LayerNorm input
    using only permanently GPU-resident boundary layers (zero Dynamic VRAM block paging).
    """
    dtype = x.dtype
    target_in = diffusion_model.img_in(x.flatten(2).transpose(1, 2))
    t = ((timesteps * 1000).to(dtype) / 1000).to(dtype)
    temb = diffusion_model.time_text_embed(torch.cat([t, t.new_zeros(1)]), dtype)
    scale1, _, _, _ = diffusion_model.modulation(temb).chunk(4, dim=-1)
    s_target = scale1[:-1].unsqueeze(1)
    zero = torch.zeros_like(scale1[:1, None])
    mod_inp = _modulated_norm(
        diffusion_model.transformer_blocks[0].img_norm1,
        target_in,
        (zero, s_target),
        0,
        zero,
    )
    return target_in, temb, mod_inp


def _rescale_qwen21_rel_l1(t_val: float, rel_l1_mod: float) -> float:
    """Empirical rescaling fitted on Qwen Image 2.1 25-step V100 telemetry:
    maps raw modulated-norm relative L1 change + normalized timestep t in [0, 1] to true
    32-block residual relative L1 change (which dips to ~0.048 across t in [0.33, 0.78]
    even as raw rel_l1_mod rises to ~0.098).
    """
    dt = t_val - 0.50
    weight = (0.47 + 16.0 * dt * dt) if dt >= 0.0 else (0.47 + 12.0 * dt * dt)
    return weight * rel_l1_mod


def _resolve_step_info(timesteps, transformer_options, state):
    t_val = float(timesteps.flatten()[0].detach().cpu().item())
    sigmas = transformer_options.get("sample_sigmas", None)
    if sigmas is not None and len(sigmas) >= 2:
        total_steps = len(sigmas) - 1
        diffs = (sigmas[:-1].detach().float().cpu() - t_val).abs()
        step_idx = int(torch.argmin(diffs).item())
        is_new_run = step_idx == 0 or state.get("last_step_idx", -1) >= step_idx
        return step_idx, total_steps, is_new_run, t_val

    prev_t = state.get("last_t", None)
    is_new_run = prev_t is None or t_val >= prev_t - 1e-6
    step_idx = 0 if is_new_run else state.get("last_step_idx", 0) + 1
    return step_idx, None, is_new_run, t_val


class QwenImage21TeaCache(io.ComfyNode):
    """Timestep Embedding Aware Cache (TeaCache) tailored for Qwen Image 2.1 on Tesla V100.

    Uses WrappersMP.DIFFUSION_MODEL so QwenImage21Cache's prefix K/V cache remains active (hooked == False)
    and ComfyUI's malloc_graph stays intact. On skipped middle steps, bypasses all 32 Transformer blocks
    (and their PCIe Dynamic VRAM transfers), adding the cached 32-block residual delta_h onto the fresh
    step's img_in(x_k) and projecting through LastLayer(temb_k) + proj_out.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="QwenImage21TeaCache",
            display_name="Qwen Image 2.1 TeaCache (V100)",
            category="model/patch",
            inputs=[
                io.Model.Input("model"),
                io.Boolean.Input("enabled", default=True, optional=True),
                io.Float.Input(
                    "rel_l1_thresh",
                    default=0.14,
                    min=0.0,
                    max=1.0,
                    step=0.005,
                    tooltip="Accumulated calibrated relative L1 residual change threshold before recomputing all 32 blocks (0.11=Quality, 0.14=Balanced, 0.19=Fast, 0.0=Off).",
                ),
                io.Int.Input(
                    "start_step",
                    default=4,
                    min=1,
                    max=20,
                    step=1,
                    tooltip="Always compute steps [0 .. start_step-1] in full (populates prefix KV cache and locks global pose/anatomy).",
                ),
                io.Int.Input(
                    "end_steps_keep",
                    default=3,
                    min=0,
                    max=10,
                    step=1,
                    tooltip="Always compute the final N steps in full to preserve crisp skin pores and fabric micro-texture.",
                ),
                io.Int.Input(
                    "max_consecutive_skips",
                    default=2,
                    min=1,
                    max=6,
                    step=1,
                    tooltip="Maximum consecutive skipped steps before forcing a full 32-block refresh.",
                ),
                io.Boolean.Input(
                    "log_telemetry",
                    default=False,
                    optional=True,
                    tooltip="Log step compute/skip summary (and per-step L1 deltas when rel_l1_thresh == 0).",
                ),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(
        cls,
        model,
        enabled=True,
        rel_l1_thresh=0.14,
        start_step=4,
        end_steps_keep=3,
        max_consecutive_skips=2,
        log_telemetry=False,
    ) -> io.NodeOutput:
        m = model.clone()
        if not enabled:
            return io.NodeOutput(m)

        diffusion_model = getattr(m.model, "diffusion_model", None)
        if diffusion_model is None or diffusion_model.__class__.__name__ != "QwenImage21Transformer2DModel":
            raise RuntimeError("QwenImage21TeaCache only supports Qwen Image 2.1 models (QwenImage21Transformer2DModel)")

        state = {}

        def reset_state():
            state.clear()
            state["accum_l1"] = 0.0
            state["consec_skips"] = 0
            state["computed_steps"] = []
            state["skipped_steps"] = []
            state["prev_mod_inp"] = None
            state["cached_delta_h"] = None
            state["last_step_idx"] = -1
            state["last_t"] = None

        reset_state()

        def teacache_wrapper(executor, x, timestep, context, ref_latents=None, image_slots=None, transformer_options={}, **kwargs):
            dm = executor.class_obj
            step_idx, total_steps, is_new_run, t_val = _resolve_step_info(timestep, transformer_options, state)
            if is_new_run:
                reset_state()
            state["last_step_idx"] = step_idx
            state["last_t"] = t_val

            B, C, H, W = x.shape
            with torch.no_grad():
                target_in, temb, mod_inp = _compute_mod_inp_and_temb(dm, x, timestep)

                rel_l1_mod = None
                est_delta = None
                if state["prev_mod_inp"] is not None and state["prev_mod_inp"].shape == mod_inp.shape:
                    denom = state["prev_mod_inp"].float().abs().mean().clamp_min(1e-6)
                    rel_l1_mod = float(((mod_inp.float() - state["prev_mod_inp"].float()).abs().mean() / denom).item())
                    est_delta = _rescale_qwen21_rel_l1(t_val, rel_l1_mod)

                in_protected_start = step_idx < max(1, int(start_step))
                in_protected_end = (
                    total_steps is not None
                    and end_steps_keep > 0
                    and step_idx >= (total_steps - int(end_steps_keep))
                )
                can_consider_skip = (
                    rel_l1_thresh > 0.0
                    and not in_protected_start
                    and not in_protected_end
                    and state["cached_delta_h"] is not None
                    and state["cached_delta_h"].shape == target_in.shape
                    and est_delta is not None
                    and state["consec_skips"] < int(max_consecutive_skips)
                )

                should_skip = False
                if can_consider_skip and (state["accum_l1"] + est_delta < float(rel_l1_thresh)):
                    should_skip = True

                if should_skip:
                    state["accum_l1"] += est_delta
                    state["consec_skips"] += 1
                    state["prev_mod_inp"] = mod_inp.detach()
                    state["skipped_steps"].append(step_idx)

                    hidden_approx = target_in + state["cached_delta_h"].to(device=target_in.device, dtype=target_in.dtype)
                    if hidden_approx.dtype == torch.float16:
                        hidden_approx = hidden_approx.clamp(-65504, 65504)
                    out_tokens = dm.proj_out(dm.norm_out(hidden_approx, temb[:-1]))
                    if log_telemetry and total_steps is not None and step_idx == total_steps - 1:
                        logger.info(
                            "[Qwen21TeaCache Summary] computed=%d/%d skipped=%d skipped_idx=%s",
                            len(state["computed_steps"]),
                            total_steps,
                            len(state["skipped_steps"]),
                            state["skipped_steps"],
                        )
                    return out_tokens.transpose(1, 2).reshape(B, dm.out_channels, H, W)

            captured = {}

            def _capture_pre_norm_hook(_module, args):
                if args and torch.is_tensor(args[0]):
                    captured["hidden_after_blocks"] = args[0].detach()

            hook_handle = dm.norm_out.register_forward_pre_hook(_capture_pre_norm_hook)
            try:
                out = executor(x, timestep, context, ref_latents, image_slots, transformer_options, **kwargs)
            finally:
                hook_handle.remove()

            with torch.no_grad():
                hidden_after = captured.get("hidden_after_blocks", None)
                new_delta_h = (hidden_after - target_in) if (hidden_after is not None and hidden_after.shape == target_in.shape) else None
                if (
                    log_telemetry
                    and rel_l1_thresh == 0.0
                    and rel_l1_mod is not None
                    and new_delta_h is not None
                    and state["cached_delta_h"] is not None
                ):
                    d_denom = state["cached_delta_h"].float().abs().mean().clamp_min(1e-6)
                    rel_l1_delta = float(((new_delta_h.float() - state["cached_delta_h"].float()).abs().mean() / d_denom).item())
                    logger.info(
                        "[Qwen21TeaCache Telemetry] step=%d/%s t=%.4f rel_l1_mod=%.5f rel_l1_delta=%.5f",
                        step_idx,
                        total_steps,
                        t_val,
                        rel_l1_mod,
                        rel_l1_delta,
                    )
                state["cached_delta_h"] = new_delta_h
                state["prev_mod_inp"] = mod_inp.detach()
                state["accum_l1"] = 0.0
                state["consec_skips"] = 0
                state["computed_steps"].append(step_idx)

                if log_telemetry and total_steps is not None and step_idx == total_steps - 1:
                    logger.info(
                        "[Qwen21TeaCache Summary] computed=%d/%d skipped=%d skipped_idx=%s",
                        len(state["computed_steps"]),
                        total_steps,
                        len(state["skipped_steps"]),
                        state["skipped_steps"],
                    )

            return out

        m.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
            "qwen_image21_teacache",
            teacache_wrapper,
        )
        return io.NodeOutput(m)
