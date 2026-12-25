"""The MiniMax-H3 V100 Speed-up node: MODEL in, MODEL out."""
import logging
import sys
import types

import torch

from comfy_api.latest import io

_said = set()


def _say(text, level=logging.WARNING):
    """Log every message once per session."""
    if text not in _said:
        _said.add(text)
        logging.log(level, "[H3-V100] %s", text)


def _obstacle(model):
    """Why this model or this machine is not for the node, or None."""
    import comfy.model_management as mm
    if sys.platform != "linux":
        return "only Linux is supported"
    if not torch.cuda.is_available():
        return "no CUDA device"
    device = mm.get_torch_device()
    if device.type != "cuda":
        return f"ComfyUI runs on {device.type}"
    if tuple(torch.cuda.get_device_capability(device)) != (7, 0):
        return f"{torch.cuda.get_device_name(device)} is not a Volta card (Tesla V100, Titan V, Quadro GV100)"
    try:
        from comfy.ldm.minimax.model import MiniMaxH3Model
    except ImportError:
        return "this ComfyUI version does not know MiniMax-H3"
    dm = getattr(getattr(model, "model", None), "diffusion_model", None)
    if type(dm) is not MiniMaxH3Model:
        return f"{type(dm).__name__} is not a MiniMax-H3 video model"
    patched = [k for k in model.object_patches if k.startswith("diffusion_model.") and k.endswith((".attn.forward", ".mlp.forward")) or k == "diffusion_model.blocks.0.forward"]
    if patched:
        return "another node already changed the H3 blocks of this model"
    return None


def speed_up(model):
    from comfy.ldm.minimax.model import MLP, Attention
    from . import h3_v100
    from .h3_v100 import mixed, residency, vae
    patched = model.clone()
    dm = patched.model.diffusion_model
    patched.set_model_compute_dtype(torch.float32)
    for name, module in dm.named_modules():
        if isinstance(module, Attention):
            patched.add_object_patch(f"diffusion_model.{name}.forward", types.MethodType(mixed.attention_forward, module))
        elif isinstance(module, MLP):
            patched.add_object_patch(f"diffusion_model.{name}.forward", types.MethodType(mixed.mlp_forward, module))
    if h3_v100.available():
        residency.install()
        vae.install()
        description, _ = h3_v100.patch(patched, dm)
        residency.mark(patched)
        _say(f"on: {description}", logging.INFO)
    elif h3_v100.why_not():
        _say(f"using the slower PyTorch path: {h3_v100.why_not()}")
    else:
        _say("fast kernels switched off; using the slower PyTorch path")
    return patched


class MiniMaxH3V100(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3V100",
            display_name="MiniMax-H3 V100 Speed-up",
            category="model/patch",
            description="Runs MiniMax-H3 video on the FP16 tensor cores of a Tesla V100 with FP32 accumulation. "
                        "Put it after the last LoRA loader and before the sampler. On other cards and models it does nothing.",
            inputs=[
                io.Model.Input("model"),
                io.Boolean.Input("enabled", default=True, tooltip="Off: the model passes through unchanged."),
            ],
            outputs=[io.Model.Output()],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model, enabled=True):
        from .h3_v100 import active
        node_id = getattr(getattr(cls, "hidden", None), "unique_id", None)
        if node_id is not None:
            active.remember(node_id, enabled)
        if not enabled:
            return io.NodeOutput(model)
        reason = _obstacle(model)
        if reason is not None:
            _say(f"model unchanged: {reason}")
            return io.NodeOutput(model)
        return io.NodeOutput(speed_up(model))
