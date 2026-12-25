"""Keep the H3 UNet in VRAM while its own text encoder and VAEs load.

ComfyUI evicts the (non-dynamic) GGUF UNet to make room for the text encoder, copies 19 GB to system RAM and back for
every clip. The text encoder and the VAEs use dynamic VRAM: they stream whatever does not fit, so they can work in the
space that is left. If their calculation needs more than that, if any other model loads, or in a workflow without
the node, the UNet is evicted as usual. A changed LoRA set is exchanged in place instead of reloading the UNet. H3_V100_RESIDENT=0 or the OFF file switches this off.
"""
import functools
import logging
import threading

import comfy.model_management as mm
import comfy.utils

from . import flag
from .active import active

AUX = {"MiniMaxH3TEModel_", "MiniMaxH3VideoVAE", "MiniMaxH3AudioVAE"}
_state = threading.local()


def _name(patcher):
    return type(getattr(patcher, "model", None)).__name__


STREAMING = 3 * 1024 ** 3     # room for the weights of the text encoder or VAE on their way through


def _fits(unet, device):
    """Is there room for the other model's calculation beside the UNet? If not, it has to go, as without the node."""
    room = mm.get_total_memory(device) - unet.loaded_size() - mm.extra_reserved_memory()
    logging.debug("[H3-V100] %.1f GB beside the UNet, %.1f GB needed", room / 1e9, _state.need / 1e9)
    return room >= _state.need + STREAMING


MARK = "h3_v100"          # attachment of a ModelPatcher that went through the node


def _ours(patcher):
    return _name(patcher) == "MiniMaxH3" and patcher.get_attachment(MARK) is not None


def mark(patcher):
    import comfy.patcher_extension as pe
    patcher.set_attachments(MARK, True)

    def loaded(p, *args, **kwargs):         # tells which set of weights is in VRAM: the node's or the plain model's
        p.model._h3_v100_uuid = p.model.current_weight_patches_uuid
    patcher.add_callback_with_key(pe.CallbacksMP.ON_LOAD, MARK, loaded)


def _swap_loras(m):
    """Exchange the LoRA set of a loaded GGUF UNet in place.

    ComfyUI unloads the whole model to change patches, because it bakes them into ordinary weights. Quantized GGUF
    weights are never modified: the patches only hang on the tensor and are merged when a layer runs.
    """
    model = m.model
    current = model.current_weight_patches_uuid
    if current is None or current == m.patches_uuid or getattr(model, "_h3_v100_uuid", None) != current or model.model_lowvram or model.model_loaded_weight_memory <= 0:
        return
    if m.weight_wrapper_patches or m.forced_hooks is not None or m.is_dynamic() or any(b.inplace_update for b in m.backup.values()):
        return
    params = dict(model.named_parameters())
    if any(k not in params for k in (*m.patches, *m.backup)):
        return
    for p in params.values():
        if getattr(p, "patches", None):
            p.patches = []
    # The few ordinary weights a LoRA touches are baked: put the originals back, then let ComfyUI bake the new set.
    originals = dict(m.backup)
    m.backup.clear()
    for k, b in originals.items():
        comfy.utils.set_attr_param(model, k, b.weight if k in m.patches else b.weight.to(m.load_device))
    for k, patches in m.patches.items():
        kind = getattr(getattr(params[k], "tensor_type", None), "name", None)
        if k in originals or kind in (None, "F32", "F16"):
            m.patch_weight_to_device(k, device_to=m.load_device)
        else:
            params[k].patches = [(patches, k)]
    model.current_weight_patches_uuid = model._h3_v100_uuid = m.patches_uuid


def install():
    """Once per session, on the node's first run. A private copy of this code may have done it already."""
    if getattr(mm.load_models_gpu, "_h3_v100", False):
        return
    load, free = mm.load_models_gpu, mm.free_memory

    @functools.wraps(load)
    def load_models_gpu(models, memory_required=0, *args, **kwargs):
        models = list(models)
        before = getattr(_state, "aux", False), getattr(_state, "need", 0)
        _state.need = memory_required
        _state.aux = bool(models) and flag("H3_V100_RESIDENT") and all(_name(m) in AUX for m in models) and active()
        if _state.aux is False and flag("H3_V100_RESIDENT"):
            for m in models:
                if _ours(m):
                    _swap_loras(m)
        try:
            return load(models, memory_required, *args, **kwargs)
        finally:
            _state.aux, _state.need = before

    @functools.wraps(free)
    def free_memory(memory_required, device, keep_loaded=[], *args, **kwargs):
        if getattr(_state, "aux", False):
            keep_loaded = list(keep_loaded) + [m for m in mm.current_loaded_models if not m.is_dead() and _ours(m.model)
                                               and m not in keep_loaded and _fits(m.model, device)]
        return free(memory_required, device, keep_loaded, *args, **kwargs)

    load_models_gpu._h3_v100 = True
    mm.load_models_gpu, mm.free_memory = load_models_gpu, free_memory
