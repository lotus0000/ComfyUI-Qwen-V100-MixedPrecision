"""Keep the H3 UNet in VRAM while its own text encoder and VAEs load.

ComfyUI evicts the (non-dynamic) GGUF UNet to make room for the text encoder, copies 19 GB to system RAM and back for
every clip. The text encoder and the VAEs use dynamic VRAM: they stream whatever does not fit, so they can work in the
space that is left. Any other model still evicts the UNet as usual. H3_V100_RESIDENT=0 or the OFF file switches this off.
"""
import functools
import threading

import comfy.model_management as mm

from . import flag

AUX = {"MiniMaxH3TEModel_", "MiniMaxH3VideoVAE", "MiniMaxH3AudioVAE"}
_state = threading.local()


def _name(patcher):
    return type(getattr(patcher, "model", None)).__name__


def install():
    if getattr(mm.load_models_gpu, "_h3_v100", False):
        return
    load, free = mm.load_models_gpu, mm.free_memory

    @functools.wraps(load)
    def load_models_gpu(models, *args, **kwargs):
        models = list(models)
        before = getattr(_state, "aux", False)
        _state.aux = bool(models) and flag("H3_V100_RESIDENT") and all(_name(m) in AUX for m in models)
        try:
            return load(models, *args, **kwargs)
        finally:
            _state.aux = before

    @functools.wraps(free)
    def free_memory(memory_required, device, keep_loaded=[], *args, **kwargs):
        if getattr(_state, "aux", False):
            keep_loaded = list(keep_loaded) + [m for m in mm.current_loaded_models
                                               if not m.is_dead() and _name(m.model) == "MiniMaxH3" and m not in keep_loaded]
        return free(memory_required, device, keep_loaded, *args, **kwargs)

    load_models_gpu._h3_v100 = True
    mm.load_models_gpu, mm.free_memory = load_models_gpu, free_memory
