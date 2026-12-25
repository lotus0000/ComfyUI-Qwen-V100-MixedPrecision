"""Speed-ups for Qwen Image and MiniMax-H3 on NVIDIA Volta cards (Tesla V100, sm_70). Nothing in ComfyUI is changed at import."""
import importlib
import logging

from comfy_api.latest import ComfyExtension
from typing_extensions import override

# (module, node classes); a module that this ComfyUI version cannot load only costs its own nodes
_MODULES = (
    ("qwen_v100", ("QwenV100MixedPrecision",)),
    ("qwen21_fast", ("TextEncodeQwenImage21Fast", "QwenImage21TeaCache")),
    ("h3_node", ("MiniMaxH3V100",)),
)


def _nodes():
    found = []
    for module, names in _MODULES:
        try:
            m = importlib.import_module("." + module, __name__)
            found += [getattr(m, n) for n in names]
        except Exception as e:
            logging.warning("[V100] %s not available with this ComfyUI: %s: %s", ", ".join(names), type(e).__name__, e)
    return found


class V100Extension(ComfyExtension):
    @override
    async def get_node_list(self):
        return _nodes()


async def comfy_entrypoint() -> V100Extension:
    return V100Extension()
