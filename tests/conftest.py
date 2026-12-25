"""Loads this repository the way ComfyUI does. COMFYUI_PATH: a ComfyUI checkout; default: the one this folder is installed in."""
import asyncio
import importlib.util
import os
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("COMFYUI_PATH") or os.path.dirname(os.path.dirname(ROOT)))
sys.argv = ["main.py", "--cpu"]

import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()

import comfy.ldm.minimax.vae  # noqa: E402
import comfy.model_management as mm  # noqa: E402
import comfy.model_patcher  # noqa: E402


def program_wide():
    """The ComfyUI functions that the H3 part replaces when it is in use."""
    return mm.load_models_gpu, mm.free_memory, comfy.ldm.minimax.vae.ViT3DDecoder.forward


BEFORE = program_wide()


def load(name="v100_nodes"):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "__init__.py"), submodule_search_locations=[ROOT])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def node_list(module):
    async def get():
        return await (await module.comfy_entrypoint()).get_node_list()
    return {cls.define_schema().node_id: cls for cls in asyncio.run(get())}


@pytest.fixture(scope="session")
def repo():
    return load()


@pytest.fixture(scope="session")
def nodes(repo):
    return node_list(repo)


@pytest.fixture
def model():
    """A ModelPatcher around something that is not MiniMax-H3."""
    import torch
    inner = torch.nn.Module()
    inner.diffusion_model = torch.nn.Linear(4, 4)
    inner.model_config = types.SimpleNamespace(memory_usage_factor=1.0)
    return comfy.model_patcher.ModelPatcher(inner, torch.device("cpu"), torch.device("cpu"))
