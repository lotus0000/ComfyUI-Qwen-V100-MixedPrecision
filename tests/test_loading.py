"""What has to hold on every machine: the repository loads, changes nothing by itself, and the H3 node steps aside."""
import importlib
import logging
import sys

import pytest
from conftest import BEFORE, load, node_list, program_wide

ALL = {"QwenV100MixedPrecision", "TextEncodeQwenImage21Fast", "QwenImage21TeaCache", "MiniMaxH3V100"}


def test_all_nodes_load(nodes):
    assert set(nodes) == ALL


def test_h3_schema(nodes):
    schema = nodes["MiniMaxH3V100"].define_schema()
    assert schema.display_name == "MiniMax-H3 V100 Speed-up"
    assert [i.id for i in schema.inputs] == ["model", "enabled"]
    assert schema.category == nodes["QwenV100MixedPrecision"].define_schema().category


def test_loading_patches_nothing(nodes):
    assert program_wide() == BEFORE


@pytest.mark.parametrize("module, lost", [
    ("comfy.ldm.qwen_image21.model", ALL - {"MiniMaxH3V100"}),      # a ComfyUI that does not know Qwen Image 2.1
])
def test_missing_part_of_comfyui_costs_only_its_nodes(monkeypatch, module, lost):
    monkeypatch.setitem(sys.modules, module, None)
    assert set(node_list(load("v100_nodes_partial"))) == ALL - lost


def test_disabled_returns_the_same_model(nodes, model):
    assert nodes["MiniMaxH3V100"].execute(model, enabled=False).args[0] is model
    assert program_wide() == BEFORE


@pytest.mark.parametrize("platform, reason", [("linux", "no CUDA device"), ("win32", "only Linux is supported")])
def test_without_cuda_or_linux_returns_the_same_model_and_says_so_once(repo, nodes, model, monkeypatch, caplog, platform, reason):
    node = importlib.import_module(repo.__name__ + ".h3_node")
    monkeypatch.setattr(node.sys, "platform", platform)
    monkeypatch.setattr(node.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(node, "_said", set())
    with caplog.at_level(logging.INFO):
        for _ in range(3):
            assert nodes["MiniMaxH3V100"].execute(model, enabled=True).args[0] is model
    assert [r.message for r in caplog.records if "H3-V100" in r.message] == [f"[H3-V100] model unchanged: {reason}"]
    assert program_wide() == BEFORE


@pytest.mark.parametrize("capability, reason", [((8, 6), "not a Volta card"), ((7, 5), "not a Volta card"), ((7, 0), "not a MiniMax-H3 video model")])
def test_other_card_or_model(repo, nodes, model, monkeypatch, caplog, capability, reason):
    import torch
    node = importlib.import_module(repo.__name__ + ".h3_node")
    monkeypatch.setattr(node.sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: capability)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "Some card")
    monkeypatch.setattr("comfy.model_management.get_torch_device", lambda: torch.device("cuda:0"))
    monkeypatch.setattr(node, "_said", set())
    with caplog.at_level(logging.INFO):
        assert nodes["MiniMaxH3V100"].execute(model, enabled=True).args[0] is model
    assert reason in caplog.text
    assert program_wide() == BEFORE
