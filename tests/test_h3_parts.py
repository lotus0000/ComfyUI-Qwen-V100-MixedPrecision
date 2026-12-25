"""The parts of the H3 node that need no GPU."""
import importlib

import pytest
import torch


@pytest.fixture
def part(repo):
    return lambda name: importlib.import_module(f"{repo.__name__}.{name}")


def test_kernels_say_why_they_are_unavailable(part, monkeypatch):
    h3 = part("h3_v100")
    assert not h3.available()               # no Volta card
    tries = []

    def no_nvrtc():
        tries.append(1)
        raise h3.kernels.Unavailable("no NVRTC")
    monkeypatch.setattr(h3, "is_volta", lambda *a: True)
    monkeypatch.setattr(h3.kernels, "Kernels", no_nvrtc)
    monkeypatch.setattr(h3, "_why", None)
    assert not h3.available() and not h3.available()
    assert h3.why_not() == "no NVRTC" and len(tries) == 1


@pytest.mark.parametrize("inputs, linked, expected", [
    ({"enabled": True}, None, True),
    ({"enabled": False}, None, False),
    ({}, None, True),
    ({"enabled": ["5", 0]}, True, True),
    ({"enabled": ["5", 0]}, False, False),
])
def test_active_reads_the_workflow(part, inputs, linked, expected):
    active = part("h3_v100.active")
    if linked is not None:
        active.remember("7", linked)
    assert active.in_graph({"1": {"class_type": "KSampler", "inputs": {}}, "7": {"class_type": "MiniMaxH3V100", "inputs": inputs}}) is expected


def test_not_active_without_the_node_or_outside_a_run(part):
    active = part("h3_v100.active")
    assert not active.in_graph({"1": {"class_type": "KSampler", "inputs": {"enabled": True}}})
    assert not active.active()


def test_adaln_store(part, monkeypatch, tmp_path):
    h3 = part("h3_v100")

    class Store(h3.AdalnStore):
        LIMIT, ON_DISK = 4, 2
        data, used, loaded = {}, {}, True
        path = classmethod(lambda cls: str(tmp_path / "adaln.pt"))

    for i in range(6):                      # one run with more entries than fit: the first ones stay, nothing thrashes
        Store.put(str(i), torch.full((1,), float(i)))
    assert sorted(Store.data) == ["0", "1", "2", "3"]
    Store.end_run()
    Store.put("new", torch.ones(1))         # the next run replaces what it does not use
    assert Store.get("new") is not None and len(Store.data) == 1
    Store.end_run()
    assert torch.load(tmp_path / "adaln.pt", weights_only=True).keys() == {"new"}
    Store.data, Store.loaded = {}, False
    assert Store.get("new") == 1
