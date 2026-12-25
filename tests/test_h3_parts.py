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


GB = 1024 ** 3


@pytest.mark.parametrize("prompt, need, kept", [
    ({"1": {"class_type": "VAEDecode", "inputs": {}}}, 1 * GB, False),
    ({"1": {"class_type": "VAEDecode", "inputs": {}}, "2": {"class_type": "MiniMaxH3V100", "inputs": {"enabled": False}}}, 1 * GB, False),
    ({"1": {"class_type": "VAEDecode", "inputs": {}}, "2": {"class_type": "MiniMaxH3V100", "inputs": {"enabled": True}}}, 1 * GB, True),
    ({"1": {"class_type": "VAEDecode", "inputs": {}}, "2": {"class_type": "MiniMaxH3V100", "inputs": {"enabled": True}}}, 15 * GB, False),
])
def test_unet_only_stays_loaded_beside_the_node_and_if_it_fits(part, monkeypatch, prompt, need, kept):
    """A UNet that went through the node earlier, and then a workflow that loads the video VAE."""
    residency, active = part("h3_v100.residency"), part("h3_v100.active")
    mm = residency.mm

    def patcher(name, marked):
        inner = type(name, (), {})()
        return type("Patcher", (), {"model": inner, "is_dead": lambda self: False, "get_attachment": lambda self, key: marked, "loaded_size": lambda self: 18 * GB})()
    unet, vae = patcher("MiniMaxH3", True), patcher("MiniMaxH3VideoVAE", None)
    loaded = type("Loaded", (), {"model": unet, "is_dead": lambda self: False})()
    seen = []
    monkeypatch.setattr(mm, "current_loaded_models", [loaded])
    monkeypatch.setattr(mm, "get_total_memory", lambda device: 32 * GB)
    monkeypatch.setattr(mm, "free_memory", lambda memory, device, keep_loaded=[], *a, **k: seen.append(list(keep_loaded)))
    monkeypatch.setattr(mm, "load_models_gpu", lambda models, memory_required=0, *a, **k: mm.free_memory(1, "cuda", keep_loaded=[]))
    monkeypatch.setattr(active, "running_prompt", lambda: prompt)
    residency.install()
    mm.load_models_gpu([vae], memory_required=need)
    assert seen == [[loaded] if kept else []]


def test_slices_cover_everything(part):
    mixed = part("h3_v100.mixed")
    for n in (1, 8192, 8193, 18870, 60000):
        parts = mixed.slices(torch.arange(n))
        assert max(len(p) for p in parts) <= 8192 and torch.equal(torch.cat(parts), torch.arange(n))
