"""Fast MiniMax-H3 DiT path for Volta (sm_70): fused CUDA kernels, cached AdaLN output, on-GPU LoRA factors.

FP16 tensor-core inputs, FP32 accumulation and an FP32 residual stream, as in mixed.py, with the same weights. Only the
implementation changes:
  * Q4_K weights: dequantize + add the LoRA delta in FP32, then round once to FP16
  * attention: a WMMA kernel tuned for head dim 128 and long sequences
  * norm + modulation, q/k norm + RoPE, SwiGLU, gated residual: one pass each
  * AdaLN projections (40 % of the checkpoint) depend only on the timestep: computed once, then reused (GGUF only)
Switches for testing: a file named OFF next to this one (works at once, no restart) or H3_V100_FAST=0.
Single parts: H3_V100_FAST_BLOCKS=0, H3_V100_ADALN_CACHE=0, H3_V100_FAST_VAE=0, H3_V100_RESIDENT=0.
"""
import contextlib
import ctypes
import hashlib
import logging
import os
import types
import uuid

import torch

import comfy.model_management as mm
import comfy.ops

from . import kernels, mixed

HERE = os.path.dirname(os.path.abspath(__file__))
FP16_SAFE = 32768.0


def flag(name, default="1"):
    """True unless switched off by the environment or by the OFF file; checked on every use."""
    if os.environ.get("H3_V100_FAST", "1") == "0" or os.path.exists(os.path.join(HERE, "OFF")):
        return False
    return os.environ.get(name, default) != "0"


def persistent():
    """Allocations that outlive a block must stay out of ComfyUI's per-block allocation graph."""
    try:
        from comfy.model_prefetch import pause_malloc_graph
        return pause_malloc_graph()
    except ImportError:
        return contextlib.nullcontext()


_lib, _why = None, None


def lib():
    """The compiled kernels; raises kernels.Unavailable. A failure is remembered for the session."""
    global _lib, _why
    if _lib is None:
        if _why is None:
            try:
                _lib = kernels.Kernels()
                return _lib
            except (kernels.Unavailable, OSError, AttributeError) as e:
                _why = str(e)
        raise kernels.Unavailable(_why)
    return _lib


def is_volta(device=None):
    return torch.cuda.is_available() and tuple(torch.cuda.get_device_capability(device)) == (7, 0)


def available():
    if not flag("H3_V100_FAST") or not is_volta():
        return False
    try:
        lib()
        return True
    except kernels.Unavailable:
        return False


def why_not():
    return _why


def usable(x):
    """Kernels run on PyTorch's current device only."""
    return x.is_cuda and x.device.index == torch.cuda.current_device() and is_volta(x.device)


def _p(t):
    return t.data_ptr()


def _stream(t):
    return torch.cuda.current_stream(t.device).cuda_stream


def _ok(code, what):
    if code:
        raise RuntimeError(f"[H3-V100] {what} failed: CUDA error {code}")


# ---------------------------------------------------------------- weights

def _raw(w):
    return w.as_subclass(torch.Tensor) if type(w) is not torch.Tensor else w


def _lora_factors(patches):
    """[(strength, adapter, strength_model, offset, function)] -> [(up, down, scale)], or None if not plain LoRA."""
    out = []
    for strength, v, strength_model, offset, function in patches:
        w = getattr(v, "weights", None)
        if getattr(v, "name", None) != "lora" or w is None or strength_model != 1.0 or offset is not None or function is not None:
            return None
        up, down, alpha, mid, dora, reshape = w[:6]
        if mid is not None or dora is not None or reshape is not None or up.ndim != 2 or down.ndim != 2:
            return None
        out.append((up, down, float(strength) * (float(alpha) / down.shape[0] if alpha is not None else 1.0)))
    return out


def _pack_lora(factors, device):
    """Concatenate LoRAs along the rank and scale by powers of two so both factors use the FP16 range well."""
    A, B = [], []
    for up, down, scale in factors:
        a = down.to(device).float()
        b = up.to(device).float() * scale
        e = torch.floor(torch.log2(a.abs().amax(1).clamp_min(1e-30)))
        A.append(a * torch.exp2(-e)[:, None])
        B.append(b * torch.exp2(e)[None])
    A, B = torch.cat(A), torch.cat(B, 1)
    g = float(torch.floor(torch.log2(B.abs().amax().clamp_min(1e-30))))
    return (B * 2.0 ** -g).half(), A.half(), 2.0 ** g


class Weights:
    """FP16 weights, rebuilt on demand; LoRA factors of Q4_K layers stay on the GPU.

    Q4_K uses the fused kernel. Other GGUF types and float safetensors come from the loader's own, slower code."""

    def __init__(self):
        self.lora = {}

    def clear(self):
        self.lora.clear()

    @staticmethod
    def supports(layer):
        """False for quantized safetensors: those layers bring their own maths (and maybe rotated weights)."""
        w = getattr(layer, "weight", None)
        if w is None or layer.bias is not None:
            return False
        if hasattr(layer, "is_ggml_quantized"):
            return True
        return hasattr(layer, "comfy_cast_weights") and getattr(layer, "tensor_class", None) is None and not isinstance(w, comfy.ops.QuantizedTensor) and w.is_floating_point()

    @contextlib.contextmanager
    def open(self, layer, device):
        """The layer's weight in FP16 with its LoRAs."""
        if hasattr(layer, "is_ggml_quantized"):
            yield self.get(layer, device)
            return
        w, bias, stream = comfy.ops.cast_bias_weight(layer, dtype=torch.float16, device=device, bias_dtype=torch.float32, offloadable=True)
        try:
            yield w
        finally:
            comfy.ops.uncast_bias_weight(layer, w, bias, stream)

    def mm(self, layer, x):
        """x @ weight.T, FP16 in, FP32 out."""
        with self.open(layer, x.device) as w:
            return _mm(x, w)

    def get(self, layer, device):
        w = layer.weight
        qt = getattr(getattr(w, "tensor_type", None), "name", None)
        if qt != "Q4_K" or w.device != device:
            return layer.cast_bias_weight(None, dtype=torch.float16, device=device, bias_dtype=torch.float32)[0]
        shape = tuple(w.tensor_shape)
        patches = [p for plist, _ in getattr(w, "patches", []) for p in plist]
        packed = None
        if patches:
            sig = tuple((p[0], id(p[1]), p[2]) for p in patches)
            hit = self.lora.get(id(layer))
            if hit is None or hit[0] != sig:
                f = _lora_factors(patches)
                with persistent():
                    hit = (sig, patches, None if f is None else _pack_lora(f, device))
                self.lora[id(layer)] = hit
            packed = hit[2]
            if packed is None:
                return layer.cast_bias_weight(None, dtype=torch.float16, device=device, bias_dtype=torch.float32)[0]
        raw = _raw(w)
        out = torch.empty(shape, dtype=torch.float16, device=device)
        delta, ds = None, 0.0
        if packed is not None:
            delta, ds = torch.mm(packed[0], packed[1], out_dtype=torch.float32), packed[2]
        _ok(lib().h3_dq4k(_p(raw), _p(out), None if delta is None else _p(delta), ds, out.numel() // 256, 0, _stream(out)), "dequant")
        return out


def _mm(x, w, y=None):
    """x @ w.T with FP16 inputs and FP32 accumulation. cuBLAS is fastest in slices of about 7k output columns."""
    if y is None:
        y = torch.empty((x.shape[0], w.shape[0]), dtype=torch.float32, device=x.device)
    for a in range(0, w.shape[0], 7168):
        torch.mm(x, w[a:a + 7168].t(), out_dtype=torch.float32, out=y[:, a:a + 7168])
    return y


# ---------------------------------------------------------------- block

def _segs(segments):
    s = kernels.Segs()
    s.n = len(segments)
    for i, (_, end, row) in enumerate(segments):
        s.end[i], s.row[i] = end, int(row)
    return s


def _norm_mod(x, w, shift, scale, segs, eps):
    n, c = x.shape
    out = torch.empty((n, c), dtype=torch.float16, device=x.device)
    amax = torch.zeros(1, device=x.device)
    _ok(lib().h3_norm_mod(_p(x), _p(w), _p(shift), _p(scale), _p(out), _p(amax), n, c, eps, segs, _stream(x)), "norm_mod")
    return out, amax


def _mod_fp32(x, norm, shift, scale, segments):
    h = norm(x)
    for a, b, row in segments:
        h[a:b].mul_(1.0 + scale[row]).add_(shift[row])
    return h


def _rescale(h):
    s = float(h.abs().amax()) / FP16_SAFE
    return (h / s).half(), s


def attention(h, w, scale, rope, qw, kw, heads, eps, stats=None):
    """h [N, C] FP16, times the qkv weight and `scale` -> attention output [N, heads*128] FP16 and the factor to multiply it with.

    The FP32 qkv values only exist for one slice of tokens at a time."""
    n, d, c = h.shape[0], 128, heads * 128
    dev = h.device
    buf = torch.empty((3, heads, n, d), dtype=torch.float16, device=dev)
    q, k, v = buf.unbind(0)
    vmax = torch.zeros(1, device=dev)
    half_rot = 0 if rope is None else rope.shape[-3]

    def slices(weight):
        start = 0
        for part in mixed.slices(h):
            y = _mm(part, weight)
            if scale != 1.0:
                y.mul_(scale)
            yield start, y
            del y                           # before the next slice is allocated
            start += part.shape[0]

    for a, y in slices(w):
        o = a * d * 2
        _ok(lib().h3_qkv(_p(y), None, _p(qw), _p(kw), None if rope is None else _p(rope) + a * half_rot * 16, half_rot,
                         _p(q) + o, _p(k) + o, _p(v) + o, _p(vmax), 3 * c, c, d, 1, n, heads, d, eps, _stream(h), rows=y.shape[0]), "qkv")
        del y
    vmax, vs = float(vmax), 1.0
    if not vmax <= FP16_SAFE:
        vs = vmax / FP16_SAFE
        for a, y in slices(w[2 * c:]):
            v[:, a:a + y.shape[0]] = (y / vs).half().view(-1, heads, d).transpose(0, 1)
    if stats is not None:
        stats.append((vmax,))
    o = torch.empty((n, c), dtype=torch.float16, device=dev)
    _ok(lib().h3_attn(_p(q), _p(k), _p(v), _p(o), n * d * 2, d * 2, d * 2, c * 2, heads, n, n, d ** -0.5, d, 1, 0, 0, _stream(h)), "attention")
    return o, vs


def _gate(x, y, gate, ys, segs, bias=None):
    _ok(lib().h3_gate(_p(x), _p(y), None if bias is None else _p(bias), _p(gate), ys, x.shape[0], x.shape[1], segs, _stream(x)), "gate")


# Set by nodes that need their own attention function; the block then runs on the PyTorch path.
OTHERS_ATTENTION = ("optimized_attention_override", "torus")


def make_block_forward(block, weights, original):
    attn, mlp = block.attn, block.mlp
    own = (mixed.attention_forward, mixed.mlp_forward)

    def replaced(module):
        """Did a node after this one patch the module's forward?"""
        f = module.__dict__.get("forward")
        return f is not None and getattr(f, "__func__", None) not in own

    def cast(p, x):
        return mm.cast_to(p, dtype=torch.float32, device=x.device)

    def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention_override=None, **kw):
        if (not flag("H3_V100_FAST_BLOCKS") or attention_override is not None or kw.get("attention") is not None or x.dtype != torch.float32 or not x.is_contiguous()
                or not usable(x) or len(mod_segments) > kernels.MAXSEG or any(torch.is_tensor(r) for _, _, r in mod_segments)
                or any(k in transformer_options for k in OTHERS_ATTENTION) or replaced(attn) or replaced(mlp)):
            if attention_override is not None:
                kw["attention"] = attention_override
            return original(x, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options, **kw)
        dev, segs = x.device, _segs(mod_segments)
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = (t.contiguous() for t in self.adaln_proj(t_emb))
        stats = transformer_options.get("h3_v100_stats")
        # attention
        h, amax = _norm_mod(x, cast(self.norm1.weight, x), shift_a, scale_a, segs, self.norm1.eps)
        s = 1.0
        if not float(amax) <= FP16_SAFE:
            h, s = _rescale(_mod_fp32(x, self.norm1, shift_a, scale_a, mod_segments))
        with weights.open(attn.qkv_proj, dev) as w:
            o, vs = attention(h, w, s, rope_freqs, cast(attn.q_norm.weight, x), cast(attn.k_norm.weight, x), attn.heads, attn.q_norm.eps, stats)
        del h, w
        y = weights.mm(attn.out_proj, o)
        del o
        _gate(x, y, gate_a, vs, segs)
        del y
        # mlp, in slices of tokens: the FP32 output of fc1 is by far the largest buffer
        h, amax = _norm_mod(x, cast(self.norm2.weight, x), shift_m, scale_m, segs, self.norm2.eps)
        s = 1.0
        if not float(amax) <= FP16_SAFE:
            h, s = _rescale(_mod_fp32(x, self.norm2, shift_m, scale_m, mod_segments))
        out = torch.empty_like(x)
        with weights.open(mlp.fc1, dev) as w1, weights.open(mlp.fc2, dev) as w2:
            for part, target in zip(mixed.slices(h), mixed.slices(out)):
                y = _mm(part, w1)
                if s != 1.0:
                    y.mul_(s)
                act = torch.empty((y.shape[0], y.shape[1] // 2), dtype=torch.float16, device=dev)
                amax = torch.zeros(1, device=dev)
                _ok(lib().h3_swiglu(_p(y), None, _p(act), _p(amax), *act.shape, _stream(x)), "swiglu")
                rescale = 1.0
                if not float(amax) <= FP16_SAFE:
                    g, u = y.chunk(2, dim=-1)
                    act, rescale = _rescale(torch.nn.functional.silu(g).mul_(u))
                del y
                _mm(act, w2, target)
                if rescale != 1.0:
                    target.mul_(rescale)
                del act
        _gate(x, out, gate_m, 1.0, segs)
        return x

    return types.MethodType(forward, block)


# ---------------------------------------------------------------- AdaLN cache

def _bytes(t):
    return _raw(t).detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes()


def _weight_ident(linear):
    """Content identity of one projection: samples of the weight plus the whole bias."""
    ident = getattr(linear, "_h3_ident", None)
    if ident is None:
        h = hashlib.sha1(repr((tuple(linear.weight.shape), str(getattr(linear.weight, "tensor_type", None)))).encode())
        raw = _raw(linear.weight).detach().reshape(-1)
        n, k = raw.numel(), 1 << 16
        for f in range(5):
            o = max(0, (n - k) * f // 4)
            h.update(_bytes(raw[o:o + k].clone()))
        if linear.bias is not None:
            h.update(_bytes(linear.bias))
        ident = linear._h3_ident = h.hexdigest()
    return ident


def _patch_ident(patches):
    if not patches:
        return ""
    h = hashlib.sha1()
    for p in patches:
        h.update(repr((p[0], p[2], p[3])).encode())
        for t in getattr(p[1], "weights", p[1]):
            h.update(_bytes(t) if torch.is_tensor(t) else repr(t).encode())
    return h.hexdigest()


class AdalnStore:
    """(weights, patches, timestep embedding) -> projection output, in RAM; the most recent ones also on disk."""
    LIMIT, ON_DISK = 50 * 24, 50 * 8        # timesteps: about 1.4 GB of RAM at most, 0.5 GB of disk
    data, used, dirty, loaded, last, run = {}, {}, False, False, (None, None), 0

    @classmethod
    def path(cls):
        return os.path.join(kernels.cache_dir(), "adaln.pt")

    @classmethod
    def sig(cls, t_emb):
        if cls.last[0] is not t_emb:
            cls.last = (t_emb, hashlib.sha1(_bytes(t_emb)).hexdigest())
        return cls.last[1]

    @classmethod
    def get(cls, key):
        if not cls.loaded:
            cls.loaded = True
            try:
                if os.path.exists(cls.path()):
                    cls.data.update(torch.load(cls.path(), map_location="cpu", weights_only=True))
            except Exception as e:
                logging.warning("[H3-V100] ignoring unreadable AdaLN cache: %s", e)
        v = cls.data.get(key)
        if v is not None:
            cls.used[key] = cls.run
        return v

    @classmethod
    def put(cls, key, value):
        if len(cls.data) >= cls.LIMIT:
            old = [k for k in cls.data if cls.used.get(k, -1) < cls.run]
            if not old:
                return                      # one run with more timesteps than fit: the rest is computed every time
            for k in old:
                del cls.data[k]
        cls.data[key], cls.used[key] = value.cpu(), cls.run
        cls.dirty = True

    @classmethod
    def end_run(cls):
        cls.last = (None, None)
        cls.run += 1
        if not cls.dirty:
            return
        cls.dirty = False
        keep = sorted(cls.data, key=lambda k: cls.used.get(k, -1))[-cls.ON_DISK:]
        try:
            os.makedirs(os.path.dirname(cls.path()), exist_ok=True)
            torch.save({k: cls.data[k] for k in keep}, cls.path() + ".tmp")
            os.replace(cls.path() + ".tmp", cls.path())
        except (OSError, RuntimeError) as e:
            logging.warning("[H3-V100] AdaLN cache not saved: %s", e)


class CachedAdaln(torch.nn.Module):
    """Stands in for AdalnProj. The real projection stays on the CPU and only runs for timesteps not seen before."""

    def __init__(self, original, patches, key, model):
        super().__init__()
        self._o = (original, model)      # in a tuple: not registered, so the patcher neither loads nor counts it
        self.expand, self.patches, self.key = original.expand, patches, key
        self.ident, self.gpu = None, {}

    def _later_patches(self):
        """Patches of LoRA loaders placed after the node."""
        patcher = getattr(self._o[1], "current_patcher", None)
        return patcher.patches.get(self.key, []) if patcher is not None else []

    def _compute(self, t_emb, patches):
        o = self._o[0]
        o.linear.weight.patches = [(patches, self.key)] if patches else []
        try:
            return type(o).forward(o, t_emb)
        finally:
            o.linear.weight.patches = []

    def forward(self, t_emb):
        later = self._later_patches()
        if later:
            return self._compute(t_emb, self.patches + later)
        sig = AdalnStore.sig(t_emb)
        v = self.gpu.get(sig)
        return v if v is not None else self._fill(sig, t_emb)

    def _fill(self, sig, t_emb):
        with persistent():
            if self.ident is None:
                self.ident = _weight_ident(self._o[0].linear) + _patch_ident(self.patches)
            v = AdalnStore.get(self.ident + sig)
            if v is None:
                v = torch.cat(self._compute(t_emb, self.patches), dim=-1)
                AdalnStore.put(self.ident + sig, v)
            v = tuple(t.contiguous() for t in v.to(t_emb.device).chunk(self.expand, dim=-1))
            if len(self.gpu) >= 8:
                self.gpu.clear()
            self.gpu[sig] = v
        return v


def patch(patched, dm, prefix="diffusion_model."):
    """Install the fast path on a cloned ModelPatcher. Returns a description for the log."""
    import comfy.patcher_extension as pe
    weights = Weights()
    done, adaln = [], []
    if flag("H3_V100_FAST_BLOCKS"):
        fast = 0
        for i, block in enumerate(dm.blocks):
            if all(Weights.supports(x) for x in (block.attn.qkv_proj, block.attn.out_proj, block.mlp.fc1, block.mlp.fc2)) and block.attn.head_dim == 128:
                patched.add_object_patch(f"{prefix}blocks.{i}.forward", make_block_forward(block, weights, types.MethodType(type(block).forward, block)))
                fast += 1
        done.append(f"{fast} of {len(dm.blocks)} blocks on the fused kernels")
    if flag("H3_V100_ADALN_CACHE") and not dm.use_adaln_curves:
        saved = 0
        for i, block in enumerate(dm.blocks):
            o = block.adaln_proj
            key = f"{prefix}blocks.{i}.adaln_proj.linear."
            if key + "bias" in patched.patches:
                continue
            if type(o).__name__ == CachedAdaln.__name__:    # another clone is loaded right now, maybe from another copy of this code
                o = o._o[0]
            elif not hasattr(o.linear, "is_ggml_quantized") or getattr(o.linear.weight, "tensor_type", None) is None:
                continue                        # other loaders stream these weights themselves
            else:
                saved += mm.module_size(o)
            key += "weight"
            p = patched.patches.pop(key, [])
            adaln.append(CachedAdaln(o, p, key, patched.model))
            patched.add_object_patch(f"{prefix}blocks.{i}.adaln_proj", adaln[-1])
        if adaln:
            patched.size = max(1, mm.module_size(patched.model) - saved)
            # The projections are not loaded any more, so this is another set of weights than the unpatched model's.
            patched.patches_uuid = uuid.uuid5(uuid.NAMESPACE_OID, f"h3_v100 {patched.patches_uuid}")
            done.append("AdaLN outputs cached")

    def release(*args, **kwargs):
        weights.clear()
        for m in adaln:
            m.gpu.clear()
    patched.add_callback(pe.CallbacksMP.ON_DETACH, release)
    patched.add_callback(pe.CallbacksMP.ON_CLEANUP, lambda *a, **k: AdalnStore.end_run())
    return ", ".join(done), weights
