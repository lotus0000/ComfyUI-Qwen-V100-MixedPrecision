"""Fast MiniMax-H3 DiT path for Volta (sm_70): fused CUDA kernels, cached AdaLN output, on-GPU LoRA factors.

Keeps the numerics policy of the mixed-precision patch (FP16 tensor-core inputs, FP32 accumulation, FP32 residual
stream) and the same GGUF weights. Only the implementation changes:
  * Q4_K weights: dequantize + add the LoRA delta in FP32, then round once to FP16
  * attention: a WMMA kernel tuned for head dim 128 and long sequences
  * norm + modulation, q/k norm + RoPE, SwiGLU, gated residual: one pass each
  * AdaLN projections (40 % of the checkpoint) depend only on the timestep: computed once, then reused
Off switches: create a file named OFF next to this one (works at once, no restart), or set H3_V100_FAST=0.
Single parts: H3_V100_FAST_BLOCKS=0, H3_V100_ADALN_CACHE=0, H3_V100_FAST_VAE=0, H3_V100_RESIDENT=0.
"""
import contextlib
import ctypes
import hashlib
import logging
import os
import types

import torch

import comfy.model_management as mm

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


_lib = None


def lib():
    global _lib
    if _lib is None:
        L = ctypes.CDLL(os.path.join(HERE, "libh3v100.so"))
        P, I, F, Q = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_int64
        L.h3_attn.argtypes = [P, P, P, P, Q, Q, Q, Q, I, I, I, F, I, I, Q, Q, P]
        L.h3_dq4k.argtypes = [P, P, P, F, Q, I, P]
        L.h3_norm_mod.argtypes = [P, P, P, P, P, P, I, I, F, I, P, P, P]
        L.h3_gate.argtypes = [P, P, P, P, F, I, I, I, P, P, P]
        L.h3_swiglu.argtypes = [P, P, P, P, I, I, P]
        L.h3_qkv.argtypes = [P, P, P, P, P, I, P, P, P, P, Q, Q, Q, I, I, I, I, F, P]
        _lib = L
    return _lib


def available():
    if not flag("H3_V100_FAST"):
        return False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        return False
    try:
        lib()
        return True
    except OSError as e:
        logging.warning("[H3-V100] fast kernels not built (%s); using the PyTorch path. Run h3_v100/build.sh", e)
        return False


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
    """FP16 weights of the GGUF layers, rebuilt on demand; LoRA factors stay on the GPU."""

    def __init__(self):
        self.lora = {}

    def clear(self):
        self.lora.clear()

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


def _mm(x, w):
    """x @ w.T with FP16 inputs and FP32 accumulation. cuBLAS is fastest in slices of about 7k output columns."""
    y = torch.empty((x.shape[0], w.shape[0]), dtype=torch.float32, device=x.device)
    for a in range(0, w.shape[0], 7168):
        torch.mm(x, w[a:a + 7168].t(), out_dtype=torch.float32, out=y[:, a:a + 7168])
    return y


# ---------------------------------------------------------------- block

class _Segs:
    def __init__(self, segments):
        self.n = len(segments)
        self.end = (ctypes.c_int * self.n)(*[b for _, b, _ in segments])
        self.row = (ctypes.c_int * self.n)(*[int(r) for _, _, r in segments])


def _norm_mod(x, w, shift, scale, segs, eps):
    n, c = x.shape
    out = torch.empty((n, c), dtype=torch.float16, device=x.device)
    amax = torch.zeros(1, device=x.device)
    _ok(lib().h3_norm_mod(_p(x), _p(w), _p(shift), _p(scale), _p(out), _p(amax), n, c, eps, segs.n, segs.end, segs.row, _stream(x)), "norm_mod")
    return out, amax


def _mod_fp32(x, norm, shift, scale, segments):
    h = norm(x)
    for a, b, row in segments:
        h[a:b].mul_(1.0 + scale[row]).add_(shift[row])
    return h


def _rescale(h):
    s = float(h.abs().amax()) / FP16_SAFE
    return (h / s).half(), s


def attention(qkv, rope, qw, kw, heads, eps, stats=None):
    """qkv [N, 3*H*128] FP32 -> attention output [N, H*128] FP16 and the factor to multiply it with."""
    n, d = qkv.shape[0], 128
    dev = qkv.device
    buf = torch.empty((3, heads, n, d), dtype=torch.float16, device=dev)
    q, k, v = buf.unbind(0)
    vmax = torch.zeros(1, device=dev)
    _ok(lib().h3_qkv(_p(qkv), None, _p(qw), _p(kw), None if rope is None else _p(rope), 0 if rope is None else rope.shape[-3],
                     _p(q), _p(k), _p(v), _p(vmax), 3 * heads * d, heads * d, d, 1, n, heads, d, eps, _stream(qkv)), "qkv")
    vmax, vs = float(vmax), 1.0
    if vmax > FP16_SAFE:
        vs = vmax / FP16_SAFE
        v = (qkv[:, 2 * heads * d:] / vs).half().view(n, heads, d).transpose(0, 1).contiguous()
    if stats is not None:
        stats.append((vmax,))
    o = torch.empty((n, heads * d), dtype=torch.float16, device=dev)
    _ok(lib().h3_attn(_p(q), _p(k), _p(v), _p(o), n * d * 2, d * 2, d * 2, heads * d * 2, heads, n, n, d ** -0.5, d, 1, 0, 0, _stream(qkv)), "attention")
    return o, vs


def _gate(x, y, gate, ys, segs, bias=None):
    _ok(lib().h3_gate(_p(x), _p(y), None if bias is None else _p(bias), _p(gate), ys, x.shape[0], x.shape[1], segs.n, segs.end, segs.row, _stream(x)), "gate")


def make_block_forward(block, weights, original):
    attn, mlp = block.attn, block.mlp

    def cast(p, x):
        return mm.cast_to(p, dtype=torch.float32, device=x.device)

    def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention_override=None, **kw):
        if (not flag("H3_V100_FAST_BLOCKS") or attention_override is not None or kw.get("attention") is not None or x.dtype != torch.float32 or not x.is_contiguous()
                or len(mod_segments) > 64 or any(torch.is_tensor(r) for _, _, r in mod_segments)):
            if attention_override is not None:
                kw["attention"] = attention_override
            return original(x, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options, **kw)
        dev, segs = x.device, _Segs(mod_segments)
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = (t.contiguous() for t in self.adaln_proj(t_emb))
        stats = transformer_options.get("h3_v100_stats")
        # attention
        h, amax = _norm_mod(x, cast(self.norm1.weight, x), shift_a, scale_a, segs, self.norm1.eps)
        w = weights.get(attn.qkv_proj, dev)
        s = 1.0
        if not float(amax) <= FP16_SAFE:
            h, s = _rescale(_mod_fp32(x, self.norm1, shift_a, scale_a, mod_segments))
        y = _mm(h, w)
        del w, h
        if s != 1.0:
            y.mul_(s)
        o, vs = attention(y, rope_freqs, cast(attn.q_norm.weight, x), cast(attn.k_norm.weight, x), attn.heads, attn.q_norm.eps, stats)
        del y
        w = weights.get(attn.out_proj, dev)
        y = _mm(o, w)
        del w, o
        _gate(x, y, gate_a, vs, segs)
        del y
        # mlp
        h, amax = _norm_mod(x, cast(self.norm2.weight, x), shift_m, scale_m, segs, self.norm2.eps)
        w = weights.get(mlp.fc1, dev)
        s = 1.0
        if not float(amax) <= FP16_SAFE:
            h, s = _rescale(_mod_fp32(x, self.norm2, shift_m, scale_m, mod_segments))
        y = _mm(h, w)
        del w, h
        if s != 1.0:
            y.mul_(s)
        f = y.shape[1] // 2
        h = torch.empty((y.shape[0], f), dtype=torch.float16, device=dev)
        amax = torch.zeros(1, device=dev)
        _ok(lib().h3_swiglu(_p(y), None, _p(h), _p(amax), y.shape[0], f, _stream(x)), "swiglu")
        s = 1.0
        if not float(amax) <= FP16_SAFE:
            g, u = y.chunk(2, dim=-1)
            h, s = _rescale(torch.nn.functional.silu(g).mul_(u))
        del y
        w = weights.get(mlp.fc2, dev)
        y = _mm(h, w)
        del w, h
        _gate(x, y, gate_m, s, segs)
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
    """(weights, patches, timestep embedding) -> projection output, in RAM and on disk."""
    LIMIT = 50 * 8        # eight timesteps, about 0.5 GB
    data, dirty, loaded, last = {}, False, False, (None, None)
    path = os.path.join(HERE, "cache", "adaln.pt")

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
                if os.path.exists(cls.path):
                    cls.data.update(torch.load(cls.path, map_location="cpu", weights_only=True))
            except Exception as e:
                logging.warning("[H3-V100] ignoring unreadable AdaLN cache: %s", e)
        return cls.data.get(key)

    @classmethod
    def put(cls, key, value):
        while len(cls.data) >= cls.LIMIT:
            cls.data.pop(next(iter(cls.data)))
        cls.data[key] = value.cpu()
        cls.dirty = True

    @classmethod
    def save(cls):
        cls.last = (None, None)
        if not cls.dirty:
            return
        cls.dirty = False
        try:
            os.makedirs(os.path.dirname(cls.path), exist_ok=True)
            torch.save(cls.data, cls.path + ".tmp")
            os.replace(cls.path + ".tmp", cls.path)
        except OSError as e:
            logging.warning("[H3-V100] AdaLN cache not saved: %s", e)


class CachedAdaln(torch.nn.Module):
    """Stands in for AdalnProj. The real projection stays on the CPU and only runs for timesteps not seen before."""

    def __init__(self, original, patches, key):
        super().__init__()
        self._o = (original,)      # in a tuple: not registered, so the patcher neither loads nor counts it
        self.expand, self.patches, self.key = original.expand, patches, key
        self.ident, self.gpu = None, {}

    def forward(self, t_emb):
        sig = AdalnStore.sig(t_emb)
        v = self.gpu.get(sig)
        return v if v is not None else self._fill(sig, t_emb)

    def _fill(self, sig, t_emb):
        with persistent():
            o = self._o[0]
            if self.ident is None:
                self.ident = _weight_ident(o.linear) + _patch_ident(self.patches)
            v = AdalnStore.get(self.ident + sig)
            if v is None:
                o.linear.weight.patches = [(self.patches, self.key)] if self.patches else []
                v = torch.cat(type(o).forward(o, t_emb), dim=-1)
                AdalnStore.put(self.ident + sig, v)
            v = tuple(t.contiguous() for t in v.to(t_emb.device).chunk(self.expand, dim=-1))
            if len(self.gpu) >= 8:
                self.gpu.clear()
            self.gpu[sig] = v
        return v


def patch(patched, dm, prefix="diffusion_model."):
    """Install the fast path on a cloned ModelPatcher. Returns a description for the log."""
    weights = Weights()
    done, adaln = [], []
    if flag("H3_V100_FAST_BLOCKS"):
        for i, block in enumerate(dm.blocks):
            patched.add_object_patch(f"{prefix}blocks.{i}.forward", make_block_forward(block, weights, types.MethodType(type(block).forward, block)))
        done.append("fused blocks")
    if flag("H3_V100_ADALN_CACHE") and not dm.use_adaln_curves:
        saved = 0
        for i, block in enumerate(dm.blocks):
            o = block.adaln_proj
            key = f"{prefix}blocks.{i}.adaln_proj.linear."
            if key + "bias" in patched.patches:
                continue
            if isinstance(o, CachedAdaln):      # another clone is loaded right now
                o = o._o[0]
            else:
                saved += mm.module_size(o)
            key += "weight"
            p = patched.patches.pop(key, [])
            adaln.append(CachedAdaln(o, p, key))
            patched.add_object_patch(f"{prefix}blocks.{i}.adaln_proj", adaln[-1])
        patched.size = max(1, mm.module_size(patched.model) - saved)
        done.append(f"AdaLN cache ({saved / 2**30:.1f} GB kept out of VRAM)")
    import comfy.patcher_extension as pe

    def release(*args, **kwargs):
        weights.clear()
        for m in adaln:
            m.gpu.clear()
    patched.add_callback(pe.CallbacksMP.ON_DETACH, release)

    def wrapper(executor, *a, **k):
        out = executor(*a, **k)
        AdalnStore.save()
        return out
    patched.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "h3_v100_fast", wrapper)
    return ", ".join(done), weights
