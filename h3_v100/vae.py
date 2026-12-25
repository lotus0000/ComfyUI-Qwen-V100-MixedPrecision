"""Fast path for the transformer decoder of the MiniMax-H3 video VAE (FP16 weights) on Volta.

Same weights, tiles and blending. FP16 tensor-core inputs with FP32 accumulation and an FP32 residual stream replace
the all-FP16 maths, so rounding error goes down, not up. H3_V100_FAST_VAE=0 switches it off.
"""
import logging

import torch

import comfy.model_management as mm
import comfy.ops

from . import _Segs, _gate, _norm_mod, _ok, _p, _stream, FP16_SAFE, HEADROOM, MAX_BOUND, available, flag, lib


class _Overflow(Exception):
    pass


def _linear(layer, x):
    weight, bias, stream = comfy.ops.cast_bias_weight(layer, dtype=torch.float16, device=x.device, bias_dtype=torch.float32, offloadable=True)
    try:
        return torch.mm(x, weight.t(), out_dtype=torch.float32), None if bias is None else bias.clone()
    finally:
        comfy.ops.uncast_bias_weight(layer, weight, bias, stream)


def _attention(qkv, bias, rope, b, s, heads, eps):
    d, dev = 64, qkv.device
    buf = torch.empty((3, b, heads, s, d), dtype=torch.float16, device=dev)
    q, k, v = buf.unbind(0)
    m = torch.empty((b, heads, s), device=dev)
    kmax = torch.zeros(b * heads + 1, device=dev)
    _ok(lib().h3_qkv(_p(qkv), None if bias is None else _p(bias), None, None, _p(rope), rope.shape[-3], _p(q), _p(k), _p(v), _p(m), _p(kmax), _p(kmax) + 4 * b * heads,
                     3 * heads * d, d, 3 * d, b, s, heads, d, eps, d ** -0.5, HEADROOM, _stream(qkv)), "vae qkv")
    o = torch.empty((b * s, heads * d), dtype=torch.float16, device=dev)
    _ok(lib().h3_attn(_p(q), _p(k), _p(v), _p(m), _p(o), s * d * 2, d * 2, d * 2, heads * d * 2, heads, s, s, d ** -0.5, d, b,
                      heads * s * d * 2, s * heads * d * 2, _stream(qkv)), "vae attention")
    return o, torch.stack((kmax[-1] / FP16_SAFE, (m.amax() + HEADROOM) / MAX_BOUND)).amax()


def _decode_blocks(dec, h, rope):
    b, s, c = h.shape
    x = h.reshape(b * s, c).float()
    rope = rope[:1].float().contiguous()
    segs = _Segs([(0, b * s, 0)])
    zero = torch.zeros((1, c), device=x.device)
    peak = torch.zeros(1, device=x.device)       # relative to the safe range; checked once at the end

    def f32(p):
        return mm.cast_to(p, dtype=torch.float32, device=x.device).contiguous()

    for block in dec.transformer_blocks:
        a, ff = block.attn, block.ff
        n, m1 = _norm_mod(x, f32(block.norm1.weight), zero, zero, segs, block.norm1.eps)
        y, bias = _linear(a.to_qkv, n)
        o, m2 = _attention(y, bias, rope, b, s, a.heads, a.norm_q.eps)
        y, bias = _linear(a.to_out, o)
        _gate(x, y, f32(block.scale1), 1.0, segs, bias)
        del o
        n, m3 = _norm_mod(x, f32(block.norm2.weight), zero, zero, segs, block.norm2.eps)
        y, bias = _linear(ff.w1, n)
        width = y.shape[1] // 2
        n = torch.empty((b * s, width), dtype=torch.float16, device=x.device)
        m4 = torch.zeros(1, device=x.device)
        _ok(lib().h3_swiglu(_p(y), None if bias is None else _p(bias), _p(n), _p(m4), b * s, width, _stream(x)), "vae swiglu")
        y, bias = _linear(ff.w2, n)
        _gate(x, y, f32(block.scale2), 1.0, segs, bias)
        peak = torch.maximum(peak, torch.maximum(torch.cat((m1, m3, m4)).amax() / FP16_SAFE, m2))
    if not float(peak) <= 1.0:
        raise _Overflow(float(peak))
    return x.view(b, s, c)


def install():
    from comfy.ldm.minimax import vae as V
    if getattr(V.ViT3DDecoder.forward, "_h3_v100", False) or not flag("H3_V100_FAST_VAE") or not available():
        return False
    original = V.ViT3DDecoder.forward

    def forward(self, x):
        block = self.transformer_blocks[0]
        w = block.attn.to_qkv.weight
        if (x.dtype != torch.float16 or not x.is_cuda or isinstance(w, comfy.ops.QuantizedTensor) or block.attn.dim_head != 64
                or torch.is_grad_enabled() and x.requires_grad):
            return original(self, x)
        # everything around the blocks is the upstream code
        B, _, T, H, W = x.shape
        h = self.x_embedder(x.flatten(2).transpose(1, 2))
        patches = h.shape[1]
        h = torch.cat([h, comfy.ops.cast_to_input(self.register_tokens, h).expand(B, -1, -1), torch.zeros_like(h[:, 0:1, :])], dim=1)
        ids = V.create_token_ids((T, H, W), x.device, x.dtype).expand(B, -1, -1)
        ids = torch.cat([ids, torch.zeros((B, 1 + self.num_register_tokens, 3), device=x.device, dtype=ids.dtype)], dim=1)
        try:
            h = _decode_blocks(self, h, self.pos_embed(ids))
        except _Overflow as e:
            logging.warning("[H3-V100] VAE activations exceed the FP16 range (%s); using the PyTorch path", e)
            return original(self, x)
        out = self.proj_out(self.norm_out(h.to(x.dtype)))[:, :patches]
        out = out.view(B, T, H, W, self.out_channels, self.patch_size_t, self.patch_size, self.patch_size)
        out = out.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        return out.reshape(B, self.out_channels, T * self.patch_size_t, H * self.patch_size, W * self.patch_size)

    forward._h3_v100 = True
    V.ViT3DDecoder.forward = forward
    return True
