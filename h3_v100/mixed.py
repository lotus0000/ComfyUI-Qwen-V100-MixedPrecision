"""MiniMax-H3 on FP16 tensor cores with PyTorch only.

Volta has no BF16, so ComfyUI runs H3 in FP32; all-FP16 overflows. Here the residual stream, the norms, RoPE and the
modulation stay FP32, while the large products take FP16 inputs and add up in FP32. This is the path for whatever the
fused kernels do not cover: the two text refiner blocks, unusual inputs, and systems without NVRTC.
"""
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.ops
import comfy.quant_ops
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

FP16_SAFE = 32768.0  # a 2x margin below the largest FP16 number


def _quantized(layer):
    return getattr(layer, "tensor_class", None) is not None or isinstance(layer.weight, comfy.ops.QuantizedTensor)


def _to_fp16(x):
    """x as FP16, and the factor it was divided by to fit."""
    if x.dtype == torch.float16:
        return x, None
    peak = x.detach().abs().amax().float()
    if bool(peak > FP16_SAFE):
        scale = peak / FP16_SAFE
        return (x / scale).to(torch.float16), scale
    return x.to(torch.float16), None


def linear(layer, x):
    """layer(x) with FP16 inputs and an FP32 result."""
    if _quantized(layer) or not hasattr(layer, "comfy_cast_weights") and not hasattr(layer, "is_ggml_quantized"):
        return layer(x.float())             # quantized safetensors have their own maths
    x, scale = _to_fp16(x)
    stream = None
    ggml = hasattr(layer, "is_ggml_quantized")
    if ggml:                                # ComfyUI-GGUF: dequantizes and adds the LoRAs
        weight, bias = layer.cast_bias_weight(None, dtype=torch.float16, device=x.device, bias_dtype=torch.float32)
    else:
        weight, bias, stream = comfy.ops.cast_bias_weight(layer, dtype=torch.float16, device=x.device, bias_dtype=torch.float32, offloadable=True)
    try:
        out = torch.mm(x.reshape(-1, x.shape[-1]), weight.t(), out_dtype=torch.float32).reshape(x.shape[:-1] + (weight.shape[0],))
        if scale is not None:
            out.mul_(scale)
        if bias is not None:
            out.add_(bias)
        return out
    finally:
        if not ggml:
            comfy.ops.uncast_bias_weight(layer, weight, bias, stream)


def attention_forward(self, x, rope_freqs=None, transformer_options={}):
    s = x.shape[0]
    q, k, v = linear(self.qkv_proj, x).split(self.heads * self.head_dim, dim=-1)
    v = v.view(s, self.heads, self.head_dim)
    if rope_freqs is not None:
        q = q.view(1, s, self.heads, self.head_dim)
        k = k.view(1, s, self.heads, self.head_dim)
        qw = comfy.model_management.cast_to(self.q_norm.weight, device=x.device)
        kw = comfy.model_management.cast_to(self.k_norm.weight, device=x.device)
        comfy.quant_ops.ck.rms_rope_split_half_(q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rope_freqs.shape[-3] * 2)
        q, k = q[0], k[0]
    else:
        q = self.q_norm(q.reshape(s, self.heads, self.head_dim))
        k = self.k_norm(k.reshape(s, self.heads, self.head_dim))
    v, scale = _to_fp16(v)                  # q and k are normalised; attention is linear in v
    q, k, v = (AttentionTensorContainer(t.to(torch.float16).transpose(0, 1).unsqueeze(0)) for t in (q, k, v))
    out = optimized_attention(q, k, v, self.heads, preferred_attention=self.comfy_attention, mask=None,
                              skip_reshape=True, transformer_options=transformer_options)
    out = linear(self.out_proj, out.squeeze(0))
    return out if scale is None else out.mul_(scale)


def slices(x, limit=8192):
    """x cut along the tokens into equal parts of at most `limit`."""
    return x.chunk(max(1, -(-x.shape[0] // limit)))


def _mlp(self, x):
    gate, up = linear(self.fc1, x).chunk(2, dim=-1)
    return linear(self.fc2, F.silu(gate).mul_(up))


def mlp_forward(self, x, *args, **kwargs):
    parts = slices(x)
    if len(parts) == 1:
        return _mlp(self, x)
    out = torch.empty_like(x, dtype=torch.float32)
    for part, target in zip(parts, slices(out)):
        target.copy_(_mlp(self, part))
    return out
