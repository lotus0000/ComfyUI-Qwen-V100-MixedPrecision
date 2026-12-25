"""Builds and runs kernels.cu without a CUDA toolkit.

NVRTC (NVIDIA's runtime compiler) comes with PyTorch's CUDA 11 and 12 wheels. It compiles the kernels once, in a few
seconds, and the driver loads the result. The binary is kept in cache/ under a name made from the source, the compiler
version and the options, so a new version of either is compiled again.
"""
import ctypes
import glob
import hashlib
import logging
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "kernels.cu")
OPTIONS = ("--gpu-architecture=sm_70", "--std=c++17")
MAXSEG = 64

P, I, F, Q = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_int64


class Unavailable(RuntimeError):
    """The kernels cannot be built or loaded here; the message says why."""


class Args(ctypes.Structure):
    _fields_ = [("q", P), ("k", P), ("v", P), ("o", P), ("head_stride", Q), ("row_stride", Q), ("o_head_stride", Q), ("o_row_stride", Q),
                ("H", I), ("nq", I), ("nk", I), ("scale", F), ("batch_stride", Q), ("o_batch_stride", Q)]


class Segs(ctypes.Structure):
    _fields_ = [("n", I), ("end", I * MAXSEG), ("row", I * MAXSEG)]


class Qkv(ctypes.Structure):
    _fields_ = [("in_", P), ("bias", P), ("qw", P), ("kw", P), ("rope", P), ("q", P), ("k", P), ("v", P), ("vmax", P),
                ("row_len", Q), ("part", Q), ("head", Q), ("S", I), ("H", I), ("half_rot", I), ("eps", F)]


# ---------------------------------------------------------------- compiler

def _nvrtc_candidates():
    """NVRTC libraries of this Python environment first, then whatever the system loader finds."""
    torch_dir = os.path.dirname(os.path.abspath(torch.__file__))
    site = os.path.dirname(torch_dir)
    if sys.platform == "win32":
        patterns = [os.path.join(torch_dir, "lib", "nvrtc64_*.dll"), os.path.join(site, "nvidia", "cuda_nvrtc", "bin", "nvrtc64_*.dll")]
        names = []
    else:
        patterns = [os.path.join(site, "nvidia", "cuda_nvrtc", "lib", "libnvrtc.so.*"), os.path.join(torch_dir, "lib", "libnvrtc*.so*")]
        names = ["libnvrtc.so.12", "libnvrtc.so.11.2"]
    found = [p for pattern in patterns for p in sorted(glob.glob(pattern)) if "builtins" not in os.path.basename(p) and ".alt." not in p]
    return found + names


def _nvrtc():
    """The first NVRTC that can still build for Volta, and its version."""
    problems = []
    for path in _nvrtc_candidates():
        try:
            rtc = ctypes.CDLL(path)
            major, minor, n = I(), I(), I()
            rtc.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
            version = f"{major.value}.{minor.value}"
            if rtc.nvrtcGetNumSupportedArchs(ctypes.byref(n)):
                raise OSError("no architecture list")
            archs = (I * n.value)()
            rtc.nvrtcGetSupportedArchs(archs)
            if 70 not in list(archs):
                problems.append(f"NVRTC {version} no longer supports Volta")
                continue
            return rtc, version
        except (OSError, AttributeError) as e:
            problems.append(f"{os.path.basename(path)}: {e}")
    raise Unavailable("no usable NVRTC library (" + ("; ".join(problems) or "none found") + "). It comes with PyTorch's CUDA 12 wheels, e.g. cu126")


def _compile(rtc, source):
    rtc.nvrtcGetErrorString.restype = ctypes.c_char_p
    prog = P()

    def check(code, what):
        if code:
            size, text = ctypes.c_size_t(), b""
            if prog and rtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size)) == 0 and size.value > 1:
                buf = ctypes.create_string_buffer(size.value)
                rtc.nvrtcGetProgramLog(prog, buf)
                text = buf.value
            raise Unavailable(f"NVRTC {what} failed: {rtc.nvrtcGetErrorString(code).decode()} {text.decode(errors='replace')[:2000]}".strip())

    check(rtc.nvrtcCreateProgram(ctypes.byref(prog), source, b"kernels.cu", 0, None, None), "create")
    try:
        options = (ctypes.c_char_p * len(OPTIONS))(*[o.encode() for o in OPTIONS])
        check(rtc.nvrtcCompileProgram(prog, len(OPTIONS), options), "compile")
        size = ctypes.c_size_t()
        check(rtc.nvrtcGetCUBINSize(prog, ctypes.byref(size)), "size")
        binary = ctypes.create_string_buffer(size.value)
        check(rtc.nvrtcGetCUBIN(prog, binary), "output")
        return binary.raw
    finally:
        rtc.nvrtcDestroyProgram(ctypes.byref(prog))


def cache_dir():
    return os.environ.get("H3_V100_CACHE") or os.path.join(HERE, "cache")


def build():
    """The compiled kernels, from the cache if possible."""
    with open(SOURCE, "rb") as f:
        source = f.read().replace(b"\r\n", b"\n")
    rtc, version = _nvrtc()
    name = hashlib.sha256(source + repr((version, OPTIONS)).encode()).hexdigest()[:20]
    path = os.path.join(cache_dir(), f"kernels-{name}.cubin")
    try:
        with open(path, "rb") as f:
            blob = f.read()
        if hashlib.sha256(blob[32:]).digest() == blob[:32]:
            return blob[32:]
        logging.warning("[H3-V100] the cached kernels are damaged; compiling them again")
    except OSError:
        pass
    t = time.perf_counter()
    binary = _compile(rtc, source)
    logging.info("[H3-V100] compiled the kernels with NVRTC %s in %.1f s", version, time.perf_counter() - t)
    try:
        os.makedirs(cache_dir(), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(hashlib.sha256(binary).digest() + binary)
        os.replace(tmp, path)
    except OSError as e:
        logging.warning("[H3-V100] kernels not cached (%s); they are compiled again after the next start", e)
    return binary


# ---------------------------------------------------------------- driver

class Kernels:
    """The kernels as functions. Pointers are integers or None; sizes are counted as in kernels.cu."""

    def __init__(self):
        self.cu = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        self.cu.cuLaunchKernel.argtypes = [P] + [ctypes.c_uint] * 7 + [P, P, P]
        self.cu.cuModuleGetFunction.argtypes = [P, P, ctypes.c_char_p]
        self.binary = build()
        self.functions, self.shared = {}, set()
        self._function("h3_gate")               # a driver that rejects the module should say so now and not during sampling

    def _context(self):
        ctx = P()
        self.cu.cuCtxGetCurrent(ctypes.byref(ctx))
        return ctx.value

    def _function(self, name):
        ctx = self._context()
        if ctx is None:
            torch.zeros(1, device="cuda")      # makes PyTorch's context current on this thread
            ctx = self._context()
        f = self.functions.get((ctx, name))
        if f is None:
            module = self.functions.get((ctx, None))
            if module is None:
                module = P()
                code = self.cu.cuModuleLoadData(ctypes.byref(module), self.binary)
                if code:
                    raise Unavailable(f"the driver rejected the kernels (CUDA error {code})")
                self.functions[ctx, None] = module
            f = P()
            code = self.cu.cuModuleGetFunction(ctypes.byref(f), module, name.encode())
            if code:
                raise Unavailable(f"kernel {name} is missing (CUDA error {code})")
            self.functions[ctx, name] = f
        return f

    def _launch(self, name, grid, block, shared, stream, *params):
        f = self._function(name)
        if shared and (f.value, shared) not in self.shared:
            code = self.cu.cuFuncSetAttribute(f, 8, shared)      # MAX_DYNAMIC_SHARED_SIZE_BYTES; the default stops at 48 KB
            if code:
                return code
            self.shared.add((f.value, shared))
        pointers = (P * len(params))(*[ctypes.addressof(p) for p in params])
        return self.cu.cuLaunchKernel(f, *grid, block, 1, 1, shared, stream, pointers, None)

    def h3_attn(self, q, k, v, o, head_stride, row_stride, o_head_stride, o_row_stride, H, nq, nk, scale, D, B, batch_stride, o_batch_stride, stream):
        """out = softmax(q k^T scale) v. Strides in bytes."""
        keys = {128: 32, 64: 64}.get(D)
        if keys is None:
            return -1
        shared = 2 * (256 * D + 2 * keys * D + 256 * keys)
        a = Args(q, k, v, o, head_stride, row_stride, o_head_stride, o_row_stride, H, nq, nk, scale, batch_stride, o_batch_stride)
        return self._launch(f"h3_attn_{D}", ((nq + 255) // 256, H, B), 256, shared, stream, a)

    def h3_dq4k(self, src, dst, delta, ds, nblk, exact, stream):
        return self._launch("h3_dq4k", (1280, 1, 1), 128, 0, stream, P(src), P(dst), P(delta), F(ds), Q(nblk), I(exact))

    def h3_norm_mod(self, x, w, shift, scale, out, amax, n, c, eps, segs, stream):
        return self._launch("h3_norm_mod", (n, 1, 1), 256, 0, stream, P(x), P(w), P(shift), P(scale), P(out), P(amax), I(n), I(c), F(eps), segs)

    def h3_gate(self, x, y, bias, gate, ys, n, c, segs, stream):
        return self._launch("h3_gate", (n, 1, 1), 256, 0, stream, P(x), P(y), P(bias), P(gate), F(ys), I(n), I(c), segs)

    def h3_swiglu(self, src, bias, out, amax, n, f, stream):
        return self._launch("h3_swiglu", (n, 1, 1), 256, 0, stream, P(src), P(bias), P(out), P(amax), I(n), I(f))

    def h3_qkv(self, src, bias, qw, kw, rope, half_rot, q, k, v, vmax, row_len, part, head_step, B, S, H, D, eps, stream, rows=None):
        """rows: convert only so many tokens; the pointers then start at the first of them."""
        if D not in (128, 64):
            return -1
        a = Qkv(src, bias, qw, kw, rope, q, k, v, vmax, row_len, part, head_step, S, H, half_rot, eps)
        return self._launch(f"h3_qkv_{D}", (rows or B * S, H, 1), 2 * D, 0, stream, a)
