"""Fused INT8 attention pre-pass for MOSS (candidate C1).

Enabled with MOSS_ATTN_VQUANT=1.  Replaces comfy-kitchen's
`prequantize_int8_attention` (which runs `quant_qk_fused` + `quant_v_int8`) with:

    _C._quant_qk_per_thread_int8   (comfy-kitchen, unchanged)
    attn_prepass.v_quant_int8      (ours: 3.6-3.9x faster than `_quant_v_int8`)
    _C.sage_sdpa_prequantized      (comfy-kitchen, unchanged)

so only the V quantizer differs; ``0``/unset keeps the stock path untouched.
The kernel DLL lives outside ComfyUI (ATTN_PREPASS_DLL or the kda-block-opt
build directory); nothing here modifies custom_nodes/ or comfy_kitchen.

Numerics: v_scale is bit-exact against `_quant_v_int8`; ~0.01% of the int8 bytes
differ by +-1 LSB (round-half ties), attention output cos >= 0.9999997.
"""
import ctypes
import logging
import os

import torch

_DLL = None
_DLL_FAILED = False
_ERR = ctypes.create_string_buffer(4096)
_BUFFERS = {}
_WARMED = set()
_BACKEND = None
_RECORD = {"calls": 0, "fallbacks": 0, "last_error": None}

_DEFAULT_DLL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "..", "..", "..", "prof", "kda-block-opt", "kernels", "attn_prepass", "attn_prepass.dll",
)


def _dll_candidates():
    return [
        os.environ.get("ATTN_PREPASS_DLL", ""),
        os.path.abspath(_DEFAULT_DLL),
        r"D:\dev\aigc\prof\kda-block-opt\kernels\attn_prepass\attn_prepass.dll",
    ]


def load():
    global _DLL, _DLL_FAILED
    if _DLL is not None:
        return _DLL
    if _DLL_FAILED:
        return None
    path = next((p for p in _dll_candidates() if p and os.path.isfile(p)), None)
    if path is None:
        _DLL_FAILED = True
        return None
    cuda = os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3")
    for d in (os.path.join(os.path.dirname(torch.__file__), "lib"), os.path.join(cuda, "bin")):
        if os.path.isdir(d):
            try:
                os.add_dll_directory(d)
            except Exception:
                pass
    try:
        lib = ctypes.CDLL(path)
        p = ctypes.c_void_p
        lib.attn_prepass_v_quant.argtypes = [
            p, p, p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_int,
            ctypes.c_int, p, ctypes.c_char_p, ctypes.c_int,
        ]
        lib.attn_prepass_v_quant.restype = ctypes.c_int
        try:
            lib.attn_prepass_qk_rope_quant.argtypes = [
                p, p,
                ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong,
                ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong,
                p, ctypes.c_longlong, ctypes.c_longlong,
                p, p, ctypes.c_float,
                p, p, p, p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                p, ctypes.c_char_p, ctypes.c_int,
            ]
            lib.attn_prepass_qk_rope_quant.restype = ctypes.c_int
        except AttributeError:
            pass    # an older DLL: C1 only
    except Exception:
        _DLL_FAILED = True
        return None
    _DLL = lib
    logging.info("[attn_prepass] enabled, v_quant kernel: %s", path)
    # load the CUDA module now, not inside the first denoise step
    try:
        _warm_shape(1, 128, 24, torch.device("cuda"))
    except Exception:
        pass
    return _DLL


def available():

    _maybe_install_capture()
    try:
        return load() is not None
    except Exception:
        return False


def _v_quant(v, out, scale, padded_k, stream):
    lib = load()
    b, h, n, d = v.shape
    rc = lib.attn_prepass_v_quant(
        v.data_ptr(), out.data_ptr(), scale.data_ptr(), b, h, n, d,
        v.stride(0), v.stride(1), v.stride(2), padded_k, 1,
        ctypes.c_void_p(int(stream)), _ERR, ctypes.sizeof(_ERR),
    )
    if rc != 0:
        raise RuntimeError("attn_prepass_v_quant: " + _ERR.value.decode("utf-8", "replace"))


def _buffers(b, n, h, kvh, d, device):
    """Per-shape int8 workspace, kept across calls (CUDA-graph friendly)."""
    from comfy_kitchen.sage_attention import _pad_to_cta_k, _select_cta_k

    cta_k = _select_cta_k(d, n, has_mask=False)
    padded_k = _pad_to_cta_k(n, cta_k)
    key = (b, n, h, kvh, d, str(device))
    bufs = _BUFFERS.get(key)
    if bufs is None:
        qs_per_block = 64 if d == 256 else 32
        bufs = {
            "cta_k": cta_k,
            "padded_k": padded_k,
            "q_i8": torch.empty(b, h, n, d, dtype=torch.int8, device=device),
            "k_i8": torch.empty(b, kvh, n, d, dtype=torch.int8, device=device),
            "q_scale": torch.empty(b, h, ((n + 127) // 128) * qs_per_block, dtype=torch.float32, device=device),
            "k_scale": torch.empty(b, kvh, ((n + cta_k - 1) // cta_k) * 4, dtype=torch.float32, device=device),
            "v_i8": torch.empty(b * kvh * d, padded_k, dtype=torch.int8, device=device),
            "v_scale": torch.empty(b * kvh * d, dtype=torch.float32, device=device),
            "out": torch.empty(b, h, n, d, dtype=torch.bfloat16, device=device),
            "anchors": torch.empty(b, kvh, dtype=torch.int32, device=device),
        }
        _BUFFERS[key] = bufs
    return bufs


def _v_layout_ok(v):
    """v_quant reads 16-byte chunks along the head dim: stride(-1) == 1 and every other
    stride a multiple of 8 elements. In production v is a chunk view of the fused QKV
    output (row stride 3*heads*head_dim), which satisfies this, so no copy is needed."""
    return (
        v.stride(-1) == 1
        and v.stride(2) % 8 == 0
        and v.stride(1) % 8 == 0
        and (v.shape[0] == 1 or v.stride(0) % 8 == 0)
        and v.data_ptr() % 16 == 0
    )


def _run(q, k, v, bufs, scale):
    """q,k,v: [B,N,H,D] bf16; out is [B,H,N,D] (sage_sdpa_prequantized needs it contiguous)."""
    global _BACKEND
    if _BACKEND is None:
        import comfy_kitchen.backends.cuda as ckcuda

        _BACKEND = (ckcuda._C, ckcuda.DTYPE_TO_CODE, ckcuda._wrap_for_dlpack)
    C, dtype_to_code, wrap = _BACKEND
    stream = torch.cuda.current_stream(q.device).cuda_stream
    code = dtype_to_code[q.dtype]
    C._quant_qk_per_thread_int8(
        wrap(q.transpose(1, 2)), wrap(bufs["q_i8"]), wrap(bufs["q_scale"]),
        wrap(k.transpose(1, 2)), wrap(bufs["k_i8"]), wrap(bufs["k_scale"]),
        128, 32, bufs["cta_k"], bufs["cta_k"],
        code, stream, bufs["anchors"].data_ptr(),
    )
    _v_quant(v.transpose(1, 2), bufs["v_i8"], bufs["v_scale"], bufs["padded_k"], stream)
    C.sage_sdpa_prequantized(
        wrap(bufs["q_i8"]), wrap(bufs["k_i8"]), wrap(bufs["v_i8"]), wrap(bufs["out"]),
        wrap(bufs["q_scale"]), wrap(bufs["k_scale"]), wrap(bufs["v_scale"]),
        bufs["cta_k"], scale, code, stream, None,
    )
    return bufs["out"]


def _warm_shape(b, n, h, device):
    d = 128
    q = torch.zeros(b, n, h, d, dtype=torch.bfloat16, device=device)
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    bufs = _buffers(b, n, h, h, d, device)
    for _ in range(2):
        _run(q, k, v, bufs, d ** -0.5)
    torch.cuda.synchronize()


def forward(q, k, v, heads, scale=None):
    """q: [B,N,H,D] post-rope bf16; k: [B,N,H,D]; v: [B,N,H,D]. Returns [B,N,H*D].

    Raises on anything unsupported; the caller falls back to comfy-kitchen.
    """
    if not q.is_cuda or q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("attn_prepass needs a CUDA bf16/fp16 q")
    b, n, h, d = q.shape
    kvh = k.shape[2]
    if v.dim() == 3:                      # model.py keeps v as [B,N,kv_heads*D]
        v = v.view(b, n, kvh, d)
    if d != 128 or q.shape[1] != n or k.shape[1] != n or v.shape != (b, n, kvh, d):
        raise ValueError(f"attn_prepass: unsupported shapes {tuple(q.shape)} {tuple(k.shape)} {tuple(v.shape)}")
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        raise ValueError("attn_prepass: head_dim must be contiguous")
    if h % kvh != 0:
        raise ValueError("attn_prepass: heads % kv_heads != 0")
    if scale is None:
        scale = d ** -0.5

    bufs = _buffers(b, n, h, kvh, d, q.device)
    if not _v_layout_ok(v):
        v = v.contiguous()
    key = (b, n, h, d, str(q.device))
    if key not in _WARMED:
        _WARMED.add(key)                      # once per shape, before it is timed
        _run(q, k, v, bufs, float(scale))
    out = _run(q, k, v, bufs, float(scale))
    if _RECORD["calls"] == 0:
        logging.info("[attn_prepass] first call B=%d N=%d H=%d D=%d cta_k=%d", b, n, h, d, bufs["cta_k"])
    _RECORD["calls"] += 1
    # sage_sdpa_prequantized requires a contiguous [B,H,N,D] output, so this is the same
    # transpose+copy the stock container path does
    return out.transpose(1, 2).reshape(b, n, h * d)


def record_fallback(err=None):
    _RECORD["fallbacks"] += 1
    if err is not None:
        _RECORD["last_error"] = repr(err)
        logging.warning("[attn_prepass] disabled after a failure, using comfy-kitchen: %r", err)


def stats():
    return dict(_RECORD)


# ---------------------------------------------------------------- C2: fused rope+qk+v
def forward_fused(q, k, v, pe, qw, kw, eps, heads, scale=None):
    """q,k: RAW [B,N,H,D] bf16 (rope NOT applied); v: [B,N,H*D] or [B,N,H,D].

    One kernel does rms_norm + rope + int8 quant for q and k (comfy.attn_prepass.qk_rope),
    then our v quantizer, then comfy-kitchen's attention on the prequantized buffers.
    """
    global _BACKEND
    if _BACKEND is None:
        import comfy_kitchen.backends.cuda as ckcuda

        _BACKEND = (ckcuda._C, ckcuda.DTYPE_TO_CODE, ckcuda._wrap_for_dlpack)
    C, dtype_to_code, wrap = _BACKEND
    lib = load()
    if lib is None or not hasattr(lib, "attn_prepass_qk_rope_quant"):
        raise RuntimeError("attn_prepass: qk_rope_quant kernel missing (rebuild the DLL)")
    if not q.is_cuda or q.dtype not in (torch.bfloat16,):
        raise ValueError("attn_prepass: fused path needs CUDA bf16 q")
    b, n, h, d = q.shape
    kvh = k.shape[2]
    if d != 128 or k.shape != q.shape:
        raise ValueError("attn_prepass: fused path needs q,k of one [B,N,H,128] shape")
    if v.dim() == 3:
        v = v.view(b, n, kvh, d)
    if v.shape != (b, n, kvh, d) or q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        raise ValueError("attn_prepass: fused path layout")
    if h != kvh or pe.dtype != torch.float32 or pe.numel() != b * n * 256:
        raise ValueError(
            f"attn_prepass: fused path needs heads == kv_heads ({h} vs {kvh}) and pe [B,N,1,64,2,2] "
            f"(got {tuple(q.shape)} {tuple(k.shape)} {tuple(v.shape)} pe {tuple(pe.shape)} {pe.dtype} "
            f"numel {pe.numel()} vs {b * n * 256})")
    if scale is None:
        scale = d ** -0.5

    bufs = _buffers(b, n, h, kvh, d, q.device)
    stream = torch.cuda.current_stream(q.device).cuda_stream
    code = dtype_to_code[q.dtype]

    def run():
        rc = lib.attn_prepass_qk_rope_quant(
            q.data_ptr(), k.data_ptr(), q.stride(0), q.stride(2), q.stride(1),
            k.stride(0), k.stride(2), k.stride(1),
            pe.data_ptr(), pe.stride(0), pe.stride(1),
            qw.data_ptr(), kw.data_ptr(), float(eps),
            bufs["q_i8"].data_ptr(), bufs["q_scale"].data_ptr(),
            bufs["k_i8"].data_ptr(), bufs["k_scale"].data_ptr(),
            b, h, n, ctypes.c_void_p(int(stream)), _ERR, ctypes.sizeof(_ERR))
        if rc != 0:
            raise RuntimeError("qk_rope_quant: " + _ERR.value.decode("utf-8", "replace"))
        _v_quant(v.transpose(1, 2), bufs["v_i8"], bufs["v_scale"], bufs["padded_k"], stream)
        C.sage_sdpa_prequantized(
            wrap(bufs["q_i8"]), wrap(bufs["k_i8"]), wrap(bufs["v_i8"]), wrap(bufs["out"]),
            wrap(bufs["q_scale"]), wrap(bufs["k_scale"]), wrap(bufs["v_scale"]),
            bufs["cta_k"], float(scale), code, stream, None,
        )
        return bufs["out"]

    key = (b, n, h, d, str(q.device))
    if key not in _WARMED:
        _WARMED.add(key)
        run()
    out = run()
    _RECORD["calls"] += 1
    return out.transpose(1, 2).reshape(b, n, h * d)



# ---------------------------------------------------------------- one-shot capture (C3 pre-check)
def _maybe_install_capture():
    """MOSS_ATTN_CAPTURE=<tag>: dump one block's real q/k/v/pe/weights to runs/attn.

    Used once to decide whether an int8 P*V kernel (C3) can meet cos >= 0.99990 on real
    activations; synthetic data cannot answer that (see sim_int8_pv_peaked.py).  Off unless
    the env var is set, and any failure is swallowed.
    """
    tag = os.environ.get("MOSS_ATTN_CAPTURE", "")
    if not tag:
        return
    try:
        import logging

        import comfy.ldm.moss_image.model as moss

        orig = moss.attention
        done = []

        def wrapped(q, k, v, q_norm, k_norm, pe, heads, *a, **kw):
            if not done and q.shape[0] == 1 and q.shape[1] > 1024:
                done.append(1)
                import comfy.ops

                qw, _, qs = comfy.ops.cast_bias_weight(q_norm, q, offloadable=True)
                kw_, _, ks = comfy.ops.cast_bias_weight(k_norm, q, offloadable=True)
                d = q.shape[-1] // heads
                path = os.path.join(r"D:\dev\aigc\prof\kda-block-opt\runs\attn", f"real_{tag}.pt")
                os.makedirs(os.path.dirname(path), exist_ok=True)
                torch.save({
                    "q": q.detach().to("cpu", torch.bfloat16),
                    "k": k.detach().to("cpu", torch.bfloat16),
                    "v": v.detach().reshape(q.shape[0], q.shape[1], -1, d).to("cpu", torch.bfloat16),
                    "pe": pe.detach().to("cpu", torch.float32),
                    "qw": qw.detach().to("cpu", torch.bfloat16),
                    "kw": kw_.detach().to("cpu", torch.bfloat16),
                    "eps": float(q_norm.eps),
                }, path)
                logging.info("[capture] wrote %s q=%s", path, tuple(q.shape))
                comfy.ops.uncast_bias_weight(q_norm, qw, None, qs)
                comfy.ops.uncast_bias_weight(k_norm, kw_, None, ks)
            res = orig(q, k, v, q_norm, k_norm, pe, heads, *a, **kw)
            if done == [1]:
                try:
                    _p = os.path.join(r"D:\dev\aigc\prof\kda-block-opt\runs\attn", f"real_{tag}_out.pt")
                    torch.save({"out": res.detach().to("cpu", torch.bfloat16)}, _p)
                    done.append(2)
                except Exception:
                    pass
            return res

        moss.attention = wrapped
        logging.info("[capture] hook installed, tag %s", tag)
    except Exception as e:
        import logging

        logging.warning("[capture] could not install: %r", e)



