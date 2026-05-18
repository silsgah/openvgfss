"""Compat shim so SAM3 (which targets torch >= 2.2 and Ampere+) imports cleanly
under env-pinned torch 2.1.2 on a Turing T4. Four patches:

  1. `torch.nn.attention.sdpa_kernel` / `SDPBackend` — perf hint; no-op it.
  2. `torch.utils._pytree.register_pytree_node` — renamed from private
     `_register_pytree_node` in 2.2. Alias it.
  3. `torch.autocast(dtype=bfloat16)` raises on T4 (no bf16). SAM3's video
     class uses bf16 in a class-decorator that fires at import. Coerce
     bf16→fp16 on GPUs that don't support bf16.
  4. `sam3.perflib.fused.addmm_act` forces an internal bf16 cast inside the
     fused linear+activation, but the next Linear's weights stay fp32 →
     dtype mismatch on Mlp.fc2. Replace with a plain fp32 fallback.

Must be imported BEFORE sam3.
"""
import sys
import types
import enum
import contextlib

import torch


def _install_attention_shim() -> None:
    if hasattr(torch.nn, "attention"):
        return

    class SDPBackend(enum.IntEnum):
        ERROR = -1
        MATH = 0
        FLASH_ATTENTION = 1
        EFFICIENT_ATTENTION = 2
        CUDNN_ATTENTION = 3

    @contextlib.contextmanager
    def sdpa_kernel(backends=None):
        yield

    mod = types.ModuleType("torch.nn.attention")
    mod.sdpa_kernel = sdpa_kernel
    mod.SDPBackend = SDPBackend
    sys.modules["torch.nn.attention"] = mod
    torch.nn.attention = mod


def _install_dynamo_compiling_shim() -> None:
    """`torch.compiler.is_dynamo_compiling` was added in torch 2.4. SAM3's
    decoder calls it as a fast-path guard. On 2.1 we just need it to return
    False (we never use dynamo)."""
    if not hasattr(torch, "compiler"):
        torch.compiler = types.ModuleType("torch.compiler")
        sys.modules["torch.compiler"] = torch.compiler
    if not hasattr(torch.compiler, "is_dynamo_compiling"):
        torch.compiler.is_dynamo_compiling = lambda: False
    if not hasattr(torch.compiler, "is_compiling"):
        torch.compiler.is_compiling = lambda: False


def _install_pytree_shim() -> None:
    from torch.utils import _pytree as pytree

    if hasattr(pytree, "register_pytree_node"):
        return
    if hasattr(pytree, "_register_pytree_node"):
        pytree.register_pytree_node = pytree._register_pytree_node


def _install_autocast_bf16_fallback() -> None:
    """If the GPU lacks bf16 support, transparently downgrade bf16 autocast
    requests to fp16 instead of raising. Image-only paths in SAM3 work fine
    in fp16; we just need its video module to import without erroring."""
    if not torch.cuda.is_available():
        return
    try:
        if torch.cuda.is_bf16_supported():
            return
    except Exception:
        pass

    if getattr(torch.autocast.__init__, "_ovgfss_patched", False):
        return

    _orig_init = torch.autocast.__init__

    def _patched_init(self, device_type, dtype=None, enabled=True,
                      cache_enabled=None):
        if device_type == "cuda" and dtype is torch.bfloat16:
            dtype = torch.float16
        return _orig_init(self, device_type=device_type, dtype=dtype,
                          enabled=enabled, cache_enabled=cache_enabled)

    _patched_init._ovgfss_patched = True
    torch.autocast.__init__ = _patched_init


def _install_addmm_act_fp32_fallback() -> None:
    """sam3.perflib.fused.addmm_act casts inputs to bf16 unconditionally
    (fused fast-path). When the model is loaded in fp32 (default for
    build_sam3_image_model), the next Linear's weights stay fp32 → mat1/mat2
    dtype mismatch on the very next op. Patch addmm_act to honour the
    Linear's actual weight dtype instead. Done lazily so the patch happens
    after sam3 imports."""
    import importlib
    import torch.nn.functional as F

    def _addmm_act_match_weight(activation, linear, mat1):
        weight = linear.weight
        bias = linear.bias
        if mat1.dtype != weight.dtype:
            mat1 = mat1.to(weight.dtype)
        y = F.linear(mat1, weight, bias)
        if activation in (F.relu, torch.nn.ReLU):
            return F.relu(y)
        if activation in (F.gelu, torch.nn.GELU):
            return F.gelu(y)
        raise ValueError(f"Unexpected activation {activation}")

    # Patch both the source module AND the symbol re-bound in vitdet.
    for modname in ("sam3.perflib.fused", "sam3.model.vitdet"):
        try:
            mod = importlib.import_module(modname)
        except Exception:
            continue
        if hasattr(mod, "addmm_act"):
            mod.addmm_act = _addmm_act_match_weight


_install_attention_shim()
_install_dynamo_compiling_shim()
_install_pytree_shim()
_install_autocast_bf16_fallback()


def patch_after_sam3_import() -> None:
    """Idempotent. Call once after `import sam3` so the perflib symbol is
    available to override."""
    _install_addmm_act_fp32_fallback()
