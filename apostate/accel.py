# Accelerator detection and safety guards

from __future__ import annotations

import os
from typing import Optional

import torch


def gpu_backend() -> Optional[str]:
    # Detect the backend without initializing it
    if getattr(torch.version, "hip", None):
        return "rocm"
    if getattr(torch.version, "cuda", None):
        return "cuda"
    return None


def is_rocm() -> bool:
    return gpu_backend() == "rocm"


def gpu_available() -> bool:
    # Tolerate runtime initialization failures
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def device_name(index: int = 0) -> str:
    try:
        return torch.cuda.get_device_name(index)
    except Exception:
        return "unknown gpu"


def gpu_arch() -> Optional[str]:
    # Read the first GPU architecture
    try:
        props = torch.cuda.get_device_properties(0)
    except Exception:
        return None
    arch = getattr(props, "gcnArchName", None)  # rocm
    if arch:
        return str(arch).split(":")[0]  # strip feature flags like ':sramecc+:xnack-'
    major = getattr(props, "major", None)
    minor = getattr(props, "minor", None)
    if major is not None and minor is not None:
        return f"sm_{major}{minor}"
    return None


def resolve_device(device: Optional[str]) -> str:
    # Resolve automatic device selection
    if device not in ("auto", None, ""):
        return device
    if gpu_available():
        return "cuda"
    xpu = getattr(torch, "xpu", None)
    if xpu is not None:
        try:
            if xpu.is_available():
                return "xpu"
        except Exception:
            pass
    mps = getattr(torch.backends, "mps", None)
    if mps is not None:
        try:
            if mps.is_available():
                return "mps"
        except Exception:
            pass
    return "cpu"


def install_hint() -> str:
    # Build-aware installation hint
    backend = gpu_backend()
    if backend == "rocm" or _looks_like_amd():
        return (
            "this is an AMD GPU: install a ROCm torch wheel new enough for your "
            "card (RDNA4 / gfx12xx needs ROCm >= 6.4, ideally 7.0+), e.g.\n"
            "  python -m pip install --force-reinstall \\\n"
            "    --index-url https://download.pytorch.org/whl/rocm6.4 \\\n"
            "    torch torchvision torchaudio\n"
            "see https://pytorch.org/get-started/locally for the current ROCm index."
        )
    return (
        "install a CUDA torch wheel, e.g.\n"
        "  python -m pip install --force-reinstall \\\n"
        "    --index-url https://download.pytorch.org/whl/cu128 \\\n"
        "    torch torchvision torchaudio"
    )


def _looks_like_amd() -> bool:
    # Detect AMD through its compute device
    try:
        return os.path.exists("/dev/kfd")
    except Exception:
        return False


def require_gpu(device: str) -> None:
    # Reject unavailable GPU requests
    if device in ("cpu", "mps", "xpu"):
        return
    if gpu_available():
        return
    backend = gpu_backend() or "no gpu build"
    raise RuntimeError(
        f"device '{device}' requested but torch cannot see a gpu "
        f"(torch={torch.__version__}, build={backend}, "
        f"hip={getattr(torch.version, 'hip', None)}, "
        f"cuda={getattr(torch.version, 'cuda', None)}).\n" + install_hint()
    )


def bitsandbytes_status() -> tuple[bool, str]:
    # Check bitsandbytes without launching a kernel
    try:
        import importlib.util
        if importlib.util.find_spec("bitsandbytes") is None:
            return False, "bitsandbytes is not installed"
    except Exception as e:
        return False, f"bitsandbytes lookup failed: {e}"
    try:
        import bitsandbytes as bnb  # importing also probes the native lib
    except Exception as e:
        return False, f"bitsandbytes import failed ({type(e).__name__}: {e})"
    # Reject CUDA-only bitsandbytes builds on ROCm
    backends = getattr(bnb, "backends", None)
    if isinstance(backends, dict) and is_rocm():
        keys = ",".join(backends) or "<none>"
        if not any(k in keys for k in ("rocm", "hip", "cuda")):
            return False, f"bitsandbytes has no rocm backend (registered: {keys})"
    return True, "ok"


def _bytes_per_param(load_in_4bit: bool, compute_dtype: str) -> float:
    if load_in_4bit:
        # Include NF4 quantization overhead
        return 0.6
    return {"float16": 2.0, "bfloat16": 2.0, "float32": 4.0}.get(compute_dtype, 2.0)


def estimate_param_count(model_id: str, trust_remote_code: bool = True) -> Optional[int]:
    # Estimate parameters on the meta device
    n, _ = estimate_weight_footprint(model_id, load_in_4bit=False, compute_dtype="bfloat16",
                                     trust_remote_code=trust_remote_code)
    return n


def estimate_weight_footprint(model_id: str, *, load_in_4bit: bool, compute_dtype: str,
                              trust_remote_code: bool = True):
    """(n_params, weight_bytes) via a meta-device build. Returns (None, None) on failure.

    4-bit only shrinks what bitsandbytes actually quantizes -- 2D nn.Linear weights (~0.6 B/param
    incl. quant state). Everything else stays at compute_dtype: embeddings, norms, biases, Mamba
    conv/ssm params, and crucially PACKED 3D MoE expert tensors (granitemoehybrid etc.), which bnb
    cannot quantize. Estimating the whole param count at the 4-bit rate badly under-counts those
    models (granite-4.0-h-small: 27.2B of 32.6B params are packed experts -> ~54GB stays bf16),
    which sailed past the old preflight and then OOM-crashed mid-load after a 65GB download.
    """
    try:
        import torch.nn as nn
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForCausalLM
    except Exception:
        return None, None
    try:
        hf = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        with init_empty_weights():
            m = AutoModelForCausalLM.from_config(hf, trust_remote_code=trust_remote_code)
    except Exception:
        return None, None
    dtype_b = {"float16": 2.0, "bfloat16": 2.0, "float32": 4.0}.get(compute_dtype, 2.0)
    if not load_in_4bit:
        n = sum(p.numel() for p in m.parameters())
        del m
        return int(n), float(n) * dtype_b
    quant_ids = {id(mod.weight) for mod in m.modules() if isinstance(mod, nn.Linear)}
    # Count packed MoE experts at the NF4 rate
    quant_ids |= {id(p) for p in m.parameters() if p.dim() == 3}
    n_params = 0
    weight_bytes = 0.0
    for p in m.parameters():
        n_params += p.numel()
        weight_bytes += p.numel() * (0.6 if id(p) in quant_ids else dtype_b)
    del m
    return int(n_params), float(weight_bytes)


def preflight_vram(
    device: str,
    *,
    model_id: str,
    load_in_4bit: bool,
    compute_dtype: str,
    batch_size: int = 24,
    n_params: Optional[int] = None,
    host_bytes: float = 0.0,
    log=print,
) -> None:
    # Reject models that clearly exceed free VRAM
    if device != "cuda":
        return
    strict = os.environ.get("APOSTATE_STRICT_VRAM", "").lower() in ("1", "true", "yes")

    # Estimate only tensors affected by 4-bit loading
    _n, weight_bytes = estimate_weight_footprint(
        model_id, load_in_4bit=load_in_4bit, compute_dtype=compute_dtype)
    if n_params is None:
        n_params = _n
    if n_params is None or weight_bytes is None:
        msg = ("could not estimate model size for the VRAM preflight "
               "(meta-device build failed). loading without a memory guard.")
        if strict:
            raise RuntimeError(msg + " (APOSTATE_STRICT_VRAM is set)")
        log("warning: " + msg)
        return

    try:
        free, total = torch.cuda.mem_get_info()
    except Exception as e:
        msg = f"could not read free VRAM for the preflight ({type(e).__name__}: {e})."
        if strict:
            raise RuntimeError(msg + " (APOSTATE_STRICT_VRAM is set)")
        log("warning: " + msg + " loading without a memory guard.")
        return

    # Host-resident tables live in CPU RAM, not VRAM: check RAM, then drop them from the GPU budget
    if host_bytes:
        from .host_embeddings import check_host_ram
        import psutil as _psutil
        check_host_ram(host_bytes, _psutil.virtual_memory().available)
    weights = max(0.0, weight_bytes - host_bytes)
    overhead = weights * 0.15                      # loader copies / temporary buffers
    headroom = max(1.5e9, batch_size * 5e7)        # activations + kv cache, scales a bit
    need = weights + overhead + headroom

    g = 1e9
    log(f"vram preflight: model ~{n_params/1e9:.2f}B params, weights ~{weights/g:.1f} GB, "
        f"need ~{need/g:.1f} GB ({'4bit' if load_in_4bit else compute_dtype}), "
        f"free {free/g:.1f}/{total/g:.1f} GB on {device_name()}")
    if need > free:
        raise RuntimeError(
            f"refusing to load: estimated need ~{need/g:.1f} GB exceeds free VRAM "
            f"~{free/g:.1f} GB (of {total/g:.1f} GB). loading anyway would likely "
            f"hang the GPU and freeze the machine. options:\n"
            f"  - enable 4-bit:        --load-in-4bit   (needs working bitsandbytes)\n"
            f"  - smaller model:       --model <smaller>\n"
            f"  - smaller batch:       --batch-size {max(1, batch_size // 2)}\n"
            f"  - free VRAM / close other GPU apps\n"
            f"set APOSTATE_SKIP_VRAM_CHECK=1 only if you are certain this estimate is wrong."
        )


def maybe_preflight(device: str, **kw) -> None:
    # Honor the VRAM preflight override
    if os.environ.get("APOSTATE_SKIP_VRAM_CHECK", "").lower() in ("1", "true", "yes"):
        return
    preflight_vram(device, **kw)


def total_vram_gb(device: str = "cuda") -> Optional[float]:
    # Read first-GPU VRAM
    if device != "cuda":
        return None
    try:
        return torch.cuda.mem_get_info()[1] / 1e9
    except Exception:
        try:
            return torch.cuda.get_device_properties(0).total_memory / 1e9
        except Exception:
            return None


def auto_batch_size(model_id: str, *, load_in_4bit: bool, compute_dtype: str = "bfloat16",
                    device: str = "cuda", default: int = 24, cap: int = 64,
                    weight_bytes: Optional[float] = None, log=print) -> int:
    # Scale batch size to estimated free VRAM
    vram = total_vram_gb(device)
    if not vram:
        return default
    if weight_bytes is None:
        _n, weight_bytes = estimate_weight_footprint(
            model_id, load_in_4bit=load_in_4bit, compute_dtype=compute_dtype)
    if not weight_bytes:
        return default
    weights_gb = weight_bytes / 1e9
    avail = vram * 0.85 - weights_gb        # leave 15% for loader buffers, display, fragmentation
    batch = max(4, min(cap, int(avail / 0.7)))
    log(f"auto batch-size {batch} (vram {vram:.0f}GB, weights ~{weights_gb:.1f}GB "
        f"{'4bit' if load_in_4bit else compute_dtype})")
    return batch


def gpu_smoke_test(device: str, log=print) -> bool:
    # Probe kernel execution before model loading
    if device != "cuda":
        return True
    if os.environ.get("APOSTATE_SKIP_GPU_SMOKE", "").lower() in ("1", "true", "yes"):
        return True
    arch = gpu_arch()
    log(f"gpu smoke test on {device_name()} ({arch or 'arch?'}) ...")
    try:
        x = torch.ones(8, device="cuda")
        y = (x * 2).sum().item()
        torch.cuda.synchronize()
    except Exception as e:
        raise RuntimeError(
            f"GPU smoke test failed on {device_name()} ({arch}): "
            f"{type(e).__name__}: {e}\n"
            "the runtime cannot execute a basic kernel on this GPU -- almost "
            "always a ROCm/arch mismatch (e.g. RDNA4/gfx12xx on ROCm < 6.4).\n"
            + install_hint()
        ) from e
    if y != 16.0:
        raise RuntimeError(
            f"GPU smoke test returned wrong result ({y} != 16.0) on "
            f"{device_name()} ({arch}). the kernel ran but produced garbage -- "
            "this arch is not correctly supported by the installed ROCm/torch. "
            "do NOT proceed; results would be silently corrupt.\n" + install_hint()
        )
    log("gpu smoke test ok")
    return True
