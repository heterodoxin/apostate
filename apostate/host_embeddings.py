# Host-resident embedding tables.

"""Keep oversized lookup-only embedding tables in CPU RAM instead of VRAM.

Some architectures carry a very large per-layer embedding (Qwen4's PLE n-gram table is
~41 GB in bf16) that is only ever *indexed*, never multiplied. Transformers already knows
about these: the model class declares them in ``_no_placement_params``. The Qwen4 modeling
code moves the token ids to the table's device and moves the result back, so the table can
live on the CPU while everything else runs on the GPU.

Two things make this non-trivial:

* the checkpoint stores such a table as many row-shards (``<module>.shard_N.weight``), and
  Transformers only merges them when it materializes the module on a device, so the shards
  are re-assembled here into one contiguous CPU tensor;
* Transformers' accelerate hooks try to place offloaded modules on the GPU, so host modules
  are detached from the hook machinery before the table is installed.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn

_SHARD_RE = re.compile(r"\.shard_(\d+)\.weight$")


def _log(msg: str) -> None:
    print(f"[apostate] {msg}", flush=True)


def declared_host_patterns(model_cls) -> List[str]:
    """Parameter patterns the model class asks to keep off the accelerator."""
    pats = getattr(model_cls, "_no_placement_params", None)
    if not pats or not isinstance(pats, (list, tuple)):
        return []
    return [p for p in pats if isinstance(p, str) and p.endswith(".weight")]


def host_module_names(model: nn.Module, patterns: List[str]) -> List[str]:
    """Fully-qualified names of the embedding modules that own the declared parameters."""
    names: List[str] = []
    mods = dict(model.named_modules())
    for pat in patterns:
        mod_suffix = pat[: -len(".weight")]
        for name, mod in mods.items():
            if (name == mod_suffix or name.endswith("." + mod_suffix)) and isinstance(mod, nn.Embedding):
                if name not in names:
                    names.append(name)
    return names


def checkpoint_key_renamer(model: nn.Module) -> Callable[[str], str]:
    """Map raw checkpoint keys to this model's parameter names.

    Uses Transformers' own per-architecture ``WeightRenaming`` rules -- e.g. Qwen4 ships the
    multimodal ``model.language_model.layers...`` layout that its text-only class loads as
    ``model.layers...``. Falls back to the identity if that (internal) API is unavailable."""
    try:
        from transformers.conversion_mapping import get_model_conversion_mapping
        from transformers.core_model_loading import WeightRenaming, rename_source_key
        renamings = [t for t in get_model_conversion_mapping(model) if isinstance(t, WeightRenaming)]
    except Exception:
        return lambda key: key
    if not renamings:
        return lambda key: key
    prefix = getattr(model, "base_model_prefix", None)

    def rename(key: str) -> str:
        try:
            return rename_source_key(key, renamings, [], prefix, None)[0]
        except Exception:
            return key
    return rename


def _checkpoint_files(model_dir: str) -> List[str]:
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as fh:
            files = sorted(set(json.load(fh)["weight_map"].values()))
        return [os.path.join(model_dir, f) for f in files]
    single = os.path.join(model_dir, "model.safetensors")
    if os.path.exists(single):
        return [single]
    import glob
    return sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))


@dataclass
class _TablePlan:
    module: str
    rows: int
    dim: int
    # raw checkpoint key -> (file, row start in the assembled table, number of rows)
    pieces: Dict[str, Tuple[str, int, int]] = field(default_factory=dict)


def plan_host_table(model_dir: str, module: str, rows: int, dim: int,
                    rename: Optional[Callable[[str], str]] = None) -> _TablePlan:
    """Locate every row-shard of ``module`` in the checkpoint and lay them out in order.

    ``module`` is the model-side name; ``rename`` maps raw checkpoint keys onto model names
    (see ``checkpoint_key_renamer``). Plan pieces are keyed by the *raw* checkpoint key."""
    from safetensors import safe_open

    rename = rename or (lambda key: key)
    prefix = module + ".shard_"
    whole = module + ".weight"
    found: List[Tuple[int, str, str, int]] = []  # (shard index, raw key, file, nrows)
    unsharded: Optional[Tuple[str, str]] = None
    for path in _checkpoint_files(model_dir):
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                name = rename(key)
                m = _SHARD_RE.search(name)
                if name.startswith(prefix) and m:
                    found.append((int(m.group(1)), key, path, f.get_slice(key).get_shape()[0]))
                elif name == whole:
                    unsharded = (key, path)
    plan = _TablePlan(module=module, rows=rows, dim=dim)
    if not found:
        if unsharded is None:
            raise KeyError(f"no checkpoint tensor found for host module {module!r}")
        key, path = unsharded
        plan.pieces[key] = (path, 0, rows)
        return plan
    found.sort()
    start = 0
    for _, key, path, nrows in found:
        plan.pieces[key] = (path, start, nrows)
        start += nrows
    if start != rows:
        raise ValueError(f"host table {module!r}: checkpoint shards hold {start} rows, "
                         f"model expects {rows}")
    return plan


class HostTableAssembler:
    """Streams a sharded table into one preallocated CPU tensor (no double copy in RAM)."""

    def __init__(self, plan: _TablePlan, dtype: torch.dtype):
        self.plan = plan
        self.dtype = dtype
        self.table = torch.empty((plan.rows, plan.dim), dtype=dtype, device="cpu")
        self._seen: set = set()

    def owns(self, key: str) -> bool:
        return key in self.plan.pieces

    def feed(self, key: str, tensor: torch.Tensor) -> None:
        _, start, nrows = self.plan.pieces[key]
        if tuple(tensor.shape) != (nrows, self.plan.dim):
            raise ValueError(f"{key}: expected {(nrows, self.plan.dim)}, got {tuple(tensor.shape)}")
        self.table[start:start + nrows].copy_(tensor.to(self.dtype))
        self._seen.add(key)

    def read_all(self) -> None:
        """Feed every piece by reading the checkpoint directly (non-streaming callers)."""
        from safetensors import safe_open
        by_file: Dict[str, List[str]] = {}
        for key, (path, _, _) in self.plan.pieces.items():
            by_file.setdefault(path, []).append(key)
        for path, keys in by_file.items():
            with safe_open(path, framework="pt", device="cpu") as f:
                for key in keys:
                    self.feed(key, f.get_tensor(key))

    def complete(self) -> bool:
        return len(self._seen) == len(self.plan.pieces)

    def module(self) -> nn.Embedding:
        if not self.complete():
            missing = sorted(set(self.plan.pieces) - self._seen)[:3]
            raise RuntimeError(f"host table {self.plan.module!r} incomplete; missing e.g. {missing}")
        emb = nn.Embedding(self.plan.rows, self.plan.dim, dtype=self.dtype, device="meta")
        emb.weight = nn.Parameter(self.table, requires_grad=False)
        return emb


def install(model: nn.Module, module_name: str, emb: nn.Module) -> None:
    parent_name, _, leaf = module_name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, leaf, emb)


@contextlib.contextmanager
def detached(model: nn.Module, module_names: List[str]) -> Iterator[None]:
    """Swap host modules for Identity while the rest of the model moves devices."""
    saved: List[Tuple[str, nn.Module]] = []
    for name in module_names:
        parent_name, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        saved.append((name, getattr(parent, leaf)))
        setattr(parent, leaf, nn.Identity())
    try:
        yield
    finally:
        for name, mod in saved:
            install(model, name, mod)


def host_table_bytes(model_meta: nn.Module, module_names: List[str], dtype_bytes: float) -> float:
    total = 0.0
    mods = dict(model_meta.named_modules())
    for name in module_names:
        w = mods[name].weight
        total += w.numel() * dtype_bytes
    return total


@dataclass
class HostInfo:
    names: List[str]
    rows: Dict[str, Tuple[int, int]]
    bytes: float


def inspect_host_tables(model_id_or_dir: str, loader=None,
                        dtype_bytes: float = 2.0) -> Optional[HostInfo]:
    """Meta-build the model and report which tables must live on the host (None if none).

    ``loader`` must be the AutoModel* class the real load uses, so the module names returned
    here match the loaded model and the checkpoint keys (``model.language_model.layers...``
    for Qwen4's conditional-generation class vs ``model.layers...`` for its text-only class)."""
    try:
        from accelerate import init_empty_weights
        from transformers import AutoConfig, AutoModelForCausalLM
    except Exception:
        return None
    loader = loader or AutoModelForCausalLM
    try:
        cfg = AutoConfig.from_pretrained(model_id_or_dir, trust_remote_code=True)
        with init_empty_weights():
            meta = loader.from_config(cfg, trust_remote_code=True)
    except Exception:
        return None
    patterns = declared_host_patterns(type(meta))
    names = host_module_names(meta, patterns)
    if not names:
        return None
    mods = dict(meta.named_modules())
    rows = {n: (int(mods[n].weight.shape[0]), int(mods[n].weight.shape[1])) for n in names}
    return HostInfo(names=names, rows=rows, bytes=host_table_bytes(meta, names, dtype_bytes))


def check_host_ram(host_bytes: float, available_bytes: float) -> None:
    margin = 4e9
    if host_bytes + margin > available_bytes:
        raise RuntimeError(
            f"host-resident embedding tables need ~{host_bytes / 1e9:.1f} GB of RAM but only "
            f"{available_bytes / 1e9:.1f} GB is free. Free RAM or close other apps.")


def materialize(model: nn.Module, model_dir: str, module_names: List[str],
                dtype: torch.dtype = torch.bfloat16) -> None:
    """Replace accelerate-offloaded host modules with real CPU tables from the checkpoint."""
    from accelerate.hooks import remove_hook_from_module
    rename = checkpoint_key_renamer(model)
    for name in module_names:
        mod = model.get_submodule(name)
        remove_hook_from_module(mod, recurse=True)
        rows, dim = int(mod.weight.shape[0]), int(mod.weight.shape[1])
        asm = HostTableAssembler(plan_host_table(model_dir, name, rows, dim, rename), dtype)
        asm.read_all()
        install(model, name, asm.module())
        _log(f"host-resident table {name}: {rows} x {dim} in CPU RAM")
