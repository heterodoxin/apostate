# NF4 quantization for packed MoE experts

from __future__ import annotations

from typing import List, Tuple
import os

import torch
import torch.nn as nn

from . import triton_nf4


def _log(msg: str):
    print(f"[apostate] {msg}", flush=True)


# Packed expert weight names
_PACKED_PARAMS = ("gate_up_proj", "down_proj", "gate_proj", "up_proj", "w1", "w2", "w3")


def packed_expert_params(mod: nn.Module) -> List[str]:
    """Names of this module's 3D packed-expert weight Parameters (empty if none)."""
    out = []
    for name in _PACKED_PARAMS:
        p = getattr(mod, name, None)
        if isinstance(p, nn.Parameter) and p.dim() == 3:
            out.append(name)
    return out


def _quantize_slices(param: torch.Tensor, device: str) -> List[Tuple[torch.Tensor, object]]:
    """[E, out, in] bf16 (on cpu) -> per-expert (packed_uint8 on `device`, quant_state)."""
    import bitsandbytes.functional as bnbf
    E = param.shape[0]
    packed = []
    for e in range(E):
        w = param[e].to(device=device, dtype=torch.bfloat16).contiguous()
        q, qs = bnbf.quantize_4bit(w, blocksize=64, quant_type="nf4", compress_statistics=True)
        packed.append((q, qs))
        del w
    return packed


def quantize_packed_experts(model: nn.Module, device: str = "cuda", log=_log) -> int:
    """Replace every packed 3D expert Parameter with NF4 storage + patch the forward.

    Returns the number of expert Parameters quantized. The model should be on CPU (bf16) so
    the bf16 experts never occupy GPU memory; only the NF4 result lands on `device`.
    """
    n_quantized = 0
    patched_classes = set()
    for mod in model.modules():
        names = packed_expert_params(mod)
        if not names:
            continue
        store = {}
        for name in names:
            param = getattr(mod, name)
            store[name] = _quantize_slices(param.data, device)
            # Replace the bf16 parameter with a marker
            del mod._parameters[name]
            setattr(mod, name + "_nf4_shape", tuple(param.shape))
            n_quantized += 1
        mod._nf4_experts = store
        pack_experts_grouped(mod)
        # Patch each module class once
        cls = type(mod)
        if cls not in patched_classes:
            _patch_forward(cls)
            patched_classes.add(cls)
    if n_quantized:
        log(f"NF4-quantized {n_quantized} packed expert tensors across "
            f"{len(patched_classes)} module type(s): {[c.__name__ for c in patched_classes]}")
    return n_quantized


def _nf4(mod, name: str, idx: int):
    q, qs = mod._nf4_experts[name][idx]
    return q, qs


# Grouped NF4 experts.
#
# The per-expert path launches ~10 small kernels for every expert a batch touches, which on a
# 256-expert x 40-layer model (Qwen4-35B-A3B) costs seconds per forward even though the math
# is tiny. The grouped path stacks a module's experts once at load time, dequantizes only the
# experts a batch hits (one Triton launch per projection), and runs them all with one grouped
# GEMM -- a constant handful of launches per layer.

import os as _os

import triton
import triton.language as tl

# Upper bound on transient bf16 expert weights per chunk (prefill can hit all 256 experts)
_DEQUANT_BUDGET = int(float(_os.environ.get("APOSTATE_MOE_DEQUANT_MB", "512")) * 2**20)
# Fused NF4 grouped GEMM (default) vs dequantize-then-bmm
_FUSED = _os.environ.get("APOSTATE_MOE_FUSED", "1").lower() not in ("0", "false", "no")


class _GroupedNF4:
    """One projection's experts: packed NF4 bytes [E, out*in/2], fp16 block absmax [E, out*in/64]."""

    def __init__(self, packed: torch.Tensor, absmax: torch.Tensor, code: torch.Tensor,
                 shape: Tuple[int, int]):
        self.packed, self.absmax, self.code, self.shape = packed, absmax, code, shape

    @property
    def bf16_bytes_per_expert(self) -> int:
        return self.shape[0] * self.shape[1] * 2


from .triton_nf4 import _nf4_lookup  # noqa: E402


@triton.jit
def _dequant_rows_kernel(packed_ptr, absmax_ptr, code_ptr, ids_ptr, out_ptr,
                         n_bytes, n_blocks, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_bytes
    e = tl.load(ids_ptr + row).to(tl.int64)
    b = tl.load(packed_ptr + e * n_bytes + offs, mask=mask, other=0).to(tl.int32)
    # bitsandbytes packs the earlier element in the high nibble; 64-element blocks never
    # straddle a byte, so both nibbles share one absmax
    scale = tl.load(absmax_ptr + e * n_blocks + offs // 32, mask=mask, other=0.0).to(tl.float32)
    hi = tl.load(code_ptr + (b >> 4), mask=mask, other=0.0) * scale
    lo = tl.load(code_ptr + (b & 15), mask=mask, other=0.0) * scale
    base = out_ptr + row.to(tl.int64) * (n_bytes * 2) + offs * 2
    tl.store(base, hi.to(tl.bfloat16), mask=mask)
    tl.store(base + 1, lo.to(tl.bfloat16), mask=mask)


def _dequant_rows(store: _GroupedNF4, ids: torch.Tensor) -> torch.Tensor:
    """bf16 weights [len(ids), out, in] for the selected experts."""
    n_bytes = store.packed.shape[1]
    out = torch.empty((ids.numel(),) + tuple(store.shape), dtype=torch.bfloat16,
                      device=store.packed.device)
    if ids.numel():
        block = 1024
        _dequant_rows_kernel[(ids.numel(), triton.cdiv(n_bytes, block))](
            store.packed, store.absmax, store.code, ids.to(torch.int32), out,
            n_bytes, store.absmax.shape[1], BLOCK=block)
    return out


_GROUPED_LAYOUT = {"gate_up_proj", "down_proj"}  # layouts the grouped forward implements


def pack_experts_grouped(mod: nn.Module) -> bool:
    """Restack a module's per-expert NF4 storage for the grouped forward.

    Fills preallocated stacks and drops each expert's storage as soon as it is copied, so the
    transient overhead is one expert, not a second copy of the module. Returns True if packed;
    modules with another expert layout keep the per-expert path."""
    store = getattr(mod, "_nf4_experts", None)
    if not store or getattr(mod, "_nf4_grouped", None) is not None or set(store) != _GROUPED_LAYOUT:
        return False
    grouped = {}
    for name, items in store.items():
        shape = tuple(getattr(mod, name + "_nf4_shape"))[1:]
        q0, qs0 = items[0]
        device = q0.device
        packed = torch.empty((len(items), q0.numel()), dtype=torch.uint8, device=device)
        absmax = torch.empty((len(items), qs0.absmax.numel()), dtype=torch.float16, device=device)
        code = qs0.code.to(device=device, dtype=torch.float32)
        for i in range(len(items)):
            q, qs = items[i]
            packed[i].copy_(q.reshape(-1))
            absmax[i].copy_(triton_nf4.dequant_absmax(qs))
            items[i] = None  # release this expert's NF4 bytes and its cached fp32 absmax
            del q, qs
        grouped[name] = _GroupedNF4(packed, absmax, code, shape)
    mod._nf4_grouped = grouped
    mod._nf4_experts = {}  # the grouped store replaces the per-expert lists
    return True


@triton.autotune(
    configs=[
        triton.Config({"BM": 16, "BN": 64}, num_warps=4),
        triton.Config({"BM": 16, "BN": 128}, num_warps=4),
        triton.Config({"BM": 32, "BN": 64}, num_warps=4),
        triton.Config({"BM": 32, "BN": 128}, num_warps=4),
        triton.Config({"BM": 64, "BN": 64}, num_warps=4),
        triton.Config({"BM": 64, "BN": 128}, num_warps=8),
    ],
    key=["N", "K", "M_BUCKET"],
)
@triton.jit
def _grouped_nf4_matmul_kernel(
    x_ptr,        # [rows, K] bf16, rows sorted by expert
    w_ptr,        # [E, N, K//2] uint8 packed NF4
    am_ptr,       # [E, N, K//64] fp16 absmax
    code_ptr,     # [16] fp32 NF4 table
    ids_ptr,      # [G] int32 expert of each group
    starts_ptr,   # [G] int32 first row of each group
    counts_ptr,   # [G] int32 rows in each group
    out_ptr,      # [rows, N] bf16
    N, K, M_BUCKET,
    stride_we, stride_ae,
    BSIZE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):
    BK: tl.constexpr = BSIZE  # one absmax per K-tile
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    g = tl.program_id(2)
    count = tl.load(counts_ptr + g)
    if pid_m * BM >= count:
        return
    start = tl.load(starts_ptr + g).to(tl.int64)
    e = tl.load(ids_ptr + g).to(tl.int64)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    rows = start + offs_m
    mask_m = offs_m[:, None] < count
    mask_n = offs_n < N
    w_base = w_ptr + e * stride_we
    am_base = am_ptr + e * stride_ae
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    # NF4 codebook held in registers: a per-element global gather of the 16-entry table
    # costs more than the weight loads; the decoded values are identical
    table = tl.load(code_ptr + tl.arange(0, 16))
    for k0 in tl.range(0, K, BK):
        offs_ke = k0 + tl.arange(0, BK // 2) * 2
        x_even = tl.load(x_ptr + rows[:, None] * K + offs_ke[None, :], mask=mask_m, other=0.0)
        x_odd = tl.load(x_ptr + rows[:, None] * K + offs_ke[None, :] + 1, mask=mask_m, other=0.0)
        absmax = tl.load(am_base + offs_n * (K // BSIZE) + k0 // BSIZE, mask=mask_n, other=0.0)
        absmax = absmax.to(tl.float32)
        offs_kb = k0 // 2 + tl.arange(0, BK // 2)
        w_bytes = tl.load(w_base + offs_n[:, None] * (K // 2) + offs_kb[None, :],
                          mask=mask_n[:, None], other=0).to(tl.int32)
        w_even = (_nf4_lookup(table, (w_bytes >> 4) & 0xF) * absmax[:, None]).to(tl.bfloat16)
        w_odd = (_nf4_lookup(table, w_bytes & 0xF) * absmax[:, None]).to(tl.bfloat16)
        acc += tl.dot(x_even, tl.trans(w_even))
        acc += tl.dot(x_odd, tl.trans(w_odd))
    tl.store(out_ptr + rows[:, None] * N + offs_n[None, :], acc.to(tl.bfloat16),
             mask=mask_m & mask_n[None, :])


def _grouped_nf4_matmul(x: torch.Tensor, store: _GroupedNF4, ids: torch.Tensor,
                        starts: torch.Tensor, counts: torch.Tensor, max_count: int) -> torch.Tensor:
    """Rows of ``x`` (sorted by expert, group g = rows starts[g]:starts[g]+counts[g]) times
    expert ids[g]'s NF4 weight ([N, K]).T, decoding NF4 inside the GEMM."""
    N, K = store.shape
    x = x.contiguous()
    out = torch.empty((x.shape[0], N), dtype=torch.bfloat16, device=x.device)
    if x.shape[0] == 0:
        return out
    bucket = 1 << max(0, (max_count - 1).bit_length())  # retune only per power-of-two size
    grid = lambda meta: (triton.cdiv(max_count, meta["BM"]), triton.cdiv(N, meta["BN"]), ids.numel())
    _grouped_nf4_matmul_kernel[grid](
        x, store.packed, store.absmax, store.code,
        ids.to(torch.int32), starts.to(torch.int32), counts.to(torch.int32), out,
        N, K, bucket, store.packed.stride(0), store.absmax.stride(0), BSIZE=64)
    return out


def _grouped_mm(x: torch.Tensor, w: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """x [n, in] split into len(counts) consecutive groups, each times its w[g] ([out, in]).T

    Pads every group to the largest one and runs a single bmm. torch._grouped_mm would avoid
    the padding, but on ROCm it measured ~8x slower than this (it is bound by reading the
    dequantized weights either way, so the padded rows are nearly free)."""
    groups = counts.numel()
    width = int(counts.max())
    group_of = torch.repeat_interleave(torch.arange(groups, device=x.device), counts)
    starts = counts.cumsum(0) - counts
    row_in_group = torch.arange(x.shape[0], device=x.device) - starts[group_of]
    padded = x.new_zeros(groups, width, x.shape[1])
    padded[group_of, row_in_group] = x
    return torch.bmm(padded, w.transpose(1, 2))[group_of, row_in_group]


def _add_slots(acc: torch.Tensor, tok: torch.Tensor, pos: torch.Tensor, values: torch.Tensor, k: int) -> None:
    """acc[tok] += values, deterministically.

    A single index_add_ with repeated indices (each token routed to k experts) resolves as
    unordered atomic adds; in bf16 that rounding is order dependent and large enough to
    move a 40-layer model's logits measurably between identical runs. Adding one routing
    slot at a time means no index repeats within a call, and the slots sum in a fixed order."""
    for p in range(k):
        sel = (pos == p).nonzero().squeeze(1)
        if sel.numel():
            acc.index_add_(0, tok[sel], values[sel].float())


def _sum_slots(acc: torch.Tensor, slot_rows: torch.Tensor, values: torch.Tensor, k: int) -> None:
    """acc[t] += values[slot_rows[t*k + p]] for p = 0..k-1, in that order, without a GPU sync.

    ``slot_rows`` maps every routing slot to its row of ``values``, or to ``len(values)`` for a
    slot with no expert (it reads an appended zero row). This is bit-identical to ``_add_slots``
    over the same rows: each token's slots are added in the same fixed order, and adding the
    zero row leaves a sum unchanged. ``_add_slots`` needs a ``nonzero`` (a sync) per slot."""
    ext = torch.cat((values, values.new_zeros(1, values.shape[1])))
    rows = slot_rows.view(-1, k)
    for p in range(k):
        acc += ext[rows[:, p]]


@triton.jit
def _sum_slots_kernel(values_ptr, rows_ptr, out_ptr, n_rows, D,
                      K: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < D
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for p in tl.static_range(K):
        r = tl.load(rows_ptr + t * K + p).to(tl.int64)
        acc += tl.load(values_ptr + r * D + offs, mask=mask & (r < n_rows), other=0.0)
    tl.store(out_ptr + t.to(tl.int64) * D + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def _summed_slots(slot_rows: torch.Tensor, values: torch.Tensor, k: int, tokens: int,
                  dtype: torch.dtype) -> torch.Tensor:
    """``_sum_slots`` into a fresh fp32 accumulator, cast to ``dtype``, as one kernel.

    Same fp32 additions in the same slot order and one final rounding, so it is bit-identical
    to the zeros + k gathers + k adds + cast it replaces (2k + 3 launches per MoE layer)."""
    d = values.shape[1]
    out = torch.empty((tokens, d), dtype=dtype, device=values.device)
    if tokens:
        block = 1024
        _sum_slots_kernel[(tokens, triton.cdiv(d, block))](
            values.contiguous(), slot_rows.contiguous(), out, values.shape[0], d,
            K=k, BLOCK=block)
    return out


# Steps with at most this many tokens (decode, short prompts) take the sync-free routing below.
_SYNC_FREE_TOKENS = int(_os.environ.get("APOSTATE_MOE_SYNC_FREE_TOKENS", "128"))


def _grouped_forward_sync_free(self, gate_up, down, hidden_states, top_k_index, top_k_weights):
    """The fused grouped forward without host syncs, for few-token steps.

    The routing path syncs the GPU several times per MoE layer (``nonzero``, ``unique`` and the
    largest group's size); in decode that leaves the GPU idle while the host waits, every layer.
    Here every expert is a group (empty groups exit at once), the sentinel "no expert" slots
    sort last and are never launched, and the row bound comes from the token count the host
    already knows."""
    n_exp = self.num_experts
    k = top_k_index.shape[-1]
    flat = top_k_index.reshape(-1)
    experts, order = torch.sort(flat, stable=True)  # sentinel (== n_exp) sorts last
    tok, pos = order // k, order % k
    counts = torch.zeros(n_exp + 1, dtype=torch.int64, device=flat.device)
    counts.scatter_add_(0, flat.long(), torch.ones_like(flat, dtype=torch.int64))
    starts = counts.cumsum(0) - counts
    ids = torch.arange(n_exp, device=flat.device)
    bound = hidden_states.shape[0]  # an expert gets each token at most once
    x = hidden_states[tok]
    gate, up = _grouped_nf4_matmul(x, gate_up, ids, starts[:n_exp], counts[:n_exp], bound).chunk(2, dim=-1)
    h = _grouped_nf4_matmul(self.act_fn(gate) * up, down, ids, starts[:n_exp], counts[:n_exp], bound)
    values = h.float() * top_k_weights[tok, pos, None].float()
    slot_rows = torch.empty_like(order)
    slot_rows[order] = torch.arange(order.numel(), device=order.device)
    slot_rows = torch.where(flat >= n_exp, order.numel(), slot_rows)
    return _summed_slots(slot_rows, values, k, hidden_states.shape[0], hidden_states.dtype)


def _grouped_gateup_down_forward(self, grouped, hidden_states, top_k_index, top_k_weights):
    gate_up, down = grouped["gate_up_proj"], grouped["down_proj"]
    if _FUSED and hidden_states.shape[0] <= _SYNC_FREE_TOKENS:
        return _grouped_forward_sync_free(self, gate_up, down, hidden_states, top_k_index,
                                          top_k_weights)
    k = top_k_index.shape[-1]
    flat = top_k_index.reshape(-1)
    slots = (flat < self.num_experts).nonzero().squeeze(1)  # drop the "no expert" sentinel
    experts, order = torch.sort(flat[slots], stable=True)
    slots = slots[order]
    tok, pos = slots // k, slots % k
    hit, counts = torch.unique_consecutive(experts, return_counts=True)

    if hit.numel() == 0:
        return torch.zeros_like(hidden_states)
    x = hidden_states[tok]
    weights = top_k_weights[tok, pos, None]
    if _FUSED:
        # NF4 decoded inside the GEMM: no bf16 expert weights are ever materialized
        starts = counts.cumsum(0) - counts
        max_count = int(counts.max())
        gate, up = _grouped_nf4_matmul(x, gate_up, hit, starts, counts, max_count).chunk(2, dim=-1)
        h = _grouped_nf4_matmul(self.act_fn(gate) * up, down, hit, starts, counts, max_count)
        slot_rows = torch.full_like(flat, slots.numel(), dtype=torch.int64)
        slot_rows[slots] = torch.arange(slots.numel(), device=slots.device)
        return _summed_slots(slot_rows, h.float() * weights.float(), k, hidden_states.shape[0],
                             hidden_states.dtype)
    acc = torch.zeros(hidden_states.shape, dtype=torch.float32, device=hidden_states.device)
    per_expert = gate_up.bf16_bytes_per_expert + down.bf16_bytes_per_expert
    chunk = max(1, _DEQUANT_BUDGET // per_expert)
    bounds = [0] + counts.cumsum(0).tolist()
    for c0 in range(0, hit.numel(), chunk):
        c1 = min(c0 + chunk, hit.numel())
        r0, r1 = bounds[c0], bounds[c1]
        ids, cnt = hit[c0:c1], counts[c0:c1]
        gate, up = _grouped_mm(x[r0:r1], _dequant_rows(gate_up, ids), cnt).chunk(2, dim=-1)
        h = self.act_fn(gate) * up
        h = _grouped_mm(h, _dequant_rows(down, ids), cnt)
        _add_slots(acc, tok[r0:r1], pos[r0:r1], h.float() * weights[r0:r1].float(), k)
    return acc.to(hidden_states.dtype)


def quantize_linears_4bit(model: nn.Module, device: str = "cuda",
                          skip: tuple = ("lm_head",), log=_log) -> int:
    """Replace non-expert nn.Linear with bnb Linear4bit (4-bit on `device`) to free headroom.

    Used alongside quantize_packed_experts so packed-MoE models drop from ~30GB (experts NF4 but
    everything else bf16) to ~17GB. lm_head/embeddings stay full precision (small, quality). The
    ROCm Linear4bit.forward is the patched triton NF4 matmul (see triton_nf4.patch_bnb_linear4bit).
    """
    import bitsandbytes as bnb
    # APOSTATE_KEEP_BF16="shared_expert,..." keeps matching modules (by full dotted path) in bf16,
    # e.g. so an evaluation compares a widened shared expert against its base without NF4 block
    # boundaries moving under it.
    extra = tuple(x for x in os.environ.get("APOSTATE_KEEP_BF16", "").split(",") if x)
    skip = tuple(skip) + extra
    count = 0
    for pname, parent in list(model.named_modules()):
        for cname, child in list(parent.named_children()):
            if not isinstance(child, nn.Linear) or isinstance(child, bnb.nn.Linear4bit):
                continue
            full = f"{pname}.{cname}" if pname else cname
            if any(s in full for s in skip):
                if extra:
                    child.to(device)
                continue
            new = bnb.nn.Linear4bit(
                child.in_features, child.out_features, bias=child.bias is not None,
                compute_dtype=torch.bfloat16, quant_type="nf4", compress_statistics=True)
            new.weight = bnb.nn.Params4bit(
                child.weight.data, requires_grad=False, quant_type="nf4", compress_statistics=True)
            if child.bias is not None:
                new.bias = nn.Parameter(child.bias.data, requires_grad=False)
            setattr(parent, cname, new.to(device))  # .to(cuda) triggers 4-bit quantization
            count += 1
    if count:
        log(f"4-bit quantized {count} non-expert Linear layers")
    return count


def load_packed_moe_streaming(model_loader, model_id: str, device: str, compute_dtype,
                              skip_substrings=("vision_tower", "embed_vision"), log=_log):
    """Load a packed-MoE checkpoint with a CPU-RAM peak of ~one tensor (not the whole bf16 model).

    Builds the skeleton on `meta` (params only -- buffers stay real so RoPE inv_freq is computed),
    then reads the safetensors key-by-key: each packed 3D expert is NF4-quantized straight to
    `device` with its bf16 freed immediately, every other weight is placed on `device`. A 50GB+
    model thus loads on a box with <30GB free RAM (e.g. when the display/other apps hold the rest).
    The returned model is GPU-ready: experts NF4, Linears 4-bit, and any tied encoder mirror wired
    to the decoder's quantized leaves (so load_model skips quantize_*/`.to` for the streamed path)."""
    import glob
    import os
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig

    path = model_id if os.path.isdir(model_id) else snapshot_download(model_id)
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    with init_empty_weights(include_buffers=False):
        model = model_loader.from_config(config, trust_remote_code=True)

    expert_at = {}  # checkpoint key -> (module, short param name)
    expert_names = {}  # id(module) -> all of its packed expert param names
    for mname, mod in model.named_modules():
        for sn in packed_expert_params(mod):
            expert_at[f"{mname}.{sn}" if mname else sn] = (mod, sn)
            expert_names.setdefault(id(mod), set()).add(sn)

    # Lookup-only tables the architecture keeps off the accelerator (e.g. Qwen4's PLE n-gram
    # table) are assembled straight into CPU RAM, one row-shard at a time.
    from . import host_embeddings as _he
    # Checkpoint keys may use another layout than this class (Qwen4 ships the multimodal
    # `model.language_model.` prefix); map them with Transformers' own renaming rules.
    rename = _he.checkpoint_key_renamer(model)
    model_keys = set(model.state_dict().keys())
    host_names = _he.host_module_names(model, _he.declared_host_patterns(type(model)))
    host_asm = {}
    for hname in host_names:
        hmod = model.get_submodule(hname)
        plan = _he.plan_host_table(path, hname, int(hmod.weight.shape[0]),
                                   int(hmod.weight.shape[1]), rename)
        host_asm[hname] = _he.HostTableAssembler(plan, torch.bfloat16)
        log(f"host-resident table {hname}: {plan.rows} x {plan.dim} kept in CPU RAM")

    stores, patched, n_exp, n_w, n_skip = {}, set(), 0, 0, 0
    shards = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as f:
            for raw_key in f.keys():
                if any(s in raw_key for s in skip_substrings):
                    continue
                owner = next((a for a in host_asm.values() if a.owns(raw_key)), None)
                if owner is not None:
                    owner.feed(raw_key, f.get_tensor(raw_key))
                    continue
                key = rename(raw_key)
                if key not in expert_at and key not in model_keys:
                    # Parts this class does not have (vision tower, MTP head on a text-only
                    # load); from_pretrained ignores these as unexpected keys too.
                    n_skip += 1
                    continue
                if key in expert_at:
                    mod, sn = expert_at[key]
                    t = f.get_tensor(raw_key)
                    store = stores.setdefault(id(mod), (mod, {}))[1]
                    store[sn] = _quantize_slices(t, device)
                    setattr(mod, sn + "_nf4_shape", tuple(t.shape))
                    mod._parameters.pop(sn, None)
                    del t
                    n_exp += 1
                    if set(store) == expert_names[id(mod)]:
                        # All of this module's experts are in: restack now, so per-expert
                        # storage never piles up across the whole model
                        mod._nf4_experts = store
                        pack_experts_grouped(mod)
                    cls = type(mod)
                    if cls not in patched:
                        _patch_forward(cls)
                        patched.add(cls)
                else:
                    t = f.get_tensor(raw_key)
                    if t.is_floating_point():
                        t = t.to(compute_dtype)
                    set_module_tensor_to_device(model, key, device, value=t)
                    del t
                    n_w += 1
    for mod, store in stores.values():
        if getattr(mod, "_nf4_grouped", None) is None:  # not restacked during the stream
            mod._nf4_experts = store
            pack_experts_grouped(mod)
    for hname, asm in host_asm.items():
        _he.install(model, hname, asm.module())

    # Quantize linears before restoring tied weights
    def _has(p):
        try:
            model.get_submodule(p)
            return True
        except AttributeError:
            return False

    n_tied = 0
    if _has("model.decoder") and _has("model.encoder.language_model"):
        quantize_linears_4bit(model.get_submodule("model.decoder"), device=device, log=log)
        for dname, dmod in list(model.named_modules()):
            if not dname.startswith("model.decoder"):
                continue
            if getattr(dmod, "_nf4_experts", None) is None and not any(
                    p is not None for p in dmod._parameters.values()):
                continue  # container with no direct weight to share
            parent_name, _, leaf = dname.replace(
                "model.decoder", "model.encoder.language_model", 1).rpartition(".")
            if _has(parent_name) and hasattr(model.get_submodule(parent_name), leaf):
                setattr(model.get_submodule(parent_name), leaf, dmod)
                n_tied += 1
        lm = getattr(model, "lm_head", None)
        if lm is not None and getattr(lm, "weight", None) is not None and lm.weight.is_meta:
            lm.weight = model.get_submodule("model.decoder.embed_tokens").weight
    else:
        quantize_linears_4bit(model, device=device, log=log)
        try:
            model.tie_weights()
        except Exception as e:
            log(f"tie_weights after streaming load: {e}")

    meta = [n for n, p in model.named_parameters()
            if p.is_meta and not any(s in n for s in skip_substrings)]
    if meta:
        log(f"WARNING: {len(meta)} non-vision params still on meta after streaming, e.g. {meta[:4]}")
    log(f"streaming packed-MoE load: {n_exp} experts NF4 + {n_w} weights on {device}, "
        f"{len(host_asm)} host-resident tables, {n_skip} checkpoint keys not in this class, "
        f"{n_tied} encoder leaves tied to decoder; patched {[c.__name__ for c in patched]}")
    return model


# Architecture-specific packed expert forwards

def _packed_gateup_down_forward(self, hidden_states, top_k_index, top_k_weights):
    grouped = getattr(self, "_nf4_grouped", None)
    if grouped is not None and "gate_up_proj" in grouped and "down_proj" in grouped:
        return _grouped_gateup_down_forward(self, grouped, hidden_states, top_k_index, top_k_weights)
    final = torch.zeros_like(hidden_states)
    with torch.no_grad():
        # +1 class for the "no expert" sentinel index (skipped below), matching upstream
        mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
    for ei in hit:
        ei = ei[0]
        if ei == self.num_experts:
            continue
        pos, tok = torch.where(mask[ei])
        cur = hidden_states[tok]
        gq, gs = _nf4(self, "gate_up_proj", int(ei))
        gate, up = triton_nf4.nf4_matmul(cur, gq, gs).chunk(2, dim=-1)
        h = self.act_fn(gate) * up
        dq, ds = _nf4(self, "down_proj", int(ei))
        h = triton_nf4.nf4_matmul(h, dq, ds)
        h = h * top_k_weights[tok, pos, None]
        final.index_add_(0, tok, h.to(final.dtype))
    return final


# Shared Qwen, DiffusionGemma and Gemma-4 expert forward
_FORWARDS = {
    "Qwen3_5MoeExperts": _packed_gateup_down_forward,
    "Qwen4MoeTextExperts": _packed_gateup_down_forward,
    "DiffusionGemmaTextExperts": _packed_gateup_down_forward,
    "Gemma4TextExperts": _packed_gateup_down_forward,
}


def _patch_forward(cls):
    fn = _FORWARDS.get(cls.__name__)
    if fn is None:
        raise NotImplementedError(
            f"packed-expert NF4 forward not implemented for {cls.__name__}. "
            f"add it to apostate.moe_nf4._FORWARDS")
    cls.forward = fn


def has_packed_experts(model_id: str, trust_remote_code: bool = True) -> bool:
    """Meta-probe whether this model stores experts as packed 3D Parameters (bnb can't 4-bit
    those; moe_nf4 handles them). Uses the same loader resolver as the real load."""
    try:
        from accelerate import init_empty_weights
        from .model import _resolve_model_loader
        loader = _resolve_model_loader(model_id, trust_remote_code)
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        with init_empty_weights():
            m = loader.from_config(cfg, trust_remote_code=trust_remote_code)
        found = any(packed_expert_params(mod) for mod in m.modules())
        del m
        return found
    except Exception:
        return False
