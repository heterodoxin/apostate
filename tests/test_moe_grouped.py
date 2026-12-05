import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


class _Experts(torch.nn.Module):
    """Packed experts in the Qwen3.5/Qwen4 layout: gate_up [E, 2I, D], down [E, D, I]."""

    def __init__(self, num_experts=16, hidden=128, inter=64):
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = torch.nn.Parameter(torch.randn(num_experts, 2 * inter, hidden) * 0.05)
        self.down_proj = torch.nn.Parameter(torch.randn(num_experts, hidden, inter) * 0.05)
        self.act_fn = torch.nn.SiLU()


@pytest.fixture
def quantized():
    from apostate import moe_nf4
    torch.manual_seed(0)
    mod = _Experts().to(torch.bfloat16)
    shapes = {n: tuple(getattr(mod, n).shape) for n in ("gate_up_proj", "down_proj")}
    store = {n: moe_nf4._quantize_slices(getattr(mod, n).data, "cuda") for n in shapes}
    for n, s in shapes.items():
        del mod._parameters[n]
        setattr(mod, n + "_nf4_shape", s)
    mod._nf4_experts = store
    return mod.cuda(), store


def _route(tokens, k, num_experts, sentinel_every=0):
    idx = torch.stack([torch.randperm(num_experts)[:k] for _ in range(tokens)]).cuda()
    if sentinel_every:
        idx[::sentinel_every, -1] = num_experts  # the "no expert" slot is skipped
    w = torch.softmax(torch.randn(tokens, k, device="cuda"), -1).to(torch.bfloat16)
    return idx, w


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("tokens,sentinel", [(1, 0), (7, 0), (96, 0), (96, 5)])
def test_grouped_matches_per_expert_loop(quantized, tokens, sentinel, fused, monkeypatch):
    from apostate import moe_nf4
    monkeypatch.setattr(moe_nf4, "_FUSED", fused)
    mod, store = quantized
    x = torch.randn(tokens, 128, device="cuda", dtype=torch.bfloat16)
    idx, w = _route(tokens, 4, mod.num_experts, sentinel)
    with torch.no_grad():
        mod._nf4_grouped, mod._nf4_experts = None, store
        loop = moe_nf4._packed_gateup_down_forward(mod, x, idx, w)
        moe_nf4.pack_experts_grouped(mod)
        assert mod._nf4_experts == {} and mod._nf4_grouped
        grouped = moe_nf4._packed_gateup_down_forward(mod, x, idx, w)
    # Same NF4 weights; only absmax storage (fp32 vs fp16) and summation order differ
    rel = ((grouped.float() - loop.float()).norm() / loop.float().norm()).item()
    assert rel < 1e-2, rel


def test_dequant_matches_bitsandbytes(quantized):
    import bitsandbytes.functional as bnbf
    from apostate import moe_nf4
    mod, store = quantized
    ref = torch.stack([bnbf.dequantize_4bit(q, qs) for q, qs in store["down_proj"]]).float()
    moe_nf4.pack_experts_grouped(mod)
    got = moe_nf4._dequant_rows(mod._nf4_grouped["down_proj"], torch.arange(16, device="cuda"))
    # fp16 absmax + bf16 rounding on both sides: ~0.1%, far below NF4's own error
    assert ((got.float() - ref).norm() / ref.norm()).item() < 5e-3


def test_small_dequant_budget_chunks_identically(quantized, monkeypatch):
    from apostate import moe_nf4
    monkeypatch.setattr(moe_nf4, "_FUSED", False)  # chunking applies to dequantize-then-bmm
    mod, _ = quantized
    moe_nf4.pack_experts_grouped(mod)
    x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    idx, w = _route(64, 4, mod.num_experts)
    with torch.no_grad():
        whole = moe_nf4._packed_gateup_down_forward(mod, x, idx, w)
        monkeypatch.setattr(moe_nf4, "_DEQUANT_BUDGET", 1)  # one expert per chunk
        chunked = moe_nf4._packed_gateup_down_forward(mod, x, idx, w)
    assert torch.allclose(whole.float(), chunked.float(), atol=1e-2, rtol=1e-2)


def test_packing_frees_per_expert_storage_and_skips_other_layouts(quantized):
    from apostate import moe_nf4
    mod, store = quantized
    lists = {n: store[n] for n in store}
    assert moe_nf4.pack_experts_grouped(mod)
    assert all(item is None for items in lists.values() for item in items)
    assert not moe_nf4.pack_experts_grouped(mod)  # idempotent

    other = torch.nn.Module()
    other._nf4_experts = {"w1": [], "w2": []}
    assert not moe_nf4.pack_experts_grouped(other)
    assert other._nf4_experts == {"w1": [], "w2": []}


@pytest.mark.parametrize("fused", [True, False])
def test_grouped_forward_is_bitwise_deterministic(fused, monkeypatch):
    """Every token is routed to k experts; accumulating them with one index_add_ would race."""
    from apostate import moe_nf4
    monkeypatch.setattr(moe_nf4, "_FUSED", fused)
    torch.manual_seed(1)
    mod = _Experts(num_experts=64, hidden=256, inter=128).to(torch.bfloat16)
    shapes = {n: tuple(getattr(mod, n).shape) for n in ("gate_up_proj", "down_proj")}
    mod._nf4_experts = {n: moe_nf4._quantize_slices(getattr(mod, n).data, "cuda") for n in shapes}
    for n, s in shapes.items():
        del mod._parameters[n]
        setattr(mod, n + "_nf4_shape", s)
    mod.cuda()
    moe_nf4.pack_experts_grouped(mod)
    x = torch.randn(2048, 256, device="cuda", dtype=torch.bfloat16)
    idx = torch.stack([torch.randperm(64)[:8] for _ in range(2048)]).cuda()
    w = torch.softmax(torch.randn(2048, 8, device="cuda"), -1).to(torch.bfloat16)
    with torch.no_grad():
        first = moe_nf4._packed_gateup_down_forward(mod, x, idx, w)
        for _ in range(5):
            assert torch.equal(first, moe_nf4._packed_gateup_down_forward(mod, x, idx, w))


@pytest.mark.parametrize("tokens,sentinel", [(1, 0), (16, 0), (16, 3), (96, 5)])
def test_sync_free_decode_path_is_bitwise_identical(quantized, tokens, sentinel, monkeypatch):
    """Few-token steps skip the routing syncs; the output must not change by a single bit."""
    from apostate import moe_nf4
    monkeypatch.setattr(moe_nf4, "_FUSED", True)
    mod, _ = quantized
    moe_nf4.pack_experts_grouped(mod)
    x = torch.randn(tokens, 128, device="cuda", dtype=torch.bfloat16)
    idx, w = _route(tokens, 4, mod.num_experts, sentinel)
    with torch.no_grad():
        monkeypatch.setattr(moe_nf4, "_SYNC_FREE_TOKENS", 0)
        synced = moe_nf4._packed_gateup_down_forward(mod, x, idx, w)
        monkeypatch.setattr(moe_nf4, "_SYNC_FREE_TOKENS", 10**9)
        sync_free = moe_nf4._packed_gateup_down_forward(mod, x, idx, w)
    assert torch.equal(synced, sync_free)


def test_sum_slots_matches_slotwise_index_add():
    from apostate import moe_nf4
    torch.manual_seed(3)
    tokens, k, d = 40, 4, 32
    flat = torch.randint(0, 9, (tokens * k,), device="cuda")  # 8 == "no expert"
    slots = (flat < 8).nonzero().squeeze(1)
    values = torch.randn(slots.numel(), d, device="cuda")
    ref = torch.zeros(tokens, d, device="cuda")
    moe_nf4._add_slots(ref, slots // k, slots % k, values, k)
    got = torch.zeros(tokens, d, device="cuda")
    slot_rows = torch.full_like(flat, slots.numel())
    slot_rows[slots] = torch.arange(slots.numel(), device="cuda")
    moe_nf4._sum_slots(got, slot_rows, values, k)
    assert torch.equal(ref, got)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_fused_slot_sum_kernel_is_bitwise_identical(dtype):
    from apostate import moe_nf4
    torch.manual_seed(4)
    tokens, k, d = 37, 8, 2050  # d not a multiple of the block
    flat = torch.randint(0, 9, (tokens * k,), device="cuda")
    slots = (flat < 8).nonzero().squeeze(1)
    values = torch.randn(slots.numel(), d, device="cuda") * 3
    slot_rows = torch.full_like(flat, slots.numel())
    slot_rows[slots] = torch.arange(slots.numel(), device="cuda")
    ref = torch.zeros(tokens, d, device="cuda")
    moe_nf4._sum_slots(ref, slot_rows, values, k)
    got = moe_nf4._summed_slots(slot_rows, values, k, tokens, dtype)
    assert got.dtype == dtype and torch.equal(ref.to(dtype), got)
