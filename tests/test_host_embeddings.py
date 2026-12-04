import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

from qwen4_tiny import FIXTURE, PLE, meta_model, qwen4_available, shipped  # noqa: E402
from apostate import host_embeddings as he  # noqa: E402

pytestmark = pytest.mark.skipif(not qwen4_available(),
                                reason="installed transformers has no qwen4_moe")
_shipped = shipped


def _meta_renamer():
    return he.checkpoint_key_renamer(meta_model())


def test_declared_patterns_find_the_ple_table():
    from accelerate import init_empty_weights
    with init_empty_weights():
        meta = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(FIXTURE))
    patterns = he.declared_host_patterns(type(meta))
    assert patterns, "qwen4_moe should declare _no_placement_params"
    assert he.host_module_names(meta, patterns) == [PLE]


def test_models_without_declaration_have_no_host_tables():
    class Plain(torch.nn.Module):
        pass
    assert he.declared_host_patterns(Plain) == []


def test_checkpoint_stores_ple_as_shards(tiny_ckpt):
    path, ref = tiny_ckpt
    plan = he.plan_host_table(path, PLE, *ref.shape, _meta_renamer())
    assert len(plan.pieces) > 1
    starts = sorted(start for _, start, _ in plan.pieces.values())
    assert starts[0] == 0


def test_assembled_table_is_bit_exact(tiny_ckpt):
    path, ref = tiny_ckpt
    asm = he.HostTableAssembler(he.plan_host_table(path, PLE, *ref.shape, _meta_renamer()), torch.bfloat16)
    asm.read_all()
    emb = asm.module()
    assert emb.weight.device.type == "cpu"
    assert not emb.weight.requires_grad
    assert torch.equal(emb.weight, ref)


def test_incomplete_table_is_refused(tiny_ckpt):
    path, ref = tiny_ckpt
    asm = he.HostTableAssembler(he.plan_host_table(path, PLE, *ref.shape, _meta_renamer()), torch.bfloat16)
    with pytest.raises(RuntimeError, match="incomplete"):
        asm.module()


def test_row_count_mismatch_is_refused(tiny_ckpt):
    path, ref = tiny_ckpt
    with pytest.raises(ValueError, match="rows"):
        he.plan_host_table(path, PLE, ref.shape[0] + 1, ref.shape[1], _meta_renamer())


def test_detached_keeps_table_untouched_by_model_moves(tiny_ckpt):
    path, ref = tiny_ckpt
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
    with he.detached(model, [PLE]):
        model.to(torch.float32)
    assert model.get_submodule(PLE).weight.dtype == torch.bfloat16
    assert model.model.embed_tokens.weight.dtype == torch.float32


def test_renamer_maps_shipped_keys_to_model_names():
    rename = _meta_renamer()
    assert rename(_shipped(PLE + ".shard_3.weight")) == PLE + ".shard_3.weight"
    assert rename("model.language_model.layers.0.mlp.experts.gate_up_proj") == \
        "model.layers.0.mlp.experts.gate_up_proj"


def test_planner_needs_renaming_for_shipped_layout(tiny_ckpt):
    path, ref = tiny_ckpt
    with pytest.raises(KeyError):
        he.plan_host_table(path, PLE, *ref.shape)


def test_host_ram_check():
    he.check_host_ram(10e9, 100e9)
    with pytest.raises(RuntimeError, match="RAM"):
        he.check_host_ram(41e9, 30e9)


def test_inspect_reports_host_bytes():
    info = he.inspect_host_tables(FIXTURE)
    assert info is not None and info.names == [PLE]
    rows, dim = info.rows[PLE]
    assert info.bytes == rows * dim * 2.0


gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _forward_ok(model):
    ids = torch.randint(0, 1000, (1, 12), device="cuda:0")
    with torch.no_grad():
        logits = model(input_ids=ids).logits
    assert logits.device.type == "cuda"
    assert torch.isfinite(logits).all()


@gpu
def test_streaming_loader_keeps_ple_in_host_ram(tiny_ckpt, monkeypatch):
    from apostate import moe_nf4
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4
    path, ref = tiny_ckpt
    # The streaming loader patches the experts class; undo it so later tests see stock bf16
    monkeypatch.setattr(q4.Qwen4MoeTextExperts, "forward", q4.Qwen4MoeTextExperts.forward)

    # Reference logits from the plain bf16 model, taken before the class is patched
    torch.manual_seed(1)
    ids = torch.randint(0, 1000, (2, 16), device="cuda:0")
    bf16 = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0})
    with torch.no_grad():
        expected = bf16(input_ids=ids).logits.float().flatten()
    del bf16

    model = moe_nf4.load_packed_moe_streaming(AutoModelForCausalLM, path, "cuda", torch.bfloat16,
                                              log=lambda *_: None)
    table = model.get_submodule(PLE).weight
    assert table.device.type == "cpu"
    assert torch.equal(table, ref)
    assert model.model.embed_tokens.weight.device.type == "cuda"
    _forward_ok(model)

    # NF4 experts + host PLE must track the plain bf16 model closely
    with torch.no_grad():
        got = model(input_ids=ids).logits.float().flatten()
    cos = torch.nn.functional.cosine_similarity(got, expected, dim=0).item()
    assert cos > 0.98, f"streamed model diverges from bf16 reference (cos={cos:.4f})"


@gpu
def test_plain_4bit_path_materializes_ple_on_host(tiny_ckpt):
    from transformers import BitsAndBytesConfig
    path, ref = tiny_ckpt
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_compute_dtype=torch.bfloat16,
                           llm_int8_enable_fp32_cpu_offload=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, quantization_config=q, device_map={"": 0, PLE: "cpu"})
    he.materialize(model, path, [PLE])
    table = model.get_submodule(PLE).weight
    assert table.device.type == "cpu"
    assert torch.equal(table, ref)
    _forward_ok(model)
