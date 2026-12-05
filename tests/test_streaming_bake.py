import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")
from safetensors import safe_open  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

from qwen4_tiny import MTP_KEY, VISION_KEY, meta_model, qwen4_available, shipped  # noqa: E402
from apostate import bake as bake_mod  # noqa: E402
from apostate.bake import _bake_kcrn_streaming, _edit_kcrn_writer, _kcrn_writer  # noqa: E402
from apostate.config import ApostateConfig  # noqa: E402
from apostate.kcrn_runner import _load_saved_edits, _save_fitted_edits  # noqa: E402
from apostate.model import ModelBundle, model_metadata  # noqa: E402

pytestmark = pytest.mark.skipif(not qwen4_available(),
                                reason="installed transformers has no qwen4_moe")


def _bundle(model):
    n_layers, hidden = model_metadata(model)
    return ModelBundle(model=model, tokenizer=None, num_layers=n_layers, hidden_size=hidden)


def _writer_tensor(mod):
    w = getattr(mod, "weight", None)
    if isinstance(w, torch.Tensor) and w.ndim == 2:
        return w
    return mod.down_proj


def _edits(rank=2):
    """Random rank-``rank`` KCRN edits on every writer of the first two layers."""
    bundle = _bundle(meta_model())
    gen = torch.Generator().manual_seed(7)
    edits = []
    for layer in range(2):
        for wi, mod in enumerate(bundle.layer_writers(bundle.layers()[layer])):
            rows, cols = _writer_tensor(mod).shape[-2:]
            edits.append({
                "kind": "kcrn", "layer": layer, "writer_index": wi,
                "left": torch.randn(rows, rank, generator=gen) * 1e-2,
                "right": torch.randn(rank, cols, generator=gen),
            })
    return edits


def _shard_tensors(directory):
    out = {}
    for path in sorted(Path(directory).glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as f:
            out.update({k: f.get_tensor(k) for k in f.keys()})
    return out


@pytest.fixture(scope="module")
def baked(tiny_ckpt, tmp_path_factory):
    src, _ = tiny_ckpt
    out = tmp_path_factory.mktemp("baked")
    edits = _edits()
    metrics = {}
    cfg = ApostateConfig(method="kcrn", model=src, output_dir=str(out))
    _bake_kcrn_streaming(cfg, edits, None, metrics)
    return src, str(out), edits, metrics


def test_edits_cover_packed_experts_and_linears():
    kinds = set()
    bundle = _bundle(meta_model())
    for e in _edits():
        kinds.add(_writer_tensor(_kcrn_writer(bundle, e)).ndim)
    assert kinds == {2, 3}


def test_matches_in_memory_bake_bit_exactly(baked):
    src, out, edits, _ = baked
    expected = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16)
    bundle = _bundle(expected)
    for e in edits:
        _edit_kcrn_writer(_kcrn_writer(bundle, e), e["left"], e["right"])
    got = AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16)
    exp_sd, got_sd = expected.state_dict(), got.state_dict()
    assert exp_sd.keys() == got_sd.keys()
    for k in exp_sd:
        assert torch.equal(exp_sd[k], got_sd[k]), k


def test_only_writer_tensors_change(baked):
    src, out, edits, _ = baked
    before, after = _shard_tensors(src), _shard_tensors(out)
    assert before.keys() == after.keys()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed, "no tensor was edited"
    assert all(k.startswith("model.language_model.layers.0.") or
               k.startswith("model.language_model.layers.1.") for k in changed)
    assert len(changed) == len({(e["layer"], e["writer_index"]) for e in edits})


def test_preserves_parts_the_loader_does_not_instantiate(baked):
    src, out, _, _ = baked
    before, after = _shard_tensors(src), _shard_tensors(out)
    for key in (VISION_KEY, MTP_KEY, shipped("model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight")):
        assert torch.equal(before[key], after[key])


def test_copies_layout_and_side_files(baked):
    src, out, _, _ = baked
    assert sorted(p.name for p in Path(src).iterdir()) == sorted(p.name for p in Path(out).iterdir())
    assert json.loads((Path(out) / "model.safetensors.index.json").read_text()) == \
        json.loads((Path(src) / "model.safetensors.index.json").read_text())


def test_reports_post_bake_metrics(tiny_ckpt, tmp_path):
    src, _ = tiny_ckpt
    edits = _edits()
    # Orthonormal [writer_input_width, rank] bases, as KCRN hands them to the bake
    bases = {(e["layer"], e["writer_index"]):
             torch.linalg.qr(torch.randn(e["right"].shape[1], 3))[0] for e in edits}
    metrics = {}
    cfg = ApostateConfig(method="kcrn", model=src, output_dir=str(tmp_path))
    _bake_kcrn_streaming(cfg, edits, bases, metrics)
    assert set(metrics) == {f"{e['layer']}:{e['writer_index']}" for e in edits}
    assert all("post_bake_preservation_error" in m for m in metrics.values())


def test_no_metrics_without_preserve_bases(baked):
    _, _, _, metrics = baked
    assert metrics == {}


def test_refuses_to_overwrite_its_source(tiny_ckpt):
    src, _ = tiny_ckpt
    cfg = ApostateConfig(method="kcrn", model=src, output_dir=src)
    with pytest.raises(ValueError, match="distinct"):
        _bake_kcrn_streaming(cfg, _edits(), None, None)


def test_bake_dispatches_to_streaming_when_ram_is_short(tiny_ckpt, tmp_path, monkeypatch):
    src, _ = tiny_ckpt
    called = {}

    def fake_streaming(cfg, edits, preserve_bases, metrics):
        called["edits"] = len(edits)
        return cfg.output_dir

    monkeypatch.setattr(bake_mod, "_streaming_bake_needed", lambda model_id: True)
    monkeypatch.setattr(bake_mod, "_bake_kcrn_streaming", fake_streaming)
    cfg = ApostateConfig(method="kcrn", model=src, output_dir=str(tmp_path))
    edits = _edits()
    assert bake_mod.bake(cfg, {"edits": edits}) == str(tmp_path)
    assert called["edits"] == len(edits)


def test_saved_edits_round_trip(tmp_path):
    edits = _edits()
    path = _save_fitted_edits(tmp_path / "kcrn_edits.pt", edits, 4.0, 1e-6)
    loaded, meta = _load_saved_edits(str(path))
    assert meta == {"strength": 4.0, "ridge": 1e-6}
    assert len(loaded) == len(edits)
    for a, b in zip(edits, loaded):
        assert (a["layer"], a["writer_index"]) == (b["layer"], b["writer_index"])
        assert torch.equal(a["left"], b["left"]) and torch.equal(a["right"], b["right"])


def test_untouched_shards_are_hardlinked(baked):
    import os
    src, out, _, _ = baked
    # The fixture's second file holds only PLE row-shards, which KCRN never writes
    name = "model-00002-of-00002.safetensors"
    assert os.path.samefile(Path(src) / name, Path(out) / name)
    edited = "model-00001-of-00002.safetensors"
    assert not os.path.samefile(Path(src) / edited, Path(out) / edited)


def test_rebake_never_writes_through_links_into_the_source(tiny_ckpt, tmp_path):
    src, _ = tiny_ckpt
    before = _shard_tensors(src)
    cfg = ApostateConfig(method="kcrn", model=src, output_dir=str(tmp_path))
    _bake_kcrn_streaming(cfg, _edits(), None, None)
    # Simulate a stale hardlink where an edited shard is about to be written
    edited = tmp_path / "model-00001-of-00002.safetensors"
    edited.unlink()
    os_link = __import__("os").link
    os_link(Path(src) / edited.name, edited)
    _bake_kcrn_streaming(cfg, _edits(), None, None)
    after = _shard_tensors(src)
    assert all(torch.equal(before[k], after[k]) for k in before)


def _writer_names(bundle, layer=0):
    lay = bundle.layers()[layer]
    names = {id(m): n for n, m in lay.named_modules()}
    return [names[id(w)] for w in bundle.layer_writers(lay)]


def test_nf4_packed_experts_keep_their_writer_index():
    """The fit runs on NF4 experts (Parameter replaced by a shape marker), the bake on a
    fresh bf16 copy: both must enumerate the same writers at the same indices."""
    plain = _bundle(meta_model())
    quantized = _bundle(meta_model())
    for mod in quantized.model.modules():
        down = getattr(mod, "down_proj", None)
        if isinstance(down, torch.nn.Parameter) and down.dim() == 3:
            for name in ("gate_up_proj", "down_proj"):
                shape = tuple(getattr(mod, name).shape)
                del mod._parameters[name]
                setattr(mod, name + "_nf4_shape", shape)
    assert _writer_names(plain) == _writer_names(quantized)
    assert "mlp.experts" in _writer_names(plain)


def test_bake_refuses_an_edit_resolving_to_another_writer(tiny_ckpt, tmp_path):
    src, _ = tiny_ckpt
    bundle = _bundle(meta_model())
    names = _writer_names(bundle)
    edit = _edits()[0]
    edit["writer"] = next(n for n in names if n != names[edit["writer_index"]])
    cfg = ApostateConfig(method="kcrn", model=src, output_dir=str(tmp_path))
    with pytest.raises(ValueError, match="refusing to bake"):
        _bake_kcrn_streaming(cfg, [edit], None, None)


def test_named_edits_bake_normally(tiny_ckpt, tmp_path):
    src, _ = tiny_ckpt
    bundle = _bundle(meta_model())
    edits = _edits()
    for e in edits:
        e["writer"] = _writer_names(bundle, e["layer"])[e["writer_index"]]
    cfg = ApostateConfig(method="kcrn", model=src, output_dir=str(tmp_path))
    _bake_kcrn_streaming(cfg, edits, None, None)
