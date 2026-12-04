from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")
from safetensors import safe_open  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

import json

from qwen4_tiny import MTP_KEY, MTP_SHARED, VISION_KEY, meta_model, qwen4_available  # noqa: E402
from apostate import diode, ticv  # noqa: E402
from apostate.config import ApostateConfig  # noqa: E402

pytestmark = pytest.mark.skipif(not qwen4_available(), reason="installed transformers has no qwen4_moe")


def test_qwen4_premlp_input_is_the_mixed_hyper_connection_output(tiny_ckpt):
    path, _ = tiny_ckpt
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    layer = ticv._decoder(model).layers[0]
    assert ticv._premlp_norm(layer) is layer.mlp_hyper_connection
    seen = {}

    def capture(_m, _i, o):  # must return None: a returned value would replace the output
        seen["x"] = o[0] if isinstance(o, (tuple, list)) else o

    ticv._premlp_norm(layer).register_forward_hook(capture)
    with torch.no_grad():
        model(input_ids=torch.randint(0, 1000, (2, 5)))
    assert seen["x"].shape == (2, 5, model.config.hidden_size)  # mixed down from hc streams


def test_qwen4_neuron_lives_in_the_shared_expert():
    layer = ticv._decoder(meta_model()).layers[0]
    assert ticv._gated_mlp(layer) is layer.mlp.shared_expert
    assert ticv._shared_expert_gate(layer) is layer.mlp.shared_expert_gate


def _synthetic_fit(model, band):
    """Detector/actuator/threshold/constant-dim/gate-scale stand-ins for every band layer."""
    hidden = model.config.hidden_size
    nl = len(ticv._decoder(model).layers)
    gen = torch.Generator().manual_seed(3)
    unit = lambda: (lambda v: v / v.norm())(torch.randn(hidden, generator=gen))  # noqa: E731
    detector = [unit() if li in band else None for li in range(nl)]
    actuator = [unit() if li in band else None for li in range(nl)]
    theta = [0.5 if li in band else None for li in range(nl)]
    cd = [li % hidden if li in band else None for li in range(nl)]
    m = [2.0 if li in band else None for li in range(nl)]
    gscale = [0.25 if li in band else 1.0 for li in range(nl)]
    return detector, actuator, theta, cd, m, gscale


def _tensors(directory):
    out = {}
    for p in sorted(Path(directory).glob("*.safetensors")):
        with safe_open(str(p), framework="pt", device="cpu") as f:
            out.update({k: f.get_tensor(k) for k in f.keys()})
    return out


def test_streaming_diode_bake_matches_in_memory_bake(tiny_ckpt, tmp_path):
    src, _ = tiny_ckpt
    band = {1, 2}
    cfg = ApostateConfig(method="diode", model=src, output_dir=str(tmp_path),
                         diode_shared_expert_mode="overwrite")
    fit = _synthetic_fit(meta_model(), band)

    written = diode._bake_diode_streaming(cfg, band, 1.0, *fit)
    assert written == len(band)

    reference = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16)
    nl, hidden = len(ticv._decoder(reference).layers), reference.config.hidden_size
    bundle = diode.ModelBundle(model=reference, tokenizer=None, num_layers=nl, hidden_size=hidden)
    diode._bake(bundle, cfg, band, 1.0, *fit)
    baked = AutoModelForCausalLM.from_pretrained(str(tmp_path), dtype=torch.bfloat16)
    for (k, a), (_, b) in zip(reference.state_dict().items(), baked.state_dict().items()):
        assert torch.equal(a, b), k


def test_streaming_diode_bake_touches_only_band_shared_experts(tiny_ckpt, tmp_path):
    src, _ = tiny_ckpt
    band = {1, 2}
    cfg = ApostateConfig(method="diode", model=src, output_dir=str(tmp_path),
                         diode_shared_expert_mode="overwrite")
    diode._bake_diode_streaming(cfg, band, 1.0, *_synthetic_fit(meta_model(), band))
    before, after = _tensors(src), _tensors(tmp_path)
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    expected = {f"model.language_model.layers.{li}.mlp.shared_expert.{p}.weight"
                for li in band for p in ("gate_proj", "up_proj", "down_proj")}
    assert changed == expected
    assert torch.equal(before[VISION_KEY], after[VISION_KEY])
    assert torch.equal(before[MTP_KEY], after[MTP_KEY])


def test_gate_scale_strengthens_the_down_column():
    cfg = ApostateConfig(method="diode")
    hidden = 8
    det, act = torch.ones(hidden) / hidden ** 0.5, torch.ones(hidden) / hidden ** 0.5
    _, _, plain = diode._neuron_rows(cfg, 1.0, det, act, 0.1, 0, 2.0, hidden)
    _, _, gated = diode._neuron_rows(cfg, 1.0, det, act, 0.1, 0, 2.0, hidden, gscale_li=0.25)
    assert torch.allclose(gated, plain / 0.25)


def test_padded_bake_widens_every_shared_expert_and_keeps_the_originals(tiny_ckpt, tmp_path):
    src, _ = tiny_ckpt
    band = {1, 2}
    cfg = ApostateConfig(method="diode", model=src, output_dir=str(tmp_path))  # pad is the default
    fit = _synthetic_fit(meta_model(), band)
    written = diode._bake_diode_streaming(cfg, band, 1.0, *fit)
    assert written == len(band)

    before, after = _tensors(src), _tensors(tmp_path)
    width = json.loads((tmp_path / "config.json").read_text())["shared_expert_intermediate_size"]
    assert width == 96  # 64 neurons + 1, rounded up to the 32-block GGUF quantizers need
    nl = len(ticv._decoder(meta_model()).layers)
    for li in range(nl):
        for proj, dim in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
            k = f"model.language_model.layers.{li}.mlp.shared_expert.{proj}.weight"
            assert after[k].shape[dim] == width
            kept = after[k][:64] if dim == 0 else after[k][:, :64]
            assert torch.equal(kept, before[k]), k  # original neurons byte-identical
            extra = after[k][64:] if dim == 0 else after[k][:, 64:]
            if li in band:
                assert extra.select(dim, 0).abs().sum() > 0 and extra.narrow(dim, 1, width - 65).abs().sum() == 0
            else:
                assert extra.abs().sum() == 0
    # the MTP head's shared expert agrees with the new config, padded with zeros
    for proj, dim in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
        k = MTP_SHARED.format(proj)
        assert after[k].shape[dim] == width
        assert torch.equal(after[k].narrow(dim, 0, 64), before[k])
        assert after[k].narrow(dim, 64, width - 64).abs().sum() == 0
    assert torch.equal(before[VISION_KEY], after[VISION_KEY])
    # the source config is untouched (no write through a hardlink)
    assert json.loads((Path(src) / "config.json").read_text())["shared_expert_intermediate_size"] == 64


def test_padded_bake_at_zero_strength_computes_the_base_function(tiny_ckpt, tmp_path):
    src, _ = tiny_ckpt
    band = {1, 2}
    cfg = ApostateConfig(method="diode", model=src, output_dir=str(tmp_path), diode_strength=0.0)
    diode._bake_diode_streaming(cfg, band, 1.0, *_synthetic_fit(meta_model(), band))
    base = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32)
    padded = AutoModelForCausalLM.from_pretrained(str(tmp_path), dtype=torch.float32)
    assert ticv._gated_mlp(ticv._decoder(padded).layers[0]).gate_proj.out_features == 96
    ids = torch.randint(0, 1000, (2, 7), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        assert torch.allclose(base(input_ids=ids).logits, padded(input_ids=ids).logits, atol=1e-5)


def test_ratio_theta_hits_the_target_when_the_reference_varies():
    gen = torch.Generator().manual_seed(0)
    proj = torch.randn(20000, generator=gen)
    ref = 1.0 + 0.4 * torch.rand(20000, generator=gen) - 0.2  # reference varies +-20%
    for mode, tol in (("ratio", 0.002), ("raw", None)):
        theta, ok = diode._calibrate_theta(proj, ref, 0.002, mode)
        fire = float(((proj - theta * ref) > 0).float().mean())
        assert ok
        if tol is not None:
            assert abs(fire - 0.002) < tol
    # a reference that changes sign cannot be thresholded
    _, ok = diode._calibrate_theta(proj, ref - 1.0, 0.002)
    assert not ok


def test_parse_band_accepts_the_cli_string():
    assert diode._parse_band("0.3,0.78") == (0.3, 0.78)
    assert diode._parse_band((0.22, 0.78)) == (0.22, 0.78)


def test_auto_theta_uses_ratio_only_for_shared_expert_hosts():
    cfg = ApostateConfig(method="diode")
    assert diode._theta_mode(meta_model(), cfg) == "ratio"
    cfg.diode_theta = "raw"
    assert diode._theta_mode(meta_model(), cfg) == "raw"


def test_raw_theta_never_skips_a_layer():
    proj = torch.randn(1000)
    _, ok = diode._calibrate_theta(proj, torch.zeros(1000), 0.01, "raw")
    assert ok


def test_auto_theta_keeps_raw_calibration_for_dense_models():
    from accelerate import init_empty_weights
    from transformers import Qwen3Config
    cfg = Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=100)
    with init_empty_weights():
        dense = AutoModelForCausalLM.from_config(cfg)
    assert diode._theta_mode(dense, ApostateConfig(method="diode")) == "raw"
    assert not diode._pads_shared_expert(dense, ApostateConfig(method="diode"))
