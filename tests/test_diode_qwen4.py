from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")
from safetensors import safe_open  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

from qwen4_tiny import MTP_KEY, VISION_KEY, meta_model, qwen4_available  # noqa: E402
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
    cfg = ApostateConfig(method="diode", model=src, output_dir=str(tmp_path))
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
    cfg = ApostateConfig(method="diode", model=src, output_dir=str(tmp_path))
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
