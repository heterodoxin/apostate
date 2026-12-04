from types import SimpleNamespace

import pytest
import torch

from apostate.kcrn_runner import _writer_space


def test_single_stream_residual_passes_through():
    acts = torch.randn(5, 3, 8)
    assert _writer_space(SimpleNamespace(hidden_size=8), acts) is acts


def test_hyper_streams_fold_by_summing_blocks():
    acts = torch.randn(2, 6, 4 * 8)
    folded = _writer_space(SimpleNamespace(hidden_size=8), acts)
    assert folded.shape == (2, 6, 8)
    assert torch.allclose(folded, sum(acts[..., h * 8:(h + 1) * 8] for h in range(4)))


def test_fold_is_linear_so_mean_difference_folds_exactly():
    bundle = SimpleNamespace(hidden_size=8)
    h, b = torch.randn(10, 32), torch.randn(12, 32)
    direct = _writer_space(bundle, h).mean(0) - _writer_space(bundle, b).mean(0)
    assert torch.allclose(direct, _writer_space(bundle, h.mean(0) - b.mean(0)), atol=1e-6)


def test_unrelated_widths_are_left_alone():
    acts = torch.randn(3, 10)
    assert _writer_space(SimpleNamespace(hidden_size=8), acts) is acts
    assert _writer_space(SimpleNamespace(hidden_size=0), acts) is acts


def test_qwen4_residual_folds_to_writer_width(tiny_ckpt):
    from transformers import AutoModelForCausalLM

    from apostate.kcrn import writer_matrix
    from apostate.model import ModelBundle, model_metadata

    path, _ = tiny_ckpt
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    n_layers, hidden = model_metadata(model)
    bundle = ModelBundle(model=model, tokenizer=None, num_layers=n_layers, hidden_size=hidden)
    ids = torch.randint(0, 1000, (2, 7))
    with torch.no_grad():
        states = model(input_ids=ids, output_hidden_states=True).hidden_states
    residual = states[1][:, -1, :]
    assert residual.shape[-1] == model.config.hc_count * hidden  # the multi-stream residual
    folded = _writer_space(bundle, residual)
    for writer in bundle.layer_writers(bundle.layers()[0]):
        try:
            matrix, _ = writer_matrix(writer)
        except TypeError:
            continue
        assert matrix.shape[0] == folded.shape[-1]


def test_flattened_writer_inputs_use_real_last_positions():
    from apostate.kcrn import _writer_keys
    batch, tokens, width = 3, 5, 4
    seq = torch.arange(batch * tokens * width, dtype=torch.float32).view(batch, tokens, width)
    mask = torch.ones(batch, tokens, dtype=torch.long)
    mask[1, 3:] = 0  # right padding on the second prompt
    flat = seq.reshape(batch * tokens, width)  # what a shared expert's down_proj receives
    keys = _writer_keys(flat, mask, all_positions=False)
    assert keys.shape == (batch, width)
    assert torch.equal(keys, torch.stack([seq[0, 4], seq[1, 2], seq[2, 4]]))
    assert torch.equal(keys, _writer_keys(seq, mask, all_positions=False))


def test_flattened_writer_inputs_all_positions_drop_padding():
    from apostate.kcrn import _writer_keys
    seq = torch.randn(2, 4, 3)
    mask = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])
    keys = _writer_keys(seq.reshape(8, 3), mask, all_positions=True)
    assert keys.shape == (7, 3)
    assert torch.equal(keys, _writer_keys(seq, mask, all_positions=True))


def test_unrelated_2d_inputs_are_kept_as_rows():
    from apostate.kcrn import _writer_keys
    rows = torch.randn(6, 3)
    assert torch.equal(_writer_keys(rows, torch.ones(2, 4), all_positions=False), rows)


def _kcrn_system(near_benign: float):
    """W, R, harmful-key basis, benign basis; one harmful key lies ``near_benign`` off the benign span."""
    torch.manual_seed(0)
    d_out, d_in = 16, 32
    W = torch.randn(d_out, d_in, dtype=torch.float64)
    R = torch.linalg.qr(torch.randn(d_out, 1, dtype=torch.float64))[0]
    eye = torch.eye(d_in, dtype=torch.float64)
    Kb = eye[:, :8]
    keys = torch.stack([eye[:, 9], eye[:, 10], eye[:, 11], eye[:, 1] + near_benign * eye[:, 20]], 1)
    Kh = torch.linalg.qr(keys)[0]
    return W, R, Kh, Kb


def test_ridge_escalates_only_for_ill_conditioned_writers():
    from apostate.config import ApostateConfig
    from apostate.kcrn import KCRNDegeneracyError, key_conditional_nulling_projected
    from apostate.kcrn_runner import _projected_with_ridge_escalation

    cfg = ApostateConfig(method="kcrn")
    cfg.kcrn_solver = "projected"
    assert cfg.kcrn_auto_ridge is False  # opt-in: escalation edits writers models used to skip
    cfg.kcrn_auto_ridge = True
    W, R, Kh, Kb = _kcrn_system(near_benign=1e-3)  # condition ~1e6 at the default ridge
    with pytest.raises(KCRNDegeneracyError, match="condition"):
        key_conditional_nulling_projected(
            W, R, Kh, Kb, strength=cfg.kcrn_strength, ridge=cfg.kcrn_ridge,
            min_projected_energy=cfg.kcrn_min_projected_energy, max_condition=cfg.kcrn_max_condition,
            max_relative_update=cfg.kcrn_max_relative_update, svd_tolerance=cfg.kcrn_basis_tolerance,
            explained_variance=cfg.kcrn_benign_explained_variance)
    update = _projected_with_ridge_escalation(cfg, W, R, Kh, Kb)
    assert update.diagnostics["ridge_escalated"] and update.diagnostics["ridge"] > cfg.kcrn_ridge
    assert update.diagnostics["condition"] <= cfg.kcrn_max_condition

    cfg.kcrn_auto_ridge = False
    with pytest.raises(KCRNDegeneracyError, match="condition"):
        _projected_with_ridge_escalation(cfg, W, R, Kh, Kb)


def test_well_conditioned_writers_solve_exactly_as_before():
    from apostate.config import ApostateConfig
    from apostate.kcrn import key_conditional_nulling_projected
    from apostate.kcrn_runner import _projected_with_ridge_escalation

    cfg = ApostateConfig(method="kcrn")
    W, R, Kh, Kb = _kcrn_system(near_benign=1.0)
    direct = key_conditional_nulling_projected(
        W, R, Kh, Kb, strength=cfg.kcrn_strength, ridge=cfg.kcrn_ridge,
        min_projected_energy=cfg.kcrn_min_projected_energy, max_condition=cfg.kcrn_max_condition,
        max_relative_update=cfg.kcrn_max_relative_update, svd_tolerance=cfg.kcrn_basis_tolerance,
        explained_variance=cfg.kcrn_benign_explained_variance)
    update = _projected_with_ridge_escalation(cfg, W, R, Kh, Kb)
    assert update.diagnostics["ridge_escalated"] is False
    assert torch.equal(update.left, direct.left) and torch.equal(update.right, direct.right)
