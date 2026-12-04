import pytest
import torch

bnb = pytest.importorskip("bitsandbytes")

from apostate import triton_nf4  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.version.hip), reason="the Triton NF4 patch is ROCm-only")


def _linear4bit(in_features, out_features):
    torch.manual_seed(0)
    ref = torch.nn.Linear(in_features, out_features, bias=False, dtype=torch.bfloat16)
    q = bnb.nn.Linear4bit(in_features, out_features, bias=False, quant_type="nf4",
                          compute_dtype=torch.bfloat16)
    q.weight = bnb.nn.Params4bit(ref.weight.data.clone(), requires_grad=False, quant_type="nf4")
    return q.cuda().eval()


@pytest.mark.parametrize("in_features", [128, 544])  # 544: a padded shared expert, rows straddle blocks
def test_patched_forward_matches_bitsandbytes(in_features):
    triton_nf4.patch_bnb_linear4bit()
    layer = _linear4bit(in_features, 256)
    x = torch.randn(5, in_features, dtype=torch.bfloat16, device="cuda")
    W = bnb.functional.dequantize_4bit(layer.weight.data, layer.weight.quant_state).to(torch.bfloat16)
    expected = (x.float() @ W.float().T)
    with torch.no_grad():
        got = layer(x).float()
    assert torch.allclose(got, expected, atol=0.05, rtol=0.02)
