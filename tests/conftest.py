import pytest


@pytest.fixture(scope="session")
def tiny_ckpt(tmp_path_factory):
    """(path, PLE table) of a tiny Qwen4 MoE checkpoint in the shipped layout."""
    from qwen4_tiny import build_checkpoint, qwen4_available
    if not qwen4_available():
        pytest.skip("installed transformers has no qwen4_moe")
    out = tmp_path_factory.mktemp("qwen4_tiny")
    return str(out), build_checkpoint(out)
