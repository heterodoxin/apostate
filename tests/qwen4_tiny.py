"""A tiny random Qwen4 MoE checkpoint laid out the way Qwen ships the real one."""

import json
import os
import shutil

import torch

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "qwen4_moe_tiny")
PLE = "model.layers.1.ple.ple_embedding.ngram_embedding"
VISION_KEY = "model.visual.blocks.0.attn.qkv.weight"
MTP_KEY = "mtp.fc_embedding.weight"
MTP_SHARED = "mtp.layers.0.mlp.shared_expert.{}.weight"


def qwen4_available() -> bool:
    try:
        from transformers import AutoConfig
        AutoConfig.from_pretrained(FIXTURE)
        return True
    except Exception:
        return False


def shipped(key: str) -> str:
    """Model key -> the key Qwen ships it under (multimodal `model.language_model.` prefix)."""
    return "model.language_model." + key[len("model."):] if key.startswith("model.") else key


def meta_model():
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM
    with init_empty_weights():
        return AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(FIXTURE))


def build_checkpoint(out) -> torch.Tensor:
    """Write the checkpoint into ``out`` and return the PLE table it holds.

    Layout: `model.language_model.` keys, packed 3D experts, the PLE table split into
    ``split_ngram_parts`` row-shards across two safetensors files, plus vision-tower and MTP
    tensors that a text-only load must ignore and a streaming bake must preserve."""
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModelForCausalLM

    out = str(out)
    shutil.copy(os.path.join(FIXTURE, "config.json"), os.path.join(out, "config.json"))
    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(out)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    sd = {k: v.detach().contiguous() for k, v in model.state_dict().items()}
    ple = sd.pop(PLE + ".weight").clone()
    sd = {shipped(k): v for k, v in sd.items()}
    sd[VISION_KEY] = torch.randn(8, 8, dtype=torch.bfloat16)
    sd[MTP_KEY] = torch.randn(8, 8, dtype=torch.bfloat16)
    # an MTP shared expert the text class never builds: a widened shared expert must widen it too
    h, f = cfg.hidden_size, cfg.shared_expert_intermediate_size
    sd[MTP_SHARED.format("gate_proj")] = torch.randn(f, h, dtype=torch.bfloat16)
    sd[MTP_SHARED.format("up_proj")] = torch.randn(f, h, dtype=torch.bfloat16)
    sd[MTP_SHARED.format("down_proj")] = torch.randn(h, f, dtype=torch.bfloat16)
    parts = torch.chunk(ple, cfg.split_ngram_parts, dim=0)
    shards = {shipped(f"{PLE}.shard_{i}.weight"): p.contiguous() for i, p in enumerate(parts)}
    # Spread the table over two files, as the real checkpoint spreads it over twelve
    keys = sorted(shards, key=lambda k: int(k.rsplit("shard_", 1)[1].split(".")[0]))
    half = len(keys) // 2
    files = {
        "model-00001-of-00002.safetensors": {**sd, **{k: shards[k] for k in keys[:half]}},
        "model-00002-of-00002.safetensors": {k: shards[k] for k in keys[half:]},
    }
    weight_map = {}
    for name, tensors in files.items():
        save_file(tensors, os.path.join(out, name), metadata={"format": "pt"})
        weight_map.update({k: name for k in tensors})
    total = sum(t.numel() * t.element_size() for f in files.values() for t in f.values())
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as fh:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, fh)
    return ple
