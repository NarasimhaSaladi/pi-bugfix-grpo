"""Load LFM3 on the sampler's Q8_0 weights with a trainable LoRA, and compute token log-probabilities within a 4 GB budget."""
import torch
from peft import PeftConfig, PeftModel
from peft.tuners.lora import LoraLayer
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM
from transformers.integrations import sdpa_attention

from .q8 import quantize_model

# PyTorch 2.6 only supports enable_gqa in its fallback attention, whose memory grows with length squared.
# Without it, keys and values are repeated first: same result, efficient kernel.
assert hasattr(sdpa_attention, "use_gqa_in_sdpa")
sdpa_attention.use_gqa_in_sdpa = lambda *args, **kwargs: False


def fix_partial_rotary(model):
    """Leave the upper part of each attention head unrotated, as LFM3's config asks.

    Transformers 5.27.1 ignores partial_rotary_factor for LFM3 and rotates everything. Liquid's own code and llama.cpp
    honour it, so without this the trainer scores long prompts with a different model than the one that sampled them.
    """
    rotary = next(m for m in model.modules() if type(m).__name__ == "Lfm3RotaryEmbedding")
    for layer_type in rotary.layer_types:
        inv_freq = getattr(rotary, f"{layer_type}_inv_freq")
        factor = model.config.rope_parameters[layer_type].get("partial_rotary_factor", 1.0)
        inv_freq[int(len(inv_freq) * factor):] = 0


def chunk_feed_forward(model, chunk=512):
    """The feed-forward block treats every position alone, so run it in checkpointed pieces to cap its memory."""
    def wrap(forward):
        def chunked(x):
            if not torch.is_grad_enabled():
                return forward(x)
            return torch.cat([checkpoint(forward, part, use_reentrant=False) for part in x.split(chunk, dim=1)], dim=1)
        return chunked

    for name, module in model.named_modules():
        if name.endswith(".feed_forward"):
            module.forward = wrap(module.forward)


def load(base, adapter):
    # Hub kernels are optional speedups, and one of them needs triton.
    model = AutoModelForCausalLM.from_pretrained(base, device_map="cpu", dtype=torch.bfloat16, use_kernels=False)
    quantize_model(model, "cuda")
    fix_partial_rotary(model)
    model.requires_grad_(False)
    model.gradient_checkpointing_enable({"use_reentrant": False})
    model.enable_input_require_grads()
    config = PeftConfig.from_pretrained(adapter)
    # Transformers names this layer g_proj, the adapter says gate_proj; without this it is silently not loaded.
    config.target_modules = set(config.target_modules) | {"g_proj"}
    config.inference_mode = False
    model = PeftModel.from_pretrained(model, adapter, config=config, is_trainable=True)
    check_adapter(model, adapter)
    for module in model.modules():
        if isinstance(module, LoraLayer):
            # LoRA weights train in fp32, but fp32 outputs would double the memory of everything after them.
            module.register_forward_hook(lambda module, inputs, output: output.to(torch.bfloat16))
    chunk_feed_forward(model)
    model.train()
    return model


def check_adapter(model, adapter):
    """Fail unless every tensor in the adapter file is in the model with the same values."""
    saved = {k.replace(".gate_proj.", ".g_proj."): v for k, v in load_file(f"{adapter}/adapter_model.safetensors").items()}
    loaded = {k.replace(".default.", "."): p for k, p in model.named_parameters() if "lora_" in k}
    if saved.keys() != loaded.keys():
        raise RuntimeError(f"adapter mismatch: {sorted(saved.keys() ^ loaded.keys())[:4]}")
    for k, v in saved.items():
        if not torch.equal(v.to(loaded[k].dtype), loaded[k].detach().cpu()):
            raise RuntimeError(f"adapter values differ: {k}")


def token_logprobs(model, ids, start, temperature, chunk=64):
    """Log-probabilities of ids[start:] at the sampling temperature and at temperature 1. ids is 1-D.

    The vocabulary has 128,000 entries, so scores are computed in checkpointed chunks instead of all at once.
    """
    causal = model.get_base_model()
    hidden = causal.model(input_ids=ids[None], use_cache=False).last_hidden_state[0, start - 1:-1]

    def score(h, target):
        logits = causal.lm_head(h).float()
        with torch.no_grad():
            raw = -torch.nn.functional.cross_entropy(logits, target, reduction="none")
        return -torch.nn.functional.cross_entropy(logits / temperature, target, reduction="none"), raw

    parts = [checkpoint(score, h, t, use_reentrant=False) for h, t in zip(hidden.split(chunk), ids[start:].split(chunk))]
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
