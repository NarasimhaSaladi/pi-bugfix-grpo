"""Write a PEFT LoRA into a llama.cpp GGUF by replacing the tensors of the existing adapter's GGUF."""
import re
import shutil

import numpy as np
from gguf import GGUFReader
from safetensors.torch import load_file

NAMES = {
    "feed_forward.w1": "ffn_gate", "feed_forward.w2": "ffn_down", "feed_forward.w3": "ffn_up",
    "conv.in_proj": "shortconv.in_proj", "conv.out_proj": "shortconv.out_proj",
    "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
    "self_attn.g_proj": "attn_gate", "self_attn.gate_proj": "attn_gate",
}


def gguf_name(key):
    layer, module, side = re.fullmatch(r"base_model\.model\.model\.layers\.(\d+)\.(.+)\.lora_([AB])\.weight", key).groups()
    return f"blk.{layer}.{NAMES[module]}.weight.lora_{side.lower()}"


def export(adapter_dir, template, out):
    shutil.copyfile(template, out)
    reader = GGUFReader(out, "r+")
    tensors = {t.name: t for t in reader.tensors}
    weights = {gguf_name(k): v for k, v in load_file(f"{adapter_dir}/adapter_model.safetensors").items()}
    if weights.keys() != tensors.keys():
        raise RuntimeError(f"tensor names differ: {sorted(weights.keys() ^ tensors.keys())[:6]}")
    for name, value in weights.items():
        target = tensors[name].data
        value = value.float().numpy().astype(np.float16)
        if value.shape != target.shape or target.dtype != np.float16:
            raise RuntimeError(f"{name}: {value.shape} does not fit {target.shape} {target.dtype}")
        target[:] = value
    reader.data.flush()
