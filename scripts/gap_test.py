"""Check that the trainer and the sampler are the same model: score llama-server's own tokens in PyTorch.

  python -m scripts.gap_test --models-dir E:/grpo-lab/models --llama-server E:/grpo-lab/llama/llama-server.exe \
      --calls checkpoints/trial/step000/rollouts.calls.jsonl
"""
import argparse
import json
import random
import urllib.request
from pathlib import Path

import torch
from transformers import AutoTokenizer

from pibugfix.model import load, token_logprobs
from pibugfix.server import serve

a = argparse.ArgumentParser()
a.add_argument("--models-dir", type=Path, required=True)
a.add_argument("--llama-server", required=True)
a.add_argument("--calls", required=True, help="a rollouts.calls.jsonl file to take real prompts from")
a.add_argument("--prompts", type=int, default=10)
args = a.parse_args()
base, adapter = args.models_dir / "LFM3-1.7B", args.models_dir / "LFM3-1.7B-pi"
adapter_gguf = str(args.models_dir / "LFM3-1.7B-harbor-pi-lora-F16.gguf")

tokenizer = AutoTokenizer.from_pretrained(base)
calls = [json.loads(line) for line in open(args.calls, encoding="utf-8")]
prompts = [tokenizer(c["prompt"], add_special_tokens=False)["input_ids"] for c in calls if c.get("tokens")]
prompts = random.Random(0).sample([p for p in prompts if len(p) < 4800], args.prompts)
sampled = []
with serve(args.llama_server, str(args.models_dir / "LFM3-1.7B-Q8_0.gguf"), adapter_gguf, adapter_gguf, "gap_server.log"):
    for seed, prompt in enumerate(prompts):
        body = {"prompt": prompt, "n_predict": 250, "temperature": 0.8, "seed": seed, "n_probs": 1, "cache_prompt": False,
                "lora": [{"id": 0, "scale": 1.0}, {"id": 1, "scale": 0.0}]}
        request = urllib.request.Request("http://127.0.0.1:8090/completion", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        tokens = json.load(urllib.request.urlopen(request, timeout=300))["completion_probabilities"]
        sampled.append((prompt, [t["id"] for t in tokens], torch.tensor([t["logprob"] for t in tokens]).clamp(min=-50)))

model, gaps = load(str(base), str(adapter)), []
with torch.no_grad():
    for prompt, tokens, logprobs in sampled:
        ids = torch.tensor(prompt + tokens, device="cuda")
        gaps.append(token_logprobs(model, ids, len(prompt), 0.8)[1].cpu() - logprobs)
gap = torch.cat(gaps)
print(f"{len(gap)} tokens: mean |gap| {gap.abs().mean():.4f}, signed {gap.mean():+.4f}, 95th percentile {gap.abs().quantile(0.95):.3f}")
