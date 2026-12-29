"""Measure whether one LoRA training step fits on this GPU at several sequence lengths."""
import argparse
import time

import torch

from pibugfix.model import load, token_logprobs

a = argparse.ArgumentParser()
a.add_argument("--base", required=True)
a.add_argument("--adapter", required=True)
a.add_argument("--lengths", type=int, nargs="+", default=[1024, 2048, 4096, 6144, 8192])
args = a.parse_args()

model = load(args.base, args.adapter)
params = [p for p in model.parameters() if p.requires_grad]
print(f"trainable {sum(p.numel() for p in params) / 1e6:.1f}M, loaded {torch.cuda.memory_allocated() / 2**20:.0f} MiB,",
      "attention", model.config._attn_implementation, flush=True)
for length in args.lengths:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    try:
        ids = torch.randint(100, 60000, (length,), device="cuda")
        (-token_logprobs(model, ids, max(1, length - 4096), 0.8)[0].mean()).backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0)
        model.zero_grad(set_to_none=False)  # the optimizer is only created after all backward passes
        torch.cuda.synchronize()
        print(f"length {length}: ok, peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, "
              f"{time.time() - started:.1f} s, grad norm {grad:.3f}", flush=True)
    except torch.cuda.OutOfMemoryError:
        print(f"length {length}: OUT OF MEMORY", flush=True)
        break
