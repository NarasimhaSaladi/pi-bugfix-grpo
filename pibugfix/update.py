"""One GRPO update: read a step's rollouts, take one optimizer step on the LoRA, save it.

Runs as its own process so that all GPU memory is free again for the model server afterwards.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .model import load, token_logprobs
from .reward import advantages, reward

TEMPERATURE = 0.8  # must match sandbox/models.json


def select_calls(rows, calls, per_rollout, rng):
    """Return (advantage * weight, call) pairs. Every call of a rollout shares the rollout's advantage.

    Long rollouts are subsampled to save time; weight = total / kept keeps the gradient unbiased.
    """
    groups, by_run = defaultdict(list), defaultdict(list)
    for row in rows:
        groups[row["task"]].append(row)
    for call in calls:
        if call.get("tokens"):
            by_run[call["run"]].append(call)
    picked = []
    for group in groups.values():
        for row, adv in zip(group, advantages([reward(r) for r in group])):
            own = by_run[row["run"]]
            if abs(adv) < 1e-6 or not own:
                continue  # a group where every try got the same reward teaches nothing
            kept = rng.sample(own, min(per_rollout, len(own)))
            picked += [(adv * len(own) / len(kept), call) for call in kept]
    return picked


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--step-dir", type=Path, required=True)
    a.add_argument("--base", required=True)
    a.add_argument("--adapter", required=True)
    a.add_argument("--optimizer")
    a.add_argument("--lr", type=float, default=1e-4)
    a.add_argument("--calls-per-rollout", type=int, default=3)
    a.add_argument("--max-length", type=int, default=6144)
    a.add_argument("--seed", type=int, default=0)
    args = a.parse_args()

    def read(name):
        return [json.loads(line) for line in open(args.step_dir / name, encoding="utf-8")]

    rows = read("rollouts.jsonl")
    picked = select_calls(rows, read("rollouts.calls.jsonl"), args.calls_per_rollout, random.Random(args.seed))
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    batch, too_long = [], 0
    for weight, call in picked:
        prompt = tokenizer(call["prompt"], add_special_tokens=False)["input_ids"]
        if len(prompt) + len(call["tokens"]) > args.max_length:
            too_long += 1
            continue
        batch.append((weight, prompt, call["tokens"], call["logprobs"]))

    model = load(args.base, args.adapter)
    params = [p for p in model.parameters() if p.requires_grad]

    total = sum(len(tokens) for _, _, tokens, _ in batch)
    gap = 0.0
    for weight, prompt, tokens, sampled in batch:
        ids = torch.tensor(prompt + tokens, device="cuda")
        logp, raw = token_logprobs(model, ids, len(prompt), TEMPERATURE)
        # Raise the probability of tokens from better-than-average tries, lower it for worse ones.
        loss = -weight * logp.sum() / total
        loss.backward()
        gap += (raw.detach().cpu() - torch.tensor(sampled).clamp(min=-50)).abs().sum().item()
    stats = {
        "rollouts": len(rows), "solved": sum(r["passed"] for r in rows), "mean_reward": sum(map(reward, rows)) / len(rows),
        "mean_output_tokens": sum(r["output_tokens"] for r in rows) / len(rows),
        "never_edited": sum(not r["changed"] for r in rows), "calls_trained": len(batch), "tokens_trained": total,
        "calls_too_long": too_long, "sampler_trainer_logprob_gap": gap / max(1, total),
        "peak_mib": torch.cuda.max_memory_allocated() // 2**20,
    }
    # Created only now, so that its state does not compete with the backward passes for memory.
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    if args.optimizer:
        optimizer.load_state_dict(torch.load(args.optimizer, weights_only=True))
        for group in optimizer.param_groups:
            group["lr"] = args.lr
    if batch:
        stats["grad_norm"] = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        if not torch.isfinite(torch.tensor(stats["grad_norm"])):
            raise RuntimeError("gradient is not finite")
        optimizer.step()
    model.save_pretrained(args.step_dir / "adapter")
    torch.save(optimizer.state_dict(), args.step_dir / "optimizer.pt")
    (args.step_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
