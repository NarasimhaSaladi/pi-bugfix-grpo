# pi-bugfix-grpo

Reinforcement learning for a real coding agent, on a 4 GB laptop GPU.

A 1.7B model ([LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B)) works inside the
[Pi](https://www.npmjs.com/package/@earendil-works/pi-coding-agent) coding agent: it reads files, edits them and runs commands in a sandbox. Hidden tests
score the result, and GRPO updates a LoRA adapter from those scores. Training starts from the best public adapter I
found for this model and agent, [harness-hub/LFM3-1.7B-pi](https://huggingface.co/harness-hub/LFM3-1.7B-pi), and the
question is whether it can be improved on multi-bug repair.

> **Status: the pipeline works end to end, but the real training run has not happened yet.** There is no claim of
> improvement here. Results will be added whichever way they turn out.

## One update

```
4 tasks ── 8 tries each ──> 32 full Pi sessions in containers
                                   │  hidden tests grade the final file
                                   ▼
             reward per try, minus the average of its 8 tries = advantage
                                   │
                                   ▼
   raise the probability of tokens from better-than-average tries, lower the rest
                                   │
                                   ▼
        one optimizer step on the LoRA ──> export to GGUF ──> next 32 sessions
```

**Reward** ([reward.py](pibugfix/reward.py)): 0.5 × share of bugs fixed (breaking a working function cancels a fix), plus
0.5 if the whole file is correct, plus up to 0.2 for a short solution. The last part needs a solved file, so giving up
early earns nothing.

**Tasks** ([make_tasks.py](pibugfix/make_tasks.py)): each file has five functions, one to three of them with an injected
bug, and the prompt does not say where. 150 training files and 60 evaluation files are built from different functions, so
the evaluation code is never seen in training.

## Making the sampler and the trainer the same model

Policy gradients assume that the model being trained is the model that produced the tokens. Here llama.cpp samples and
PyTorch trains, so I scored the sampler's own tokens in the trainer. They disagreed by 0.31 nats per token, for two reasons:

| Finding | Fix |
|---|---|
| Transformers 5.27.1 ignores LFM3's `partial_rotary_factor: 0.5` and rotates every dimension. The error grows with length, so short tests look fine. | Zero the upper half of the frequencies, as Liquid's own code and llama.cpp do ([model.py](pibugfix/model.py)) |
| The sampler used Q4_K_M and the trainer NF4, two different roundings of the weights | Sample from Q8_0, and train on the same Q8_0 blocks ([q8.py](pibugfix/q8.py)); the four tensors I compared match the GGUF byte for byte |

The disagreement is now **0.019 nats per token** on real Pi prompts. `scripts/gap_test.py` reproduces the check, and every
training step logs it.

A separate loading bug, fixed earlier: Transformers renames `gate_proj` to `g_proj`, so 22 adapter tensors were skipped with
only a warning. The loader now maps the name and refuses to start unless every tensor matches.

## Fitting in 4 GB

A 4,096-token training step first needed 7.8 GB. It now peaks at 3.0 GB, on more precise weights than the first version:

- frozen weights stay in Q8_0 and are expanded one layer at a time, in both passes
- the loss over the 128,000-word vocabulary is computed in small checkpointed chunks
- feed-forward blocks run in checkpointed chunks, since they treat every position alone
- PyTorch 2.6's `enable_gqa` is avoided, because it falls back to attention with quadratic memory
- the optimizer state is only loaded after the backward passes
- sampling and training run in separate processes, so each gets the whole GPU

## Run it

Needs Docker, an NVIDIA GPU, [llama.cpp](https://github.com/ggml-org/llama.cpp) and [uv](https://docs.astral.sh/uv/).
The models directory must contain `LFM3-1.7B/`, `LFM3-1.7B-pi/`, `LFM3-1.7B-Q8_0.gguf` and
`LFM3-1.7B-harbor-pi-lora-F16.gguf`.

```
uv sync --extra train --extra dev --python 3.12
docker build -t pi-bugfix-sandbox:1.12.0 sandbox
uv run pytest -q
uv run python -m pibugfix.grpo --models-dir MODELS --llama-server PATH/TO/llama-server --run run1 --steps 20
```

The loop resumes after the last finished step and waits while a laptop is on battery.

## Starting point

First baseline on the 60 evaluation files, one attempt each: LFM3-1.7B solved 19 (32%) and the existing adapter 21 (35%), a
difference well within noise. In 75 of the 80 failures the model never changed the file. These runs
([baseline.jsonl](results/baseline.jsonl)) used the older Q4_K_M sampler, so they will be repeated on Q8_0 before any
comparison.

## Limitations

- The tasks are small synthetic Python files, not real repositories.
- Model calls longer than 6,144 tokens are left out of the update, which under-weights the end of long sessions.
- With 60 evaluation files, only large differences can be told apart from noise.

## License

The code is MIT. LFM3-1.7B and adapters derived from it are covered by the LFM Open License v1.0, not by this repository's
license.
