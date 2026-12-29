import random

import pytest

from pibugfix.make_tasks import run_trusted
from pibugfix.reward import advantages, reward
from pibugfix.rollout import load_tasks


def row(bugs=2, fixed=0, broken=0, tokens=4000, task="t", run="r"):
    return {"bugs": bugs, "fixed": fixed, "broken": broken, "passed": fixed == bugs and not broken,
            "output_tokens": tokens, "task": task, "run": run}


def test_giving_up_quickly_earns_nothing():
    assert reward(row(fixed=0, tokens=1)) == 0


def test_a_short_partial_fix_never_beats_a_long_full_fix():
    assert reward(row(fixed=1, tokens=1)) < reward(row(fixed=2, tokens=100_000))


def test_breaking_a_working_function_cancels_a_fix():
    assert reward(row(fixed=1, broken=1)) == 0


def test_shorter_solution_wins_between_two_solutions():
    assert reward(row(fixed=2, tokens=1000)) > reward(row(fixed=2, tokens=3000))


def test_advantages_sum_to_zero_and_identical_rewards_give_none():
    assert sum(advantages([1.0, 0.0, 0.5])) == pytest.approx(0)
    assert advantages([0.7, 0.7]) == [0, 0]


def test_subsampled_calls_keep_the_rollout_weight():
    select_calls = pytest.importorskip("pibugfix.update").select_calls
    rows = [row(fixed=2, run="good"), row(fixed=0, run="bad")]
    calls = [{"run": "good", "tokens": [1]}] * 8 + [{"run": "bad", "tokens": [1]}] * 2
    picked = select_calls(rows, calls, 3, random.Random(0))
    good = [w for w, c in picked if c["run"] == "good"]
    assert len(good) == 3
    assert sum(good) == pytest.approx(8 * advantages([reward(r) for r in rows])[0])


def test_train_and_eval_share_no_functions():
    names = {s: {f for t in load_tasks(s) for f in t["expected"]} for s in ("train", "eval")}
    assert not names["train"] & names["eval"]


def test_every_injected_bug_is_detectable():
    for task in load_tasks("eval")[:10]:
        for f, want in task["expected"].items():
            same = run_trusted(f, task["buggy_code"], task["hidden_inputs"][f]) == want
            assert same == (f not in task["buggy_functions"])


def test_q8_layer_matches_its_rounded_weight_and_passes_gradient():
    torch = pytest.importorskip("torch")
    from pibugfix.q8 import Q8Linear, dequantize, quantize
    linear = torch.nn.Linear(64, 8, bias=False)
    blocks, scale = quantize(linear.weight.data)
    weight = dequantize(blocks, scale)
    assert (weight.float() - linear.weight.data).abs().max() <= scale.max().float()  # off by at most one rounding step
    x = torch.randn(3, 64, dtype=torch.bfloat16, requires_grad=True)
    out = Q8Linear(linear, "cpu")(x)
    assert torch.equal(out, torch.nn.functional.linear(x, weight))
    out.sum().backward()
    assert torch.equal(x.grad, torch.ones(3, 8, dtype=torch.bfloat16) @ weight)


def test_only_part_of_each_full_attention_head_is_rotated():
    pytest.importorskip("peft")
    from transformers import Lfm3Config, Lfm3ForCausalLM
    from pibugfix.model import fix_partial_rotary
    rope = {"full_attention": {"rope_type": "default", "rope_theta": 1e6, "partial_rotary_factor": 0.5},
            "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}}
    model = Lfm3ForCausalLM(Lfm3Config(vocab_size=64, pad_token_id=0, bos_token_id=1, eos_token_id=2,
                                       hidden_size=64, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                       num_key_value_heads=2, layer_types=["full_attention", "sliding_attention"], rope_parameters=rope))
    fix_partial_rotary(model)
    full = model.model.rotary_emb.full_attention_inv_freq
    assert (full[: len(full) // 2] > 0).all() and (full[len(full) // 2:] == 0).all()
    assert (model.model.rotary_emb.sliding_attention_inv_freq > 0).all()
