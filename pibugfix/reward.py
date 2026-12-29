"""Reward and GRPO advantages. No model code here, so it is easy to read and test."""
TOKEN_BUDGET = 8192


def reward(row):
    """Half for the share of bugs fixed, half for solving the whole file, plus up to 0.2 for a short solution.

    Breaking a working function cancels a fix. The token bonus needs a solved file, so giving up early earns nothing.
    """
    partial = max(0, row["fixed"] - row["broken"]) / row["bugs"]
    solved = float(row["passed"])
    saving = max(0.0, 1 - row["output_tokens"] / TOKEN_BUDGET)
    return 0.5 * partial + 0.5 * solved + 0.2 * solved * saving


def advantages(rewards):
    """Compare each try with its group's average. No division by the standard deviation: when every try passes,
    that would blow tiny token differences up to full-size updates."""
    mean = sum(rewards) / len(rewards)
    return [r - mean for r in rewards]
