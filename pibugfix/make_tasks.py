"""Build five-function files with 1-3 injected bugs, using only bugs that really break the hidden tests.

Run: python -m pibugfix.make_tasks
"""
import ast
import copy
import json
import random
import subprocess
import sys
from pathlib import Path

from .functions import EVAL_FUNCTIONS, FUNCTIONS

FILE_SIZE, COUNTS = 5, {"train": 150, "eval": 60}
PROMPT = ("Some functions in solution.py may have bugs: they do not do what their docstrings say. "
          "Find and fix every bug in solution.py. Keep the function names and arguments the same.")
ROOT = Path(__file__).resolve().parent.parent
SWAPS = {
    ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
    ast.Add: ast.Sub, ast.Sub: ast.Add, ast.FloorDiv: ast.Mod, ast.Mod: ast.FloorDiv, ast.And: ast.Or, ast.Or: ast.And,
}

# Runs untrusted code: prints {function: [result per input]} as JSON after a caller-supplied marker.
RUNNER = """
import json, sys
job = json.loads(sys.stdin.read())
scope, out = {}, {}
try:
    exec(compile(job["code"], "solution.py", "exec"), scope)
except BaseException:
    scope = {}
for name, inputs in job["inputs"].items():
    out[name] = []
    for args in inputs:
        try:
            value = scope[name](*args)
            json.dumps(value)
            out[name].append({"ok": value})
        except BaseException as e:
            out[name].append({"error": type(e).__name__})
print("\\n" + job["marker"] + json.dumps(out))
"""


def parse_output(stdout, marker):
    lines = [line for line in stdout.splitlines() if line.startswith(marker)]
    return json.loads(lines[-1][len(marker):]) if lines else None


def run_trusted(name, code, inputs):
    """Only for code from this repository; model-written code is graded in a container."""
    job = json.dumps({"code": code, "inputs": {name: inputs}, "marker": "@@"})
    try:
        p = subprocess.run([sys.executable, "-c", RUNNER], input=job, capture_output=True, text=True, timeout=5)
    except subprocess.TimeoutExpired:
        return None
    result = parse_output(p.stdout, "@@")
    return result and result[name]


def mutants(source):
    tree = ast.parse(source)
    count = len(list(ast.walk(tree)))
    for index in range(count):
        for variant in ("swap", "constant"):
            new = copy.deepcopy(tree)
            node = list(ast.walk(new))[index]
            if variant == "swap" and isinstance(node, ast.Compare) and type(node.ops[0]) in SWAPS:
                node.ops[0] = SWAPS[type(node.ops[0])]()
            elif variant == "swap" and isinstance(node, (ast.BinOp, ast.AugAssign, ast.BoolOp)) and type(node.op) in SWAPS:
                node.op = SWAPS[type(node.op)]()
            elif variant == "constant" and isinstance(node, ast.Constant) and type(node.value) is int:
                node.value += 1
            else:
                continue
            yield ast.unparse(new) + "\n"


def main():
    reference, expected, broken = {}, {}, {}
    for name, (source, inputs) in FUNCTIONS.items():
        reference[name] = ast.unparse(ast.parse(source)) + "\n"
        expected[name] = run_trusted(name, reference[name], inputs)
        assert expected[name] and all("ok" in r for r in expected[name]), name
        got = {code: run_trusted(name, code, inputs) for code in dict.fromkeys(mutants(source))}
        # None means the mutant hangs; equal output means it is equivalent as far as the tests can tell.
        broken[name] = [code for code, result in got.items() if result is not None and result != expected[name]]
    rng = random.Random(0)
    (ROOT / "data").mkdir(exist_ok=True)
    for split, count in COUNTS.items():
        pool = [n for n in FUNCTIONS if (n in EVAL_FUNCTIONS) == (split == "eval") and broken[n]]
        rows, seen = [], set()
        while len(rows) < count:
            names = rng.sample(pool, FILE_SIZE)
            buggy = names[:1 + len(rows) % 3]
            rng.shuffle(names)
            parts = {n: rng.choice(broken[n]) if n in buggy else reference[n] for n in names}
            code = "\n\n".join(parts[n] for n in names)
            if code in seen:
                continue
            seen.add(code)
            rows.append({
                "id": f"{split}-{len(rows):03d}", "split": split, "bugs": len(buggy), "buggy_functions": sorted(buggy),
                "prompt": PROMPT, "buggy_code": code, "reference_code": "\n\n".join(reference[n] for n in names),
                "hidden_inputs": {n: FUNCTIONS[n][1] for n in names}, "expected": {n: expected[n] for n in names},
            })
        (ROOT / "data" / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        print(split, len(rows), "tasks from", len(pool), "functions")


if __name__ == "__main__":
    main()
