"""Run Pi on tasks inside containers and grade the result.

Needs llama-server on localhost:8090 and Docker. Example:
  python -m pibugfix.rollout --model base --split eval --limit 20 --attempts 2 --out results/base.jsonl
"""
import argparse
import io
import json
import subprocess
import tarfile
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .make_tasks import ROOT, RUNNER, parse_output

IMAGE = "pi-bugfix-sandbox:1.12.0"
LIMITS = ["--memory", "512m", "--cpus", "1", "--pids-limit", "128", "--cap-drop", "ALL", "--security-opt", "no-new-privileges"]


def docker(*args, **kw):
    return subprocess.run(["docker", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)


def must(result):
    if result.returncode:
        raise RuntimeError(result.stderr)
    return result


def start_proxy():
    docker("rm", "-f", "pi-proxy")
    if docker("network", "inspect", "pi-net").returncode:
        must(docker("network", "create", "--internal", "pi-net"))
    must(docker("create", "--name", "pi-proxy", "--network", "bridge", IMAGE, "python", "/tmp/proxy.py"))
    must(docker("cp", str(ROOT / "sandbox" / "proxy.py"), "pi-proxy:/tmp/proxy.py"))
    must(docker("network", "connect", "--alias", "proxy", "pi-net", "pi-proxy"))
    must(docker("start", "pi-proxy"))


def copy_in(container, name, text):
    """docker cp makes files root-owned, which the agent could not edit, so set the owner through a tar header."""
    data, buffer = text.encode(), io.BytesIO()
    info = tarfile.TarInfo(name)
    info.size, info.mode, info.uid, info.gid = len(data), 0o644, 1000, 1000
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        tar.addfile(info, io.BytesIO(data))
    subprocess.run(["docker", "cp", "-a", "-", f"{container}:/work"], input=buffer.getvalue(), capture_output=True, check=True)


def grade(task, code):
    """Return {function: correct}. The task is solved only if every function is correct."""
    marker = uuid.uuid4().hex
    wrong = dict.fromkeys(task["expected"], False)
    job = json.dumps({"code": code, "inputs": task["hidden_inputs"], "marker": marker})
    name = "grade-" + marker[:12]
    try:
        p = docker("run", "--rm", "-i", "--name", name, "--network", "none", *LIMITS, IMAGE, "timeout", "10", "python", "-c", RUNNER,
                   input=job, timeout=60)
    except subprocess.TimeoutExpired:
        docker("rm", "-f", name)
        return wrong
    if p.returncode == 125:
        raise RuntimeError(p.stderr)
    try:
        got = parse_output(p.stdout, marker) or {}
    except ValueError:
        return wrong
    return {f: got.get(f) == want for f, want in task["expected"].items()}


def rollout(task, model, attempt, timeout=400):
    run = f"{model}-{task['id']}-{attempt}-{uuid.uuid4().hex[:6]}"
    started = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "solution.py"
        must(docker("create", "--name", run, "--network", "pi-net", *LIMITS, "-e", f"RUN_ID={run}", "-e", "PI_OFFLINE=1", IMAGE,
                    "sh", "-c", 'test -w solution.py || exit 97; exec "$@"', "sh", "timeout", str(timeout), "pi", "--mode", "json", "--no-session", "--no-mcp", "--no-approve",
                    "--provider", "local", "--model", f"local/{model}", "-p", task["prompt"]))
        try:
            copy_in(run, "solution.py", task["buggy_code"])
            p = docker("start", "-a", run, timeout=timeout + 60)
            if p.returncode == 97:
                raise RuntimeError("solution.py is not writable by the agent")
            must(docker("cp", f"{run}:/work/solution.py", str(path)))
            code = path.read_text(encoding="utf-8", errors="replace")
        finally:
            docker("rm", "-f", run)
    correct = grade(task, code)
    tokens = calls = tools = 0
    error = None
    for line in p.stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        message = event.get("message") or {}
        if event.get("type") == "message_end" and message.get("role") == "assistant":
            calls += 1
            tokens += message.get("usage", {}).get("output", 0)
            tools += sum(c.get("type") == "toolCall" for c in message.get("content", []))
            error = message.get("errorMessage")
    return {
        "run": run, "task": task["id"], "bugs": task["bugs"], "model": model, "attempt": attempt,
        "passed": all(correct.values()), "fixed": sum(correct[f] for f in task["buggy_functions"]),
        "broken": sum(not ok for f, ok in correct.items() if f not in task["buggy_functions"]), "changed": code != task["buggy_code"], "model_calls": calls, "tool_calls": tools,
        "output_tokens": tokens, "seconds": round(time.time() - started, 1), "exit": p.returncode, "error": error,
        "stderr": p.stderr[-300:], "final_code": code,
    }


def collect(tasks, models, attempts, out, workers=4):
    """Run every task, write one row per rollout to out and the model calls to out with suffix .calls.jsonl."""
    out.parent.mkdir(parents=True, exist_ok=True)
    start_proxy()
    rows = []
    try:
        with open(out, "w", encoding="utf-8") as f:
            for model in models:
                with ThreadPoolExecutor(workers) as pool:
                    for row in pool.map(lambda job: rollout(job[0], model, job[1]), [(t, k) for t in tasks for k in range(attempts)]):
                        rows.append(row)
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                        print({k: row[k] for k in ("task", "model", "bugs", "fixed", "broken", "passed", "model_calls", "output_tokens", "seconds", "exit", "error")}, flush=True)
    finally:
        docker("cp", "pi-proxy:/tmp/calls.jsonl", str(out.with_suffix(".calls.jsonl")))
        docker("rm", "-f", "pi-proxy")
    return rows


def load_tasks(split):
    return [json.loads(line) for line in open(ROOT / "data" / f"{split}.jsonl", encoding="utf-8")]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", nargs="+", default=["base"], choices=["base", "adapter", "ours"])
    a.add_argument("--split", default="eval")
    a.add_argument("--limit", type=int, default=60)
    a.add_argument("--attempts", type=int, default=1)
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--out", required=True)
    args = a.parse_args()
    rows = collect(load_tasks(args.split)[:args.limit], args.model, args.attempts, ROOT / args.out, args.workers)
    for model in args.model:
        r = [x for x in rows if x["model"] == model]
        solved = [x for x in r if x["passed"]]
        print(f"{model} by bug count:", {n: f"{sum(x['passed'] for x in r if x['bugs'] == n)}/{sum(x['bugs'] == n for x in r)}" for n in (1, 2, 3)})
        print(f"{model}: solved {len(solved)}/{len(r)}, output tokens per solved attempt "
              f"{sum(x['output_tokens'] for x in solved) / max(1, len(solved)):.0f}")


if __name__ == "__main__":
    main()
