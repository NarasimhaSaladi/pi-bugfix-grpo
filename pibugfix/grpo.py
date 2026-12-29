"""The GRPO loop: rollouts with the current adapter, one update, export, repeat. Resumes after the last finished step.

  python -m pibugfix.grpo --models-dir E:/grpo-lab/models --llama-server E:/grpo-lab/llama/llama-server.exe --steps 20
"""
import argparse
import ctypes
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil

from .export import export
from .make_tasks import ROOT
from .rollout import collect, load_tasks
from .server import serve


def wait_for_mains():
    """On battery a laptop GPU is throttled and the machine may shut down mid-step, so wait between steps."""
    warned = False
    while (battery := psutil.sensors_battery()) and not battery.power_plugged:
        if not warned:
            print("On battery: waiting for mains power", flush=True)
            warned = True
        time.sleep(30)


def keep_awake():
    """Stop Windows from sleeping while this process runs. The power settings themselves are not changed."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--models-dir", type=Path, required=True)
    a.add_argument("--llama-server", required=True)
    a.add_argument("--run", default="run1")
    a.add_argument("--steps", type=int, default=20)
    a.add_argument("--tasks-per-step", type=int, default=4)
    a.add_argument("--tries", type=int, default=8)
    a.add_argument("--lr", type=float, default=1e-4)
    args = a.parse_args()
    base, start = args.models_dir / "LFM3-1.7B", args.models_dir / "LFM3-1.7B-pi"
    gguf, start_gguf = args.models_dir / "LFM3-1.7B-Q8_0.gguf", args.models_dir / "LFM3-1.7B-harbor-pi-lora-F16.gguf"
    run = ROOT / "checkpoints" / args.run
    tasks = load_tasks("train")
    adapter, adapter_gguf, optimizer = start, start_gguf, None
    for step in range(args.steps):
        folder = run / f"step{step:03d}"
        if not (folder / "ours.gguf").exists():
            wait_for_mains()
            keep_awake()
            started = time.time()
            folder.mkdir(parents=True, exist_ok=True)
            chosen = random.Random(f"{args.run}-{step}").sample(tasks, args.tasks_per_step)
            with serve(args.llama_server, str(gguf), str(start_gguf), str(adapter_gguf), folder / "server.log"):
                collect(chosen, ["ours"], args.tries, folder / "rollouts.jsonl")
            sampled = time.time()
            command = [sys.executable, "-m", "pibugfix.update", "--step-dir", str(folder), "--base", str(base),
                       "--adapter", str(adapter), "--lr", str(args.lr), "--seed", str(step)]
            subprocess.run(command + (["--optimizer", str(optimizer)] if optimizer else []), check=True, cwd=ROOT)
            export(folder / "adapter", start_gguf, folder / "partial.gguf")
            shutil.move(folder / "partial.gguf", folder / "ours.gguf")  # its presence marks the step as finished
            stats = json.loads((folder / "stats.json").read_text())
            stats.update(step=step, rollout_minutes=round((sampled - started) / 60, 1), update_minutes=round((time.time() - sampled) / 60, 1))
            with open(run / "log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(stats) + "\n")
            print("STEP", json.dumps(stats), flush=True)
            if optimizer:
                optimizer.unlink()  # 260 MB each; only the latest is needed to resume
        adapter, adapter_gguf, optimizer = folder / "adapter", folder / "ours.gguf", folder / "optimizer.pt"


if __name__ == "__main__":
    main()
