#!/usr/bin/env python
"""Quick CORE smoke test — 3 tasks, capped examples per task.

Not a substitute for full CORE (0.1558). Use to verify the eval stack loads
and runs on your GPU in a few minutes.

    python eval/smoke_core.py --model rrt:_state/ckpt.pt --snapshot-dir engine
    python eval/smoke_core.py --model hf:openai-community/gpt2-medium
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_FOUNDATION = Path(__file__).resolve().parent.parent
_DEFAULT_TASKS = "arc_easy,copa,lambada_openai"


def main() -> int:
    ap = argparse.ArgumentParser(description="CORE smoke test (3 tasks, capped N)")
    ap.add_argument("--model", required=True, help="hf:<path> or rrt:<ckpt>")
    ap.add_argument("--snapshot-dir", default=None)
    ap.add_argument("--eval-bundle-dir", default=str(_FOUNDATION / "eval_bundle"))
    ap.add_argument("--max-per-task", type=int, default=32)
    ap.add_argument("--tasks", default=_DEFAULT_TASKS)
    ap.add_argument("--output", default=str(_FOUNDATION / "results" / "eval" / "results" / "smoke_core.json"))
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    driver = _FOUNDATION / "eval" / "run_core_eval.py"
    cmd = [
        sys.executable,
        str(driver),
        "--model",
        args.model,
        "--eval-bundle-dir",
        args.eval_bundle_dir,
        "--output",
        args.output,
        "--max-per-task",
        str(args.max_per_task),
        "--task-filter",
        args.tasks,
        "--seed",
        str(args.seed),
    ]
    if args.snapshot_dir:
        cmd.extend(["--snapshot-dir", args.snapshot_dir])

    print("[smoke] Running:", " ".join(cmd), flush=True)
    print("[smoke] This is NOT full CORE. Expect different aggregate score.", flush=True)
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
