"""Generate figures/task_asymmetry.png from eval_comparison.csv (requires matplotlib)."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

_FOUNDATION = Path(__file__).resolve().parent.parent.parent
_CSV = _FOUNDATION / "results" / "eval" / "eval_comparison.csv"
_OUT = _FOUNDATION / "results" / "images" / "task_asymmetry.png"

# Tasks with largest |delta| centered (RRT - GPT2 medium), hand-grouped for labels
_HIGHLIGHTS = [
    ("arc_easy", "MCQ"),
    ("agi_eval_lsat_ar", "MCQ"),
    ("openbook_qa", "MCQ"),
    ("lambada_openai", "LM"),
    ("coqa", "LM"),
    ("squad", "LM"),
    ("bigbench_qa_wikidata", "LM"),
    ("arc_challenge", "MCQ"),
]


def main() -> int:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[asymmetry] matplotlib not installed; skip figure generation")
        return 0

    if not _CSV.is_file():
        print(f"[asymmetry] missing {_CSV}")
        return 1

    rows: dict[str, dict[str, float]] = {}
    with open(_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            task = row["task"]
            if task == "CORE_METRIC":
                continue
            rows[task] = row

    labels, deltas = [], []
    for task, _kind in _HIGHLIGHTS:
        if task not in rows:
            continue
        r = rows[task]
        d = float(r["rrt_355m_centered"]) - float(r["gpt2_medium_355m_centered"])
        labels.append(task.replace("_", "\n"))
        deltas.append(d)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    colors = ["#2a9d8f" if d >= 0 else "#e76f51" for d in deltas]
    ax.barh(labels, deltas, color=colors)
    ax.axvline(0, color="#333", linewidth=0.8)
    ax.set_xlabel("Centered score delta (RRT-355M − GPT-2 medium)")
    ax.set_title("Task asymmetry on 22-task CORE (selected tasks)")
    fig.tight_layout()
    _OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(_OUT, dpi=150)
    print(f"[asymmetry] wrote {_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
