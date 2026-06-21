"""stage_hf_assets.py - copy eval artifacts and key figures into _built/ for HF upload.

Run after prepare_safetensors.py and before push_to_hf.sh:

    python publish/hf_release/stage_hf_assets.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_FOUNDATION = _HERE.parent.parent
_BUILT = _HERE / "_built"

_EVAL_FILES = [
    "results/eval/eval_summary.json",
    "results/eval/eval_comparison.csv",
    "results/eval/results/rrt_355m.json",
    "results/eval/parity_v1_v2.md",
]

_FIGURES = [
    "results/images/task_asymmetry.png",
    "results/training/sparsity_per_layer.png",
    "results/training/loss_curves.png",
    "results/images/cross_run_sparsity_scaling.png",
    "results/bench/bench_v2_real.png",
]


def _copy(src_rel: str, dst_dir: Path) -> None:
    src = _FOUNDATION / src_rel
    if not src.is_file():
        print(f"[stage] SKIP missing {src_rel}")
        return
    dst = dst_dir / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"[stage] copied {src_rel} -> {dst.relative_to(_BUILT)}")


def main() -> int:
    _BUILT.mkdir(parents=True, exist_ok=True)
    eval_dir = _BUILT / "eval"
    fig_dir = _BUILT / "figures"
    eval_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    for rel in _EVAL_FILES:
        _copy(rel, eval_dir)
    for rel in _FIGURES:
        _copy(rel, fig_dir)

    print("[stage] DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
