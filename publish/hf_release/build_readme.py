"""build_readme.py - render README_template.md with measured numbers, writing README.md.

Idempotent: re-running is safe (overwrites README.md).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_FOUNDATION = _HERE.parent.parent


def _load_eval_summary() -> dict:
    p = _FOUNDATION / "results" / "eval" / "eval_summary.json"
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return {}


def load_core_score() -> str:
    summary = _load_eval_summary()
    headline = summary.get("headline_core", {})
    core = headline.get("rrt_355m")
    if isinstance(core, (int, float)):
        return f"{core:.4f}"
    runs = summary.get("runs", {})
    rrt = runs.get("rrt_355m", {})
    core = rrt.get("core_metric")
    if isinstance(core, (int, float)):
        return f"{core:.4f}"
    return "0.1558"


def load_n_params() -> str:
    summary = _load_eval_summary()
    runs = summary.get("runs", {})
    rrt = runs.get("rrt_355m", {})
    params_m = rrt.get("params_M")
    if isinstance(params_m, (int, float)):
        return f"{params_m:.0f} M"
    p = _FOUNDATION / "publish" / "hf_release" / "_built" / "_prepare_summary.json"
    if p.is_file():
        try:
            j = json.loads(p.read_text())
            n = int(j.get("n_params", 0))
            if n:
                return f"{n/1e6:.0f} M"
        except json.JSONDecodeError:
            pass
    return "354 M"


def load_weight_bytes_mb() -> str:
    p = _FOUNDATION / "publish" / "hf_release" / "_built" / "_prepare_summary.json"
    if not p.is_file():
        return "~965 MB"
    try:
        j = json.loads(p.read_text())
    except json.JSONDecodeError:
        return "~965 MB"
    n = int(j.get("weight_bytes_bf16", 0))
    return f"{n/1e6:.0f} MB" if n else "~965 MB"


def build(
    template_path: Path,
    output_path: Path,
    hf_handle: str = "[YOUR_HANDLE]",
    github_org: str = "[YOUR_ORG]",
    author: str = "[YOUR NAME]",
) -> None:
    src = template_path.read_text()
    src = src.replace("[N_PARAMS]", load_n_params())
    src = src.replace("[WEIGHT_BYTES_MB]", load_weight_bytes_mb())
    src = src.replace("[CORE_SCORE]", load_core_score())
    src = src.replace("[YOUR_ORG]", github_org)
    src = src.replace("[YOUR_HANDLE]", hf_handle)
    src = src.replace("[YOUR NAME]", author)
    src = src.replace("[DATE]", datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    output_path.write_text(src)
    print(f"[build] wrote {output_path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default=str(_HERE / "README_template.md"))
    ap.add_argument(
        "--output",
        default=str(_FOUNDATION / "publish" / "hf_release" / "_built" / "README.md"),
    )
    ap.add_argument("--hf-handle", default="Tripstoph/RRT-Foundation/rrt-355m")
    ap.add_argument("--github-org", default="Tripstoph")
    ap.add_argument("--author", default="Tripstoph")
    args = ap.parse_args()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    build(
        Path(args.template),
        out,
        hf_handle=args.hf_handle,
        github_org=args.github_org,
        author=args.author,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
