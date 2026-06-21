"""prepare_safetensors.py - convert ckpt.pt -> model.safetensors for the HF release.

Strips optimizer state, removes the `_orig_mod.` torch.compile prefix from
state-dict keys, writes config.json, copies rrt_substrate_constants.json,
and writes model weights as safetensors.

The inference engine lives on GitHub (AGPL-3.0); this bundle ships weights,
config, constants JSON, and documentation only.

CLI
---
    python publish/hf_release/prepare_safetensors.py
    python publish/hf_release/prepare_safetensors.py --hf-handle myname/rrt-355m
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

_HERE = Path(__file__).resolve().parent
_FOUNDATION = _HERE.parent.parent
if str(_FOUNDATION) not in sys.path:
    sys.path.insert(0, str(_FOUNDATION))

import torch


def strip_compile_prefix(state_dict: dict) -> dict:
    """torch.compile prefixes every key with `_orig_mod.`. Strip it so a
    plain `model.load_state_dict(...)` works downstream."""
    prefix = "_orig_mod."
    out = {}
    n_stripped = 0
    for k, v in state_dict.items():
        if k.startswith(prefix):
            out[k[len(prefix):]] = v
            n_stripped += 1
        else:
            out[k] = v
    print(f"[prepare] stripped `{prefix}` from {n_stripped} keys")
    return out


def convert_ckpt_to_safetensors(
    ckpt_path: Path,
    output_dir: Path,
    hf_handle: Optional[str] = None,
) -> dict:
    print(f"[prepare] loading {ckpt_path} (this takes a moment for the 4.3 GB file)")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_args = ckpt["model_args"]
    state = ckpt["model"]
    iter_num = int(ckpt.get("iter_num", -1))
    best_val_loss = float(ckpt.get("best_val_loss", float("nan")))

    state = strip_compile_prefix(state)

    # Cast all weights to bf16 (the production training and inference dtype).
    # This halves the released file size vs fp32.
    print(f"[prepare] casting {len(state)} tensors to bf16 ...")
    state = {k: v.to(torch.bfloat16) for k, v in state.items()}

    n_params = sum(t.numel() for t in state.values())
    n_bytes = sum(t.numel() * t.element_size() for t in state.values())
    print(f"[prepare] total params: {n_params:,}  ({n_params/1e6:.1f} M)")
    print(f"[prepare] total weight bytes: {n_bytes:,}  ({n_bytes/1e6:.1f} MB)")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Write safetensors. Single file is fine at 355M (< 1 GB).
    try:
        from safetensors.torch import save_file
    except ImportError as e:
        raise RuntimeError("pip install safetensors") from e
    safetensors_path = output_dir / "model.safetensors"
    save_file(state, str(safetensors_path), metadata={
        "format": "pt",
        "rrt_iter_num": str(iter_num),
        "rrt_best_val_loss": f"{best_val_loss:.6f}",
        "rrt_dtype": "bfloat16",
    })
    print(f"[prepare] wrote {safetensors_path}  ({safetensors_path.stat().st_size:,} bytes)")

    # config.json - the trained model shape.
    cfg = {
        "model_type": "rrt-gpt2",
        "n_layer": model_args.get("n_layer"),
        "n_head": model_args.get("n_head"),
        "n_embd": model_args.get("n_embd"),
        "block_size": model_args.get("block_size"),
        "vocab_size": model_args.get("vocab_size"),
        "engine": model_args.get("engine", "pure_rrt"),
        "eml_x_clamp": model_args.get("eml_x_clamp", 20.0),
        "rrt_mlp_n": model_args.get("rrt_mlp_n", 1.25),
        "mlp": model_args.get("mlp", "gelu"),
        "bias": model_args.get("bias", True),
        "dropout": model_args.get("dropout", 0.0),
        "_release_kind": "weights-and-constants",
        "_engine_source": "https://github.com/Tripstoph/RRT-LLM-FOUNDATION",
        "_constants_file": "rrt_substrate_constants.json",
        "_scope": "Proof-of-mechanism checkpoint; training complete; no further releases from this repository.",
        "_n_backbone": 1.25,
        "_c_max": 0.98,
    }
    (output_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"[prepare] wrote {output_dir / 'config.json'}")

    # Tokenizer pointer: nanoGPT uses the GPT-2 BPE; we reference the HF
    # canonical tokenizer instead of bundling one. The HF model card will
    # tell users to load it from openai-community/gpt2.
    (output_dir / "tokenizer_pointer.txt").write_text(
        "Tokenizer: openai-community/gpt2 (canonical GPT-2 BPE, vocab 50257).\n"
        "Load via `transformers.AutoTokenizer.from_pretrained('openai-community/gpt2')`.\n"
    )

    constants_src = _FOUNDATION / "engine" / "rrt_substrate_constants.json"
    if not constants_src.is_file():
        raise FileNotFoundError(
            f"Missing required constants file: {constants_src}"
        )
    constants_dst = output_dir / "rrt_substrate_constants.json"
    constants_dst.write_bytes(constants_src.read_bytes())
    print(f"[prepare] copied {constants_src} -> {constants_dst}")

    summary = {
        "n_params": n_params,
        "weight_bytes_bf16": n_bytes,
        "safetensors_path": str(safetensors_path),
        "constants_path": str(output_dir / "rrt_substrate_constants.json"),
        "config_path": str(output_dir / "config.json"),
        "rrt_iter_num": iter_num,
        "rrt_best_val_loss": best_val_loss,
        "hf_handle": hf_handle,
    }
    (output_dir / "_prepare_summary.json").write_text(json.dumps(summary, indent=2))
    print("[prepare] DONE")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(_FOUNDATION / "_state" / "ckpt.pt"))
    ap.add_argument("--output-dir", default=str(_FOUNDATION / "publish" / "hf_release" / "_built"))
    ap.add_argument("--hf-handle", default=None,
                    help="e.g. myname/rrt-355m - written into config.json but not used to upload")
    args = ap.parse_args()
    convert_ckpt_to_safetensors(
        ckpt_path=Path(args.ckpt),
        output_dir=Path(args.output_dir),
        hf_handle=args.hf_handle,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
