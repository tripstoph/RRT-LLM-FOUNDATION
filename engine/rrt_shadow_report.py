"""
RRT Shadow Report — Phase 2 anomaly-proof producer
==================================================

Runs a single forward pass of a (small, untrained or checkpointed) nanoGPT
model in ``engine='shadow'`` mode on a real ``shakespeare_char`` batch,
then renders three artefacts per attention head per layer:

* **Heatmap** of the mean dual-bath cost ``C_uv = L_uv + D_uv`` on the
  ``T x T`` causal triangle.
* **Histogram** of all valid (causal) ``C_uv`` entries, with a vertical
  reference line at ``C_MAX = 49/50``.
* **Anomaly fraction** — % of valid edges with ``C_uv >= C_MAX``,
  printed and saved to ``bench_out/shadow_summary.json``.

This is the **prove the anomaly exists** step from the brief: it shows
that standard dense softmax attention routinely forces edges across the
universal capacity limit.

Usage
-----

    python rrt_shadow_report.py                         # untrained mini-GPT
    python rrt_shadow_report.py --ckpt out/ckpt.pt      # trained checkpoint
    python rrt_shadow_report.py --batch_size 4 --device cuda

Outputs land in ``bench_out/shadow/``.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

# Local imports (this script lives inside nanoGPT-master/)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import rrt_attention  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402


def _load_batch(dataset: str, block_size: int, batch_size: int, device: str):
    """Pull one batch from ``data/<dataset>/val.bin`` if available, else random."""
    data_dir = HERE / "data" / dataset
    val_bin = data_dir / "val.bin"
    meta_pkl = data_dir / "meta.pkl"
    if not val_bin.is_file():
        print(f"[shadow] {val_bin} not found; falling back to random tokens.")
        vocab = 65
        x = torch.randint(0, vocab, (batch_size, block_size), device=device)
        return x, vocab
    data = np.memmap(val_bin, dtype=np.uint16, mode='r')
    vocab = 65
    if meta_pkl.is_file():
        with open(meta_pkl, "rb") as f:
            vocab = pickle.load(f).get("vocab_size", vocab)
    rng = np.random.default_rng(seed=1337)
    ix = rng.integers(0, len(data) - block_size - 1, size=batch_size)
    x = torch.stack([
        torch.from_numpy(data[i:i + block_size].astype(np.int64))
        for i in ix
    ]).to(device)
    return x, vocab


def _attach_attention_capture(model: GPT) -> list[list[torch.Tensor]]:
    """Hook each block to stash the post-softmax attention tensor.

    Returns a list of (initially empty) lists, one per block; each will
    be populated with one tensor of shape (B, H, T, T) per forward call.
    """
    captures: list[list[torch.Tensor]] = [[] for _ in model.transformer.h]

    def make_hook(idx: int):
        def hook(_module, inputs):
            # attn_dropout receives the post-softmax att tensor as input
            captures[idx].append(inputs[0].detach())
        return hook

    for i, block in enumerate(model.transformer.h):
        block.attn.attn_dropout.register_forward_pre_hook(make_hook(i))
    return captures


def _render_layer(
    att: torch.Tensor,
    layer_idx: int,
    out_dir: Path,
    c_max: float,
) -> dict:
    """Compute L, D, C, D_cos for one layer; render heatmap + histogram."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    A = att.to(torch.float32)
    A_strip = rrt_attention.strip_diagonal(A)
    L = rrt_attention.compute_load(A)
    _, D = rrt_attention.compute_isolation_jaccard(A_strip)
    _, D_cos = rrt_attention.compute_isolation_cosine(A_strip)
    C = L + D

    c_mask = rrt_attention.causal_mask_like(A).bool()
    C_valid = C[c_mask]
    L_valid = L[c_mask]
    D_valid = D[c_mask]
    Dcos_valid = D_cos[c_mask]

    anomaly_frac = float((C_valid >= c_max).float().mean().item())
    stats = {
        "layer": layer_idx,
        "C_mean": float(C_valid.mean().item()),
        "C_std": float(C_valid.std().item()),
        "C_max_observed": float(C_valid.max().item()),
        "L_mean": float(L_valid.mean().item()),
        "D_mean": float(D_valid.mean().item()),
        "D_cos_mean": float(Dcos_valid.mean().item()),
        "anomaly_fraction": anomaly_frac,
        "shape_BHTT": list(A.shape),
        "n_valid_edges": int(c_mask.sum().item()),
    }

    # Heatmap: mean C_uv across (B, H), shown as T x T tile.
    C_heat = C.mean(dim=(0, 1)).cpu().numpy()
    causal_2d = torch.tril(torch.ones(A.size(-1), A.size(-1))).numpy()
    C_heat = np.where(causal_2d > 0, C_heat, np.nan)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(C_heat, cmap="magma", vmin=0.0, vmax=1.2, origin="upper")
    ax.set_title(f"Layer {layer_idx}: mean $C_{{uv}}$ (B,H averaged)\n"
                 f"anomaly fraction (C>=C_max) = {anomaly_frac:.1%}")
    ax.set_xlabel("token v (key)")
    ax.set_ylabel("token u (query)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("$C_{uv}$")
    fig.tight_layout()
    fig.savefig(out_dir / f"layer_{layer_idx:02d}_heatmap.png", dpi=140)
    plt.close(fig)

    # Histogram of valid C_uv with C_max reference line.
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.hist(C_valid.cpu().numpy(), bins=80, color="#2b6cb0", alpha=0.85)
    ax.axvline(c_max, color="crimson", linestyle="--", linewidth=2,
               label=f"$C_{{max}}={c_max:.4f}$")
    ax.set_title(f"Layer {layer_idx}: $C_{{uv}}$ distribution on valid edges")
    ax.set_xlabel("$C_{uv} = L_{uv} + D_{uv}$")
    ax.set_ylabel("count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"layer_{layer_idx:02d}_hist.png", dpi=140)
    plt.close(fig)

    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=str, default=None,
                    help="Optional path to a nanoGPT checkpoint (.pt)")
    ap.add_argument("--dataset", type=str, default="shakespeare_char")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--block_size", type=int, default=128)
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--n_head", type=int, default=4)
    ap.add_argument("--n_embd", type=int, default=128)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--out", type=str, default="bench_out/shadow")
    args = ap.parse_args()

    if args.block_size > rrt_attention.MAX_BLOCK_SIZE:
        raise ValueError(
            f"block_size={args.block_size} exceeds the prototype cap of "
            f"{rrt_attention.MAX_BLOCK_SIZE} (O(T^3) memory bomb in the "
            f"Ruzicka step). Lower block_size or use the production kernel."
        )

    out_dir = HERE / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[shadow] writing artefacts to {out_dir}")

    x, vocab_size = _load_batch(args.dataset, args.block_size, args.batch_size, args.device)
    print(f"[shadow] batch shape = {tuple(x.shape)}, vocab_size = {vocab_size}")

    if args.ckpt and Path(args.ckpt).is_file():
        print(f"[shadow] loading checkpoint {args.ckpt}")
        ckpt = torch.load(args.ckpt, map_location=args.device)
        margs = ckpt["model_args"]
        margs["engine"] = "shadow"
        margs.setdefault("block_size", args.block_size)
        cfg = GPTConfig(**margs)
        model = GPT(cfg)
        state = ckpt["model"]
        for k in list(state.keys()):
            if k.startswith("_orig_mod."):
                state[k[len("_orig_mod."):]] = state.pop(k)
        model.load_state_dict(state, strict=False)
    else:
        print("[shadow] no checkpoint; building a small random-init model")
        cfg = GPTConfig(
            block_size=args.block_size,
            vocab_size=vocab_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            dropout=0.0,
            bias=False,
            engine="shadow",
        )
        model = GPT(cfg)

    model.to(args.device).eval()
    captures = _attach_attention_capture(model)

    with torch.no_grad():
        _logits, _loss = model(x, x)

    # One forward pass produced one att tensor per block.
    per_layer = []
    for i, bucket in enumerate(captures):
        if not bucket:
            print(f"[shadow] WARNING: no capture for layer {i}")
            continue
        stats = _render_layer(bucket[0], i, out_dir, c_max=rrt_attention.C_MAX)
        per_layer.append(stats)
        print(
            f"[shadow] layer {i}: "
            f"<C>={stats['C_mean']:.4f}  "
            f"max C={stats['C_max_observed']:.4f}  "
            f"anomaly frac (C>=C_max)={stats['anomaly_fraction']:.2%}"
        )

    summary = {
        "c_max": rrt_attention.C_MAX,
        "c_max_source": "rrt_discrete_graph.C_MAX (Postulate 3.8 / Remark 3.8.1)",
        "batch_shape": list(x.shape),
        "model_config": {
            "n_layer": cfg.n_layer, "n_head": cfg.n_head, "n_embd": cfg.n_embd,
            "block_size": cfg.block_size, "vocab_size": cfg.vocab_size,
            "engine": cfg.engine,
        },
        "ledger_snapshot": model.ledger.snapshot(),
        "per_layer": per_layer,
    }
    (out_dir / "shadow_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[shadow] summary -> {out_dir / 'shadow_summary.json'}")


if __name__ == "__main__":
    main()
