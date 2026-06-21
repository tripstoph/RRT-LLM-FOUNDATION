# RRT-355M Benchmark Report — Softmax-Free Attention at GPT-2 Medium Scale

> Document prepared with AI assistance; numerical claims and benchmarks verified by the author.

This report documents a completed proof-of-mechanism run: a softmax-free attention block, implemented as a fused Triton kernel for Hopper (sm_90), trained from scratch inside a GPT-2 Medium (~354 M parameter) transformer on 11.534 B tokens of FineWeb-Edu across 4 × H100 SXM NVLink. At the end of training the model exhibits **99.66 % structural edge-level sparsity**. Validation loss at smaller scales (parameter-matched smoke runs) tracked the dense softmax baseline where that comparison was performed. Two fixed constants (`n_{\text{backbone}} = 1.25`, `C_{\max} = 0.98`) are loaded at initialization from `engine/rrt_substrate_constants.json` (see architecture specification, § 6).

The structural sparsity converts to wall-clock acceleration via an INT8 strict-error admissibility pre-pass on H100 Tensor Cores: **34.47 %** coarse-tile skip at $T = 2\,048$, **54.50 %** at $T = 8\,192$, with `max|sparse − dense| = 0` on the production checkpoint.

- **$O(N)$ peak attention memory** — GPT-2 XL 1.5B forward at 16 384 tokens: **5.5 GB VRAM** on an 8 GB RTX 3070.
- **H100 wall-clock** — v2 vs PyTorch SDPA at $T = 2\,048$: **11.5× faster**; vs dense Triton at $T = 8\,192$: **40.2 % faster**.

![attention memory vs context length](images/vram_context_scaling.png)

*Figure 1 — VRAM scaling versus context length.*

![v2 INT8 kernel latency on H100](bench/bench_v2_real.png)

*Figure 2 — v2 micro-benchmark on real 355M activations (layer 12). INT8 skip: **34.47 %** at $T = 2\,048$, **54.50 %** at $T = 8\,192$.*

---

## Architectural Mechanics

The RRT operator replaces softmax with an **L^n fidelity gate** and a **log-distance penalty** from token indices. Positional embeddings are absent from the forward path; chronology is computed inside the kernel as $\ln(\max(i - j,\,1))$.

An **INT8 strict-error admissibility pre-pass** skips `256 × 256` coarse tiles provably containing no active edges. Algorithm details: [`docs/RRT_architecture-specs.md`](../docs/RRT_architecture-specs.md). Engine source: [`engine/`](../engine/).

---

## 355 M Production Run

| Setting | Value |
|---|---|
| Hardware | 4 × H100 SXM NVLink |
| Dataset | FineWeb-Edu |
| Context | 2048 tokens |
| Training tokens | **11.534 B** |
| Iterations | 22 000 |

### Final readout (step 22 000)

| Metric | Value |
|---|---|
| Val loss | **2.8183** |
| Edge-level sparsity | **99.66 %** |
| Per-layer sparsity | 99.41 % → 99.80 % |
| MFU | 58.77 % |

![355M loss curves](training/loss_curves.png)

*Figure 3 — Training and validation loss (22 000 iterations).*

![355M sparsity per layer](training/sparsity_per_layer.png)

*Figure 4 — Per-layer sparsity at step 22 000.*

![355M tile-skip timeline](training/block_skip_timeline.png)

*Figure 5 — Coarse-tile skip ratio across training (softmax-free timeline).* The skip pattern stabilises early and remains steady for the full cosine schedule — structural sparsity (Figure 4) and operational tile skip (Figure 5) are both steady-state properties.

---

## Cross-Scale Validation

| Stage | Params | Val loss | Sparsity |
|---|---:|---:|---:|
| Local smoke | 10.65 M | 2.541 | 91.04 % |
| H100 headline | 10.65 M | 1.486 | 98.13 % |
| **355M production** | **355 M** | **2.818** | **99.66 %** |

![cross-run sparsity scaling](images/cross_run_sparsity_scaling.png)

*Figure 6 — Sparsity versus model scale.*

![cross-run inactive edges per forward](images/cross_run_inactive_edges.png)

*Figure 7 — Inactive attention edges per forward pass.*

---

## 22-Task CORE Evaluation

| Model | Params | CORE |
|---|---:|---:|
| GPT-2 124M | 124 M | 0.1211 |
| GPT-2 medium | 355 M | 0.1770 |
| Pythia 410M | 405 M | 0.1895 |
| **RRT-355M** | **354 M** | **0.1558** |

RRT-355M scores **0.021** below the GPT-2 medium foil (same eval harness) and **0.035** above the GPT-2 124M floor — a measurable capability tradeoff relative to dense softmax at matched scale, not a collapse into the small-model regime.

v2 INT8 kernel: **21 of 22 tasks bit-identical** to v1; CORE delta **−0.0016**.

Raw outputs: `eval/results/*.json`, summary in `eval/eval_summary.json`.

Full evaluation write-up: [`docs/EVALUATION.md`](../docs/EVALUATION.md). Claims ↔ evidence: [`docs/CLAIMS.md`](../docs/CLAIMS.md).

---

## Reproduce

```bash
pip install -e .
python eval/run_core_eval.py --model rrt:_state/ckpt.pt --snapshot-dir engine --seed 1337
```

Expected CORE: **0.1558**. Weights from Hugging Face (`model.safetensors`, `config.json`, `rrt_substrate_constants.json`).

---

## Bundled Artifacts

| Path | Contents |
|---|---|
| `images/` | Cross-run scaling charts |
| `training/` | Loss, sparsity, tile-skip timeline (Figures 3–5) |
| `bench/` | H100 v2 micro-benchmark (Figure 2) |
| `eval/` | CORE JSON, CSV, parity reports |

---

## Scope

RRT-355M validates the attention mechanism in isolation. Broader pipeline work is explored separately under **Relational Autopoietic Substrate (RAS)**; no timeline or additional model releases are committed from this repository.
