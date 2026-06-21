# Claims and Evidence

Every public headline number in this release maps to a reproducible artifact. Caveats are part of the claim, not footnotes.

## Capability

| Claim | Value | Evidence | Caveat |
|---|---|---|---|
| CORE score (RRT-355M) | **0.1558** | `results/eval/results/rrt_355m.json`, `eval_summary.json` | 22-task ICL mean; not MMLU/chat |
| vs GPT-2 medium foil | **−0.021** | Same harness, same run batch | Dense softmax baseline |
| vs GPT-2 124M floor | **+0.035** | Same harness | Capability did not collapse to small-model regime |
| Task asymmetry | MCQ gains, continuation losses | `eval_comparison.csv`, §8.8 in architecture spec | Pattern, not guaranteed at other scales |
| v2 kernel under CORE | 21/22 tasks identical | `parity_v1_v2.md` | CORE is short-context dominated |

## Mechanism and training

| Claim | Value | Evidence | Caveat |
|---|---|---|---|
| Softmax-free attention trained E2E | Yes | `engine/rrt_pure_kernel.py`, training logs | Custom engine; not `transformers` GPT-2 |
| Edge-level structural sparsity | **99.66%** | `results/training/sparsity_per_layer.png` | Training-time measurement |
| Training tokens | **11.534 B** | Benchmark report, checkpoint metadata | FineWeb-Edu, 4× H100 |
| Best val loss (ckpt) | **2.8001** | `_prepare_summary.json`, iter 21000 | Final step val loss 2.8183 |
| Constants | `n=1.25`, `C_max=0.98` | `rrt_substrate_constants.json` | Required for inference loader |

## Inference correctness

| Claim | Value | Evidence | Caveat |
|---|---|---|---|
| Sparse = dense on this checkpoint | `max\|Δ\| = 0` | Architecture spec §8.1, unit tests | Checkpoint-specific proof |
| INT8 tile-skip bit-identical | Yes (forward) | `parity_v1_v2.md`, spec §8.9 | v2 pre-pass only; in-tile math = v1 |

## Systems (secondary claims — context required)

| Claim | Value | Evidence | Caveat |
|---|---|---|---|
| INT8 coarse-tile skip | 34.47% @ T=2048, 54.50% @ T=8192 | `results/bench/bench_v2_real.csv` | Layer 12, real 355M activations, H100 |
| Kernel vs PyTorch SDPA | **11.5×** @ T=2048 | Architecture spec §8.3 | Micro-benchmark; not end-to-end generation |
| Kernel vs dense Triton | **40.2% faster** @ T=8192 | Architecture spec §8.3 | Same |
| Peak attention VRAM | **5.5 GB** @ T=16384 | `results/images/vram_context_scaling.png` | **GPT-2 XL 1.5B** forward reference, RTX 3070 |
| CORE eval wall-clock (RRT) | 1566 s | `eval_summary.json` | Single H100; v2 not faster on this workload |

## Explicit non-claims

- Not SOTA on CORE or any single downstream benchmark
- Not a drop-in Hugging Face `AutoModel` replacement
- Not validated on non-Hopper GPUs in this release
- Not a commitment to larger checkpoints or continued pretraining from this repo

## Related work (one line)

Prior sparse-attention approaches typically retain softmax and often report at smaller scale or on perplexity alone. This release tests a **deterministic softmax-free gate** at ~354 M with a standardized ICL benchmark and open kernels.
