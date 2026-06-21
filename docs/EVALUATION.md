# Capability Evaluation

RRT-355M was evaluated with a **standardized in-context learning (ICL) benchmark**, not chat scoring, perplexity-only reporting, or downstream fine-tuning.

## Benchmark: 22-task CORE

| Item | Detail |
|---|---|
| **Name** | CORE (centered mean across 22 tasks) |
| **Source** | Karpathy nanochat `eval_bundle.zip`; protocol from DCLM ([arXiv:2406.11794](https://arxiv.org/abs/2406.11794)) |
| **Driver** | `eval/run_core_eval.py` (primitives inlined from `nanochat/core_eval.py`, MIT) |
| **Metric** | Simple mean of **centered accuracy** per task (0 ≈ random guess, 1 = perfect) |
| **Hardware** | Single NVIDIA H100 80 GB SXM, bfloat16 |
| **Protocol** | Full evaluation splits, `--max-per-task -1`, seed **1337** |
| **Baselines** | GPT-2 124M, GPT-2 medium 355M, Pythia 410M — same driver, same bundle |

### Headline scores (same eval run)

| Model | Params | CORE |
|---|---:|---:|
| GPT-2 124M | 124 M | 0.1211 |
| GPT-2 medium | 355 M | 0.1770 |
| Pythia 410M | 405 M | 0.1895 |
| **RRT-355M** | **354 M** | **0.1558** |

RRT-355M is **0.021 below** the parameter-matched GPT-2 medium foil and **0.035 above** the GPT-2 124M floor on this harness. For a mechanism-validation release, the relevant question is whether capability **collapses** under softmax-free sparsity; it does not.

All three baselines reproduce Karpathy reference CORE values (shipped in `eval_bundle/openai-community-*.csv`) within ±0.01, validating the driver.

## Task list (22)

| Task | Category |
|---|---|
| `arc_easy`, `arc_challenge` | Multiple-choice reasoning |
| `copa`, `openbook_qa`, `commonsense_qa` | Commonsense QA |
| `hellaswag`, `hellaswag_zeroshot` | Continuation / MCQ |
| `piqa`, `winograd`, `winogrande` | Physical / linguistic reasoning |
| `boolq` | Boolean QA |
| `lambada_openai` | Last-token prediction |
| `squad`, `coqa` | Reading comprehension (generation-style scoring) |
| `jeopardy`, `bigbench_qa_wikidata` | QA / knowledge |
| `bigbench_dyck_languages`, `bigbench_operators`, `bigbench_repeat_copy_logic` | Symbolic / algorithmic |
| `bigbench_cs_algorithms` | CS algorithms |
| `bigbench_language_identification` | Language ID |
| `agi_eval_lsat_ar` | Logical reasoning |

## Task asymmetry (RRT vs GPT-2 medium)

Centered-score delta (RRT − dense foil). Positive = RRT better on that task.

**Largest gains (discrimination-style):**

| Task | Δ centered |
|---|---:|
| `arc_easy` | +0.117 |
| `agi_eval_lsat_ar` | +0.092 |
| `openbook_qa` | +0.072 |
| `arc_challenge` | +0.025 |
| `bigbench_cs_algorithms` | +0.014 |

**Largest regressions (continuation / long-tail LM):**

| Task | Δ centered |
|---|---:|
| `lambada_openai` | −0.158 |
| `coqa` | −0.132 |
| `squad` | −0.069 |
| `bigbench_qa_wikidata` | −0.054 |
| `bigbench_dyck_languages` | −0.051 |

This pattern is consistent with a sparsity mechanism that preserves strong argmax edges (useful for multiple-choice) while pruning low-probability continuation mass (important for tight last-word prediction).

## Kernel parity under eval workload

The v2 INT8 tile-skip kernel was re-run on the full 22-task CORE suite. Result: **21 of 22 tasks bit-identical** to v1; CORE delta **−0.0016**. See `results/eval/parity_v1_v2.md`.

Note: CORE prompts are mostly short-context; v2 tile-skip advantage appears at long context (T ≥ 2048), not in this eval regime.

## Three metrics (do not conflate)

1. **Structural sparsity** (~99.66% inactive edges) — measured during training forward passes.
2. **Tile skip** (34–55% coarse tiles skipped) — inference optimization with a correctness proof on this checkpoint.
3. **CORE** (0.1558) — behavioral ICL outcome vs baselines.

These are related but not interchangeable.

## What we did not evaluate

- MMLU, GSM8K, HumanEval, or other broad knowledge / math / coding suites
- Chat, instruction-following, or RLHF-style alignment benchmarks
- Perplexity-only reporting as the primary capability metric
- Multi-GPU or production serving latency
- Fine-tuned downstream task performance

## Reproduce

Full eval (requires CUDA GPU + checkpoint):

```bash
pip install -e .
python eval/run_core_eval.py \
    --model rrt:_state/ckpt.pt \
    --snapshot-dir engine \
    --seed 1337 \
    --output results/eval/results/rrt_355m.json
```

Expected CORE: **0.1558**.

Quick smoke (3 tasks, 32 examples each — not a substitute for full CORE):

```bash
python eval/smoke_core.py --model rrt:_state/ckpt.pt --snapshot-dir engine
```

Regenerate report from saved JSON:

```bash
python eval/generate_report.py
```

## Artifacts

| Path | Contents |
|---|---|
| `results/eval/eval_summary.json` | Union of all four model runs |
| `results/eval/eval_comparison.csv` | Per-task wide comparison table |
| `results/eval/eval_report.md` | Narrative capability report |
| `results/eval/results/*.json` | Raw per-model outputs |
| `results/eval/parity_v1_v2.md` | v1 ↔ v2 kernel parity under CORE |

Copied to the Hugging Face model repo under `eval/` when using `publish/hf_release/stage_hf_assets.py`.
