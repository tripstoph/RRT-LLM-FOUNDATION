# RRT-355M Capability Evaluation: Standardized CORE Benchmark

**Generated:** 2026-06-09T22:14:43.622408+00:00
**Benchmark:** 22-task CORE (DCLM paper, arXiv:2406.11794), aggregated centered accuracy
**Hardware:** NVIDIA H100 80GB SXM (RunPod), bfloat16 single-GPU eval
**Bundle:** Karpathy nanochat `eval_bundle.zip` (full splits, no `--max-per-task` cap)

## Headline

### Capability Mildly Attenuated Relative to Dense Foil

The RRT-355M model achieves a CORE metric of **0.1558**, approximately **0.029** below the GPT-2 medium 355M reference baseline of **0.1849**. The model remains comfortably above the GPT-2 124M floor (**0.1139**), confirming that the 99.66% RRT sparsity does not collapse the model into the small-model regime, but it does introduce a measurable capability tax relative to the densely-attended foil. The asymmetry concentrates on long-tail language-modeling continuation tasks (see § 8.8 in the architecture spec); discrimination-style tasks are largely preserved at parameter parity.

## Comparative CORE Scores

| Run | Params | Dtype | Wall-clock | Notes |
|---|---:|---|---:|---|
| GPT-2 124M | 124.4M | bfloat16 | 891.2s |  |
| GPT-2 medium 355M | 354.8M | bfloat16 | 1346.2s |  |
| Pythia 410M | 405.3M | bfloat16 | 1300.9s |  |
| **RRT-355M** | 353.6M | bfloat16 | 1566.2s | iter=21000, bound=checkpoint default |

## Per-Task Breakdown

Cells report `accuracy (centered)`.  Centered score normalizes against task's
random-guess baseline so 0.0 ≈ random and 1.0 = perfect; CORE is the simple mean
across all 22 tasks.

| Task | GPT-2 124M | GPT-2 medium 355M | Pythia 410M | **RRT-355M** |
|---|---:|---:|---:|---:|
| `hellaswag_zeroshot` | 0.309 (+0.079) | 0.394 (+0.192) | 0.398 (+0.197) | 0.369 (+0.159) |
| `jeopardy` | 0.002 (+0.002) | 0.039 (+0.039) | 0.039 (+0.039) | 0.013 (+0.013) |
| `bigbench_qa_wikidata` | 0.283 (+0.283) | 0.421 (+0.421) | 0.509 (+0.509) | 0.367 (+0.367) |
| `arc_easy` | 0.415 (+0.220) | 0.485 (+0.314) | 0.527 (+0.370) | 0.573 (+0.431) |
| `arc_challenge` | 0.218 (-0.042) | 0.270 (+0.026) | 0.248 (-0.002) | 0.288 (+0.051) |
| `copa` | 0.630 (+0.260) | 0.640 (+0.280) | 0.640 (+0.280) | 0.640 (+0.280) |
| `commonsense_qa` | 0.233 (+0.041) | 0.214 (+0.017) | 0.241 (+0.051) | 0.201 (+0.002) |
| `piqa` | 0.629 (+0.258) | 0.659 (+0.319) | 0.686 (+0.371) | 0.655 (+0.310) |
| `openbook_qa` | 0.264 (+0.019) | 0.306 (+0.075) | 0.306 (+0.075) | 0.360 (+0.147) |
| `lambada_openai` | 0.321 (+0.321) | 0.421 (+0.421) | 0.476 (+0.476) | 0.263 (+0.263) |
| `hellaswag` | 0.308 (+0.077) | 0.398 (+0.198) | 0.398 (+0.197) | 0.363 (+0.150) |
| `winograd` | 0.590 (+0.179) | 0.615 (+0.231) | 0.700 (+0.399) | 0.586 (+0.172) |
| `winogrande` | 0.511 (+0.023) | 0.513 (+0.026) | 0.530 (+0.059) | 0.510 (+0.020) |
| `bigbench_dyck_languages` | 0.158 (+0.158) | 0.180 (+0.180) | 0.272 (+0.272) | 0.129 (+0.129) |
| `agi_eval_lsat_ar` | 0.226 (+0.033) | 0.226 (+0.033) | 0.261 (+0.076) | 0.300 (+0.125) |
| `bigbench_cs_algorithms` | 0.428 (+0.428) | 0.430 (+0.430) | 0.464 (+0.464) | 0.443 (+0.443) |
| `bigbench_operators` | 0.095 (+0.095) | 0.114 (+0.114) | 0.133 (+0.133) | 0.071 (+0.071) |
| `bigbench_repeat_copy_logic` | 0.031 (+0.031) | 0.062 (+0.062) | 0.000 (+0.000) | 0.000 (+0.000) |
| `squad` | 0.057 (+0.057) | 0.155 (+0.155) | 0.217 (+0.217) | 0.086 (+0.086) |
| `coqa` | 0.136 (+0.136) | 0.223 (+0.223) | 0.201 (+0.201) | 0.091 (+0.091) |
| `boolq` | 0.554 (-0.173) | 0.602 (-0.046) | 0.470 (-0.395) | 0.596 (-0.062) |
| `bigbench_language_identification` | 0.255 (+0.180) | 0.259 (+0.185) | 0.254 (+0.179) | 0.255 (+0.180) |
| **CORE (centered mean)** | **0.1211** | **0.1770** | **0.1895** | **0.1558** |

## Reference Anchors (Karpathy nanochat, ships with eval_bundle)

| Model | Reference CORE |
|---|---:|
| GPT-2 124M | 0.1139 |
| GPT-2 medium 355M | 0.1849 |
| GPT-2 large 774M | 0.2146 |
| GPT-2 XL 1558M | 0.2565 |

## Reproducibility

The full driver lives at `eval/run_core_eval.py`.
Each model can be reproduced independently:

```bash
# Per-baseline (HuggingFace path)
python run_core_eval.py \
    --model hf:openai-community/gpt2-medium \
    --eval-bundle-dir ./eval_bundle \
    --output ./gpt2_medium_355m.json

# RRT-355M (our checkpoint)
python run_core_eval.py \
    --model rrt:./snapshot/ckpt.pt \
    --snapshot-dir ./snapshot \
    --eval-bundle-dir ./eval_bundle \
    --output ./rrt_355m.json
```

Raw per-run logs are preserved under `results/<run>.log`.
