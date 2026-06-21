# RRT-LLM-FOUNDATION

**Headline result:** a GPT-2 Medium–shaped checkpoint (~354 M parameters) trained **from scratch without softmax**, measured on a **22-task in-context learning benchmark**, with **open Triton kernels** where sparse inference is **bit-identical to dense** on this checkpoint.

RRT attention uses an L^n fidelity gate and log-distance penalty from token indices (no learned positional embeddings on the forward path). Training is **finished**; no further checkpoints are planned from this repository.

## Capability (22-task CORE)

| Model | CORE |
|---|---:|
| GPT-2 124M | 0.1211 |
| GPT-2 medium (dense foil) | 0.1770 |
| **RRT-355M** | **0.1558** |
| Pythia 410M | 0.1895 |

RRT-355M is **−0.021 vs the dense foil**, **+0.035 vs the 124M floor**. Regressions concentrate on continuation tasks; several multiple-choice tasks match or beat GPT-2 medium.

→ Full protocol, task list, asymmetry tables: [`docs/EVALUATION.md`](docs/EVALUATION.md)  
→ Claims mapped to artifacts: [`docs/CLAIMS.md`](docs/CLAIMS.md)  
→ Launch FAQ: [`docs/LAUNCH_FAQ.md`](docs/LAUNCH_FAQ.md)

## Mechanism (training readout)

| Metric | Value |
|---|---:|
| Structural edge sparsity | 99.66 % |
| Training tokens | 11.534 B (FineWeb-Edu, 4× H100) |
| v2 INT8 kernel under full CORE | 21/22 tasks bit-identical to v1 |

Charts and kernel benchmarks: [`results/RRT_softmax-free_results.md`](results/RRT_softmax-free_results.md).

## Install

```bash
pip install -e .
```

Requires PyTorch 2.4+, Triton 3.x, CUDA GPU (Hopper kernels in this release).

## Weights (Hugging Face)

- `model.safetensors`, `config.json`, `rrt_substrate_constants.json`
- Tokenizer: `openai-community/gpt2`

Build release bundle locally:

```bash
python publish/hf_release/prepare_safetensors.py
python publish/hf_release/make_asymmetry_figure.py   # optional; needs matplotlib
python publish/hf_release/build_readme.py --hf-handle YOUR_HANDLE/rrt-355m --github-org YOUR_ORG
python publish/hf_release/stage_hf_assets.py
```

## Reproduce

Full CORE:

```bash
python eval/run_core_eval.py --model rrt:_state/ckpt.pt --snapshot-dir engine --seed 1337
```

Quick smoke (3 tasks, capped — not full CORE):

```bash
python eval/smoke_core.py --model rrt:_state/ckpt.pt --snapshot-dir engine
```

**Important:** Weights are incompatible with stock Hugging Face GPT-2. Use `engine/`.

## Documentation

| Document | Contents |
|---|---|
| [`docs/EVALUATION.md`](docs/EVALUATION.md) | What intelligence testing we ran (and did not) |
| [`docs/CLAIMS.md`](docs/CLAIMS.md) | Headline numbers ↔ evidence |
| [`docs/RRT_architecture-specs.md`](docs/RRT_architecture-specs.md) | Kernel-accurate algorithm spec |
| [`results/RRT_softmax-free_results.md`](results/RRT_softmax-free_results.md) | Benchmark report |

## Layout

| Path | Role |
|---|---|
| `engine/` | Triton kernels, model wrapper |
| `eval/` | CORE driver + smoke test |
| `results/` | Charts, eval JSON, reports |
| `publish/hf_release/` | HF upload pipeline |

## Scope

RRT-355M validates the attention mechanism in isolation. Broader pipeline work is explored separately under **Relational Autopoietic Substrate (RAS)**; no timeline or additional model releases are committed from this repository.

## License

**AGPL-3.0** ([LICENSE](LICENSE)) with patent non-assertion ([PATENTS.md](PATENTS.md)).
