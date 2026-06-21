# Launch FAQ

Pre-written answers for Hugging Face Discussions, GitHub Issues, and social replies. Copy/adapt as needed.

### Why can't I load this with `transformers`?

These weights were trained with **RRT attention** (softmax-free L^n fidelity gate + log-distance penalty). Stock GPT-2 uses softmax attention and learned positional embeddings. The tensors are not compatible. Use the engine in [`engine/`](../engine/) (AGPL-3.0).

### Why is CORE lower than GPT-2 medium?

RRT-355M scores **0.1558** vs **0.1770** for GPT-2 medium on the same 22-task CORE harness — a **−0.021** gap. The model remains above GPT-2 124M (0.1211). Regressions concentrate on continuation-style tasks (LAMBADA, CoQA, SQuAD); several multiple-choice tasks match or exceed the dense foil. See [`docs/EVALUATION.md`](EVALUATION.md).

### Does 99.66% sparsity mean 99% faster?

No. Three separate metrics:

1. **Structural sparsity** — fraction of attention edges exactly zero after the fidelity gate.
2. **Tile skip** — fraction of coarse tiles skipped at inference (34–55% depending on context length).
3. **CORE** — downstream ICL behavior.

Speedups in the benchmark report are **kernel micro-benchmarks** at long context, not end-to-end chat latency.

### Is sparse inference exact on this checkpoint?

Yes. On the published checkpoint, sparse and dense kernel paths are **bit-identical** (`max|sparse − dense| = 0`). The v2 INT8 pre-pass was re-run on the full CORE suite: 21/22 tasks identical, CORE delta −0.0016. See `results/eval/parity_v1_v2.md`.

### What intelligence testing did you run?

**22-task CORE** — in-context learning suite from the DCLM / nanochat eval bundle. Not MMLU, GSM8K, HumanEval, or chat evals. Full detail: [`docs/EVALUATION.md`](EVALUATION.md).

### What GPU do I need?

Kernels in this release target **Hopper (sm_90)** with CUDA + Triton. Other GPUs are unsupported here.

### Will there be a 1B / 7B model?

**No.** Training for this repository is complete. RRT-355M validates the attention mechanism in isolation. Broader pipeline work is explored separately under Relational Autopoietic Substrate (RAS); no timeline or additional releases are committed from this repository.

### What are the extra fields in `rrt_substrate_constants.json`?

Inference requires **`n_backbone` (1.25)** and **`C_max` (0.98)** only. Other fields are inert for running this checkpoint; they document theory-side constants used elsewhere in the RRT stack.

### How do I reproduce CORE?

```bash
pip install -e .
python eval/run_core_eval.py --model rrt:_state/ckpt.pt --snapshot-dir engine --seed 1337 \
    --output results/eval/results/rrt_355m.json
```

Expected CORE: **0.1558**. Quick smoke: `python eval/smoke_core.py --model rrt:_state/ckpt.pt --snapshot-dir engine`.

### License?

Weights and engine: **AGPL-3.0** with a [patent non-assertion covenant](../PATENTS.md) for compliant use.
