#!/usr/bin/env python
"""
Unified CORE benchmark driver for the RRT-LLM intelligence evaluation.

Supports two model backends with a single CLI:

    --model hf:openai-community/gpt2          # baseline 124M
    --model hf:openai-community/gpt2-medium   # parameter-matched 355M
    --model hf:EleutherAI/pythia-410m         # modern training regime
    --model rrt:/path/to/ckpt.pt              # our RRT-355M production checkpoint

Single GPU only (no torchrun) — the H100 evaluates the full 22-task CORE in
a couple of minutes per model, so distribution adds no value here.

Output: one JSON file per model run, with per-task accuracy, centered scores,
and the aggregated CORE metric.

The CORE primitives (render_prompts_*, batch_sequences_*, evaluate_task etc.)
are copied verbatim from Karpathy's nanochat repo (nanochat/core_eval.py,
nanochat/tokenizer.py — MIT license) so this script has no dependency on
the nanochat Python package itself.  Only deps: torch, tokenizers,
transformers, jinja2, pyyaml.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from jinja2 import Template
from tokenizers import Tokenizer as _HFTokenizerCore


# =============================================================================
# Eval bundle download
# =============================================================================

EVAL_BUNDLE_URL = "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"


def download_eval_bundle(target_dir: str) -> None:
    """Download and unzip the 22-task CORE evaluation bundle."""
    target_dir = Path(target_dir)
    if target_dir.exists():
        return
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading eval bundle from {EVAL_BUNDLE_URL} ...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "eval_bundle.zip"
        urllib.request.urlretrieve(EVAL_BUNDLE_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp)
        extracted = Path(tmp) / "eval_bundle"
        shutil.move(str(extracted), str(target_dir))
    print(f"Placed eval bundle at {target_dir}", flush=True)


# =============================================================================
# Tokenizer wrapper (copied from nanochat/tokenizer.py — MIT)
# =============================================================================


class HuggingFaceTokenizer:
    """Light wrapper around HuggingFace tokenizer matching nanochat's contract."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    @classmethod
    def from_pretrained(cls, hf_path: str) -> "HuggingFaceTokenizer":
        return cls(_HFTokenizerCore.from_pretrained(hf_path))

    def get_vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def encode_special(self, text: str):
        return self.tokenizer.token_to_id(text)

    def get_bos_token_id(self) -> int:
        for candidate in ("<|bos|>", "<|endoftext|>"):
            tok_id = self.encode_special(candidate)
            if tok_id is not None:
                return tok_id
        raise RuntimeError("No BOS token found in tokenizer")

    def _encode_one(self, text: str, prepend=None, append=None):
        assert isinstance(text, str)
        ids = []
        if prepend is not None:
            ids.append(prepend if isinstance(prepend, int) else self.encode_special(prepend))
        ids.extend(self.tokenizer.encode(text, add_special_tokens=False).ids)
        if append is not None:
            ids.append(append if isinstance(append, int) else self.encode_special(append))
        return ids

    def encode(self, text, *args, **kwargs):
        if isinstance(text, str):
            return self._encode_one(text, *args, **kwargs)
        if isinstance(text, list):
            return [self._encode_one(t, *args, **kwargs) for t in text]
        raise ValueError(f"Invalid input type: {type(text)}")

    def __call__(self, *args, **kwargs):
        return self.encode(*args, **kwargs)

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)


# =============================================================================
# CORE prompt rendering (copied from nanochat/core_eval.py — MIT)
# =============================================================================


def render_prompts_mc(item, continuation_delimiter, fewshot_examples=None):
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.query }}{{ continuation_delimiter }}{{ example.choices[example.gold] }}

{% endfor -%}
{{ item.query }}{{ continuation_delimiter }}{{ choice }}""".strip()
    template = Template(template_str)
    fewshot_examples = fewshot_examples or []
    ctx = {
        "fewshot_examples": fewshot_examples,
        "continuation_delimiter": continuation_delimiter,
        "item": item,
    }
    return [template.render(choice=c, **ctx) for c in item["choices"]]


def render_prompts_schema(item, continuation_delimiter, fewshot_examples=None):
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.context_options[example.gold] }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ context }}{{ continuation_delimiter }}{{ item.continuation }}""".strip()
    template = Template(template_str)
    fewshot_examples = fewshot_examples or []
    ctx = {
        "fewshot_examples": fewshot_examples,
        "continuation_delimiter": continuation_delimiter,
        "item": item,
    }
    return [template.render(context=co, **ctx) for co in item["context_options"]]


def render_prompts_lm(item, continuation_delimiter, fewshot_examples=None):
    template_str = """
{%- for example in fewshot_examples -%}
{{ example.context | trim }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ item.context | trim }}{{ continuation_delimiter }}{% if include_continuation %}{{ item.continuation }}{% endif %}""".strip()
    template = Template(template_str)
    fewshot_examples = fewshot_examples or []
    ctx = {
        "fewshot_examples": fewshot_examples,
        "continuation_delimiter": continuation_delimiter,
        "item": item,
    }
    prompt_without = template.render(include_continuation=False, **ctx).strip()
    prompt_with = template.render(include_continuation=True, **ctx)
    return [prompt_without, prompt_with]


def find_common_length(token_sequences, direction="left"):
    min_len = min(len(seq) for seq in token_sequences)
    indices = {"left": range(min_len), "right": range(-1, -min_len - 1, -1)}[direction]
    for i, idx in enumerate(indices):
        tok = token_sequences[0][idx]
        if not all(seq[idx] == tok for seq in token_sequences):
            return i
    return min_len


def stack_sequences(tokens, pad_token_id):
    bsz, seq_len = len(tokens), max(len(x) for x in tokens)
    input_ids = torch.full((bsz, seq_len), pad_token_id, dtype=torch.long)
    for i, x in enumerate(tokens):
        input_ids[i, : len(x)] = torch.tensor(x, dtype=torch.long)
    return input_ids


def batch_sequences_mc(tokenizer, prompts):
    tokens = tokenizer(prompts, prepend=tokenizer.get_bos_token_id())
    answer_start_idx = find_common_length(tokens, direction="left")
    start_indices = [answer_start_idx] * len(prompts)
    end_indices = [len(x) for x in tokens]
    return tokens, start_indices, end_indices


def batch_sequences_schema(tokenizer, prompts):
    tokens = tokenizer(prompts, prepend=tokenizer.get_bos_token_id())
    suffix_length = find_common_length(tokens, direction="right")
    end_indices = [len(x) for x in tokens]
    start_indices = [ei - suffix_length for ei in end_indices]
    return tokens, start_indices, end_indices


def batch_sequences_lm(tokenizer, prompts):
    tokens = tokenizer(prompts, prepend=tokenizer.get_bos_token_id())
    tokens_without, tokens_with = tokens
    start_idx, end_idx = len(tokens_without), len(tokens_with)
    assert start_idx < end_idx, "prompt without must be prefix of prompt with"
    assert tokens_without == tokens_with[:start_idx], "prompt without must be prefix of prompt with"
    return [tokens_with], [start_idx], [end_idx]


@torch.no_grad()
def forward_model(model, input_ids):
    batch_size, seq_len = input_ids.size()
    outputs = model(input_ids)
    target_ids = torch.roll(input_ids, shifts=-1, dims=1)
    losses = F.cross_entropy(
        outputs.reshape(batch_size * seq_len, -1),
        target_ids.reshape(batch_size * seq_len),
        reduction="none",
    ).view(batch_size, seq_len)
    losses[:, -1] = float("nan")
    predictions = outputs.argmax(dim=-1)
    return losses, predictions


@torch.no_grad()
def evaluate_example(idx, model, tokenizer, data, device, task_meta):
    item = data[idx]
    task_type = task_meta["task_type"]
    num_fewshot = task_meta["num_fewshot"]
    continuation_delimiter = task_meta["continuation_delimiter"]

    fewshot_examples = []
    if num_fewshot > 0:
        rng = random.Random(1234 + idx)
        available = [i for i in range(len(data)) if i != idx]
        fewshot_examples = [data[i] for i in rng.sample(available, num_fewshot)]

    if task_type == "multiple_choice":
        prompts = render_prompts_mc(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_mc(tokenizer, prompts)
    elif task_type == "schema":
        prompts = render_prompts_schema(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_schema(tokenizer, prompts)
    elif task_type == "language_modeling":
        prompts = render_prompts_lm(item, continuation_delimiter, fewshot_examples)
        tokens, start_idxs, end_idxs = batch_sequences_lm(tokenizer, prompts)
    else:
        raise ValueError(f"Unsupported task type: {task_type}")

    if getattr(model, "max_seq_len", None) is not None:
        max_tokens = model.max_seq_len
        new_tokens, new_start, new_end = [], [], []
        for t, s, e in zip(tokens, start_idxs, end_idxs):
            if len(t) > max_tokens:
                crop = len(t) - max_tokens
                new_tokens.append(t[-max_tokens:])
                new_start.append(s - crop)
                new_end.append(e - crop)
                assert s - crop >= 0 and e - crop >= 0
            else:
                new_tokens.append(t)
                new_start.append(s)
                new_end.append(e)
        tokens, start_idxs, end_idxs = new_tokens, new_start, new_end

    pad_token_id = tokenizer.get_bos_token_id()
    input_ids = stack_sequences(tokens, pad_token_id).to(device)
    losses, predictions = forward_model(model, input_ids)

    if task_type == "language_modeling":
        si, ei = start_idxs[0], end_idxs[0]
        predicted = predictions[0, si - 1 : ei - 1]
        actual = input_ids[0, si:ei]
        return torch.all(predicted == actual).item()

    mean_losses = [
        losses[i, si - 1 : ei - 1].mean().item()
        for i, (si, ei) in enumerate(zip(start_idxs, end_idxs))
    ]
    pred_idx = mean_losses.index(min(mean_losses))
    return pred_idx == item["gold"]


def evaluate_task(model, tokenizer, data, device, task_meta):
    correct = 0
    for idx in range(len(data)):
        if evaluate_example(idx, model, tokenizer, data, device, task_meta):
            correct += 1
    return correct / len(data)


# =============================================================================
# CORE driver: iterates all 22 tasks from eval_bundle/core.yaml
# =============================================================================


def evaluate_core(
    model,
    tokenizer,
    device: torch.device,
    eval_bundle_dir: str,
    max_per_task: int = -1,
    task_filter: list[str] | None = None,
) -> dict:
    bundle = Path(eval_bundle_dir)
    config_path = bundle / "core.yaml"
    data_base = bundle / "eval_data"
    meta_csv = bundle / "eval_meta_data.csv"

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    tasks = config["icl_tasks"]

    random_baselines = {}
    with open(meta_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            random_baselines[row["Eval Task"]] = float(row["Random baseline"])

    results, centered, timings = {}, {}, {}
    for task in tasks:
        label = task["label"]
        if task_filter is not None and label not in task_filter:
            continue
        task_meta = {
            "task_type": task["icl_task_type"],
            "dataset_uri": task["dataset_uri"],
            "num_fewshot": task["num_fewshot"][0],
            "continuation_delimiter": task.get("continuation_delimiter", " "),
        }
        print(f"Evaluating {label:35s} ({task_meta['num_fewshot']}-shot {task_meta['task_type']}) ...", end=" ", flush=True)
        t0 = time.time()
        data_path = data_base / task_meta["dataset_uri"]
        with open(data_path, "r", encoding="utf-8") as f:
            data = [json.loads(line.strip()) for line in f]
        rng = random.Random(1337)
        rng.shuffle(data)
        if max_per_task > 0:
            data = data[:max_per_task]
        accuracy = evaluate_task(model, tokenizer, data, device, task_meta)
        baseline = random_baselines[label]
        centered_value = (accuracy - 0.01 * baseline) / (1.0 - 0.01 * baseline)
        elapsed = time.time() - t0
        results[label] = accuracy
        centered[label] = centered_value
        timings[label] = elapsed
        print(f"acc={accuracy:.4f} centered={centered_value:.4f} t={elapsed:.1f}s")

    core_metric = sum(centered.values()) / len(centered) if centered else float("nan")
    return {
        "results": results,
        "centered_results": centered,
        "task_timings_sec": timings,
        "core_metric": core_metric,
        "n_tasks_evaluated": len(centered),
    }


# =============================================================================
# Model wrappers and loaders
# =============================================================================


class HFModelWrapper:
    """Wraps a HuggingFace causal LM for the nanochat-compatible interface."""

    def __init__(self, model, max_seq_len):
        self.model = model
        self.max_seq_len = max_seq_len

    def __call__(self, input_ids):
        return self.model(input_ids).logits


class RRTModelWrapper:
    """Wraps our nanoGPT-based RRT GPT to always return full-position logits.

    The v2 INT8 kernel (``pure_rrt_sparse_bound='int8_strict'``) requires
    sequence length to be a multiple of BLOCK_COARSE (256 by default).
    Pass ``pad_multiple=256`` to enable on-demand right-padding with pad_token
    so this constraint is honored transparently.  The output logits are sliced
    back to the original length before being returned to the eval harness.
    The padding tokens are appended at the END and the causal mask guarantees
    that positions [0, T_original) never attend to padding positions, so
    output values at the original positions are bit-identical to an unpadded
    run on a length-T_original sequence.
    """

    def __init__(self, model, max_seq_len, pad_multiple: int = 1, pad_token_id: int = 0):
        self.model = model
        self.max_seq_len = max_seq_len
        self.pad_multiple = max(1, int(pad_multiple))
        self.pad_token_id = int(pad_token_id)

    def __call__(self, input_ids):
        B, T = input_ids.shape
        T_pad = T
        if self.pad_multiple > 1:
            remainder = T % self.pad_multiple
            if remainder != 0:
                T_pad = T + (self.pad_multiple - remainder)
                # Never pad beyond the model's block_size
                if T_pad > self.max_seq_len:
                    raise ValueError(
                        f"padded length {T_pad} exceeds max_seq_len {self.max_seq_len}; "
                        f"caller must pre-truncate inputs to leave room for v2 kernel padding"
                    )
                pad = torch.full(
                    (B, T_pad - T),
                    self.pad_token_id,
                    dtype=input_ids.dtype,
                    device=input_ids.device,
                )
                input_ids = torch.cat([input_ids, pad], dim=1)
        dummy = torch.full_like(input_ids, -1)
        logits, _ = self.model(input_ids, targets=dummy)
        if T_pad != T:
            logits = logits[:, :T, :].contiguous()
        return logits


def load_hf_model(hf_path: str, device: torch.device, dtype: torch.dtype):
    from transformers import AutoModelForCausalLM

    print(f"Loading HuggingFace model: {hf_path}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(hf_path, torch_dtype=dtype)
    model.to(device).eval()
    if "gpt2" in hf_path.lower():
        max_seq_len = 1024
    elif "pythia" in hf_path.lower():
        max_seq_len = 2048
    else:
        max_seq_len = getattr(getattr(model, "config", None), "max_position_embeddings", 2048)
    tokenizer = HuggingFaceTokenizer.from_pretrained(hf_path)
    return HFModelWrapper(model, max_seq_len=max_seq_len), tokenizer


def load_rrt_model(
    ckpt_path: str,
    snapshot_dir: str,
    device: torch.device,
    dtype: torch.dtype,
    bound_override: str | None = None,
    skip_fallback_buffers: bool = True,
    pad_multiple: int = 1,
):
    snapshot_dir = str(Path(snapshot_dir).resolve())
    if snapshot_dir not in sys.path:
        sys.path.insert(0, snapshot_dir)
    # The snapshot's rrt_attention.py imports rrt_discrete_graph (single source
    # of truth for the C_MAX constant) which lives at the workspace root.  Walk
    # up the directory tree until we find it and add that dir to sys.path so the
    # snapshot loads cleanly even when the eval driver lives elsewhere.
    here = Path(snapshot_dir)
    for _ in range(8):
        if (here / "rrt_discrete_graph.py").is_file():
            if str(here) not in sys.path:
                sys.path.insert(0, str(here))
            print(f"  found rrt_discrete_graph.py at: {here}", flush=True)
            break
        if here.parent == here:
            break
        here = here.parent
    # The constants loader requires rrt_substrate_constants.json at import.
    # at module-import time.  Point it at the snapshot's copy if present, else
    # fall back to the workspace root.
    if "RRT_SUBSTRATE_CONSTANTS_PATH" not in os.environ:
        for candidate in (
            Path(snapshot_dir) / "rrt_substrate_constants.json",
            Path(snapshot_dir).parent / "rrt_substrate_constants.json",
            Path(__file__).resolve().parent.parent.parent / "rrt_substrate_constants.json",
        ):
            if candidate.is_file():
                os.environ["RRT_SUBSTRATE_CONSTANTS_PATH"] = str(candidate)
                print(f"  set RRT_SUBSTRATE_CONSTANTS_PATH={candidate}", flush=True)
                break
    from model import GPT, GPTConfig

    print(f"Loading RRT checkpoint: {ckpt_path}", flush=True)
    print(f"  snapshot dir: {snapshot_dir}", flush=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_args = dict(ckpt["model_args"])
    if bound_override is not None and "pure_rrt_sparse_bound" in model_args:
        prev = model_args["pure_rrt_sparse_bound"]
        model_args["pure_rrt_sparse_bound"] = bound_override
        print(f"  override pure_rrt_sparse_bound: {prev} -> {bound_override}", flush=True)
    if "pure_rrt_skip_fallback_buffers" in model_args:
        model_args["pure_rrt_skip_fallback_buffers"] = skip_fallback_buffers
    config = GPTConfig(**model_args)
    print(f"  model_args: engine={config.engine} block={config.block_size} layers={config.n_layer} embd={config.n_embd}", flush=True)
    model = GPT(config)

    state_dict = ckpt["model"]
    unwrapped = {}
    for k, v in state_dict.items():
        nk = k
        for prefix in ("_orig_mod.", "module."):
            if nk.startswith(prefix):
                nk = nk[len(prefix):]
        unwrapped[nk] = v
    missing, unexpected = model.load_state_dict(unwrapped, strict=False)
    print(f"  loaded state_dict: {len(missing)} missing, {len(unexpected)} unexpected", flush=True)
    if missing:
        print(f"  first missing: {missing[:5]}", flush=True)
    if unexpected:
        print(f"  first unexpected: {unexpected[:5]}", flush=True)

    model.to(device=device, dtype=dtype).eval()
    tokenizer = HuggingFaceTokenizer.from_pretrained("openai-community/gpt2")
    pad_token_id = tokenizer.get_bos_token_id()
    wrapper = RRTModelWrapper(
        model,
        max_seq_len=config.block_size,
        pad_multiple=pad_multiple,
        pad_token_id=pad_token_id,
    )
    return wrapper, tokenizer, ckpt


# =============================================================================
# CLI
# =============================================================================


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    parser.add_argument("--model", required=True, help="hf:<path> or rrt:<ckpt>")
    parser.add_argument("--snapshot-dir", default=None, help="dir with model.py + rrt_*.py (rrt only)")
    parser.add_argument("--eval-bundle-dir", default="./eval_bundle")
    parser.add_argument("--output", required=True, help="output JSON path")
    parser.add_argument("--max-per-task", type=int, default=-1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument(
        "--rrt-bound-override",
        default=None,
        choices=[None, "l2", "int8_strict", "off"],
        help="(rrt only) override pure_rrt_sparse_bound (default: keep checkpoint value)",
    )
    parser.add_argument(
        "--rrt-skip-fallback-buffers",
        type=int,
        default=1,
        help="(rrt only) 1 = skip allocating dense (1,1,T,T) fallback buffers (recommended)",
    )
    parser.add_argument(
        "--rrt-pad-multiple",
        type=int,
        default=1,
        help="(rrt only) right-pad input_ids to a multiple of this many tokens before forwarding."
        " Set to 256 when using --rrt-bound-override int8_strict (v2 kernel requires"
        " seq_len % BLOCK_COARSE == 0).  Pad tokens are stripped from output logits.",
    )
    parser.add_argument(
        "--task-filter",
        default=None,
        help="comma-separated task labels (default: all 22)",
    )
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    download_eval_bundle(args.eval_bundle_dir)

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    device = torch.device(args.device)

    extra_meta: dict = {}
    if args.model.startswith("hf:"):
        hf_path = args.model[3:]
        model, tokenizer = load_hf_model(hf_path, device, dtype)
        model_name = hf_path
        param_count_M = sum(p.numel() for p in model.model.parameters()) / 1e6
        extra_meta["family"] = "huggingface"
    elif args.model.startswith("rrt:"):
        ckpt_path = args.model[4:]
        snapshot_dir = args.snapshot_dir or str(Path(ckpt_path).parent)
        model, tokenizer, ckpt = load_rrt_model(
            ckpt_path,
            snapshot_dir,
            device,
            dtype,
            bound_override=args.rrt_bound_override,
            skip_fallback_buffers=bool(args.rrt_skip_fallback_buffers),
            pad_multiple=args.rrt_pad_multiple,
        )
        model_name = "RRT-355M"
        param_count_M = sum(p.numel() for p in model.model.parameters()) / 1e6
        extra_meta["family"] = "rrt"
        extra_meta["ckpt_iter"] = int(ckpt.get("iter_num", -1))
        extra_meta["ckpt_best_val_loss"] = float(ckpt.get("best_val_loss", float("nan")))
        extra_meta["snapshot_dir"] = snapshot_dir
        extra_meta["bound_override"] = args.rrt_bound_override
        extra_meta["pad_multiple"] = args.rrt_pad_multiple
    else:
        raise ValueError("--model must start with 'hf:' or 'rrt:'")

    print(f"\nModel:        {model_name}", flush=True)
    print(f"Parameters:    {param_count_M:.1f}M", flush=True)
    print(f"Device:       {device}", flush=True)
    print(f"Dtype:        {args.dtype}", flush=True)
    print(f"Max seq len:  {getattr(model, 'max_seq_len', 'n/a')}", flush=True)
    print(f"Max per task: {args.max_per_task}", flush=True)
    print(f"Bundle:       {args.eval_bundle_dir}", flush=True)
    print("", flush=True)

    task_filter = None
    if args.task_filter:
        task_filter = [t.strip() for t in args.task_filter.split(",") if t.strip()]
        print(f"Task filter:  {task_filter}", flush=True)

    t_start = time.time()
    core = evaluate_core(
        model,
        tokenizer,
        device,
        args.eval_bundle_dir,
        max_per_task=args.max_per_task,
        task_filter=task_filter,
    )
    wall_clock_sec = time.time() - t_start

    out = {
        "model": model_name,
        "params_M": param_count_M,
        "device": str(device),
        "dtype": args.dtype,
        "max_per_task": args.max_per_task,
        "wall_clock_sec": wall_clock_sec,
        **extra_meta,
        **core,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}", flush=True)
    print(f"CORE metric: {core['core_metric']:.4f}  ({core['n_tasks_evaluated']} tasks, {wall_clock_sec:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
