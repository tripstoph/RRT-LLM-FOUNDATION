"""
This training script can be run both on a single gpu in debug mode,
and also in a larger training run with distributed data parallel (ddp).

To run on a single GPU, example:
$ python train.py --batch_size=32 --compile=False

To run with DDP on 4 gpus on 1 node, example:
$ torchrun --standalone --nproc_per_node=4 train.py

To run with DDP on 4 gpus across 2 nodes, example:
- Run on the first (master) node with example IP 123.456.123.456:
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=123.456.123.456 --master_port=1234 train.py
- Run on the worker node:
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 --master_addr=123.456.123.456 --master_port=1234 train.py
(If your cluster does not have Infiniband interconnect prepend NCCL_IB_DISABLE=1)
"""

import os
import time
import math
import pickle
from contextlib import nullcontext

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

from model import GPTConfig, GPT

# -----------------------------------------------------------------------------
# default config values designed to train a gpt2 (124M) on OpenWebText
# I/O
out_dir = 'out'
eval_interval = 2000
log_interval = 1
eval_iters = 200
eval_only = False # if True, script exits right after the first eval
always_save_checkpoint = True # if True, always save a checkpoint after each eval
init_from = 'scratch' # 'scratch' or 'resume' or 'gpt2*'
# wandb logging
wandb_log = False # disabled by default
wandb_project = 'owt'
wandb_run_name = 'gpt2' # 'run' + str(time.time())
# data
dataset = 'openwebtext'
gradient_accumulation_steps = 5 * 8 # used to simulate larger batch sizes
batch_size = 12 # if gradient_accumulation_steps > 1, this is the micro-batch size
block_size = 1024
# model
n_layer = 12
n_head = 12
n_embd = 768
dropout = 0.0 # for pretraining 0 is good, for finetuning try 0.1+
bias = False # do we use bias inside LayerNorm and Linear layers?
# RRT engine (see nanoGPT-master/rrt_attention.py)
#   'dense'  : original nanoGPT path (default, bit-identical to upstream)
#   'shadow' : telemetry-only, logs C_uv into the Landauer Ledger but does
#              not modify attention (anomaly-proof, Phase 2)
#   'rrt'    : active Theorem 2.6 intervention (Phase 3)
# Block size is hard-capped at rrt_attention.MAX_BLOCK_SIZE (=256) when
# engine != 'dense' due to the O(T^3) prototype memory bomb.
engine = 'dense'
c_decoh_start = 0.95
rrt_p_max = 0.5
# MLP non-linearity:
#   'gelu' : standard nanoGPT (default)
#   'rrt'  : L^n fidelity activation (Theorem 5.10 + Postulate 4.10)
mlp = 'gelu'
rrt_mlp_n = 1.25
# Grassmann-engine knobs (see rrt_grassmann.py).  Ignored unless engine='grassmann'.
grassmann_r = 16
grassmann_offsets = (1, 2, 4, 8, 16, 32)
# Pure-RRT kernel knobs (see rrt_pure_kernel.py).  Ignored unless engine='pure_rrt'.
#   pure_rrt_kernel : 'auto' | 'triton' | 'pytorch'
#   pure_rrt_block_m / pure_rrt_block_n : Triton tile sizes (64 is a sane default on Ampere)
#   pure_rrt_sparse : enable the block-sparse admissibility-skipping kernel
#   pure_rrt_sparse_bound : 'l2' (Cauchy-Schwarz, tight) | 'linf' (looser, faster pre-pass)
pure_rrt_kernel = 'auto'
pure_rrt_block_m = 64
pure_rrt_block_n = 64
pure_rrt_sparse = False
pure_rrt_sparse_bound = 'l2'
# Smoke-test hooks (gated; default False, no-op for normal training runs)
#   smoke_assert_triton       : right after model init, assert every
#                               PureRRTAttention block dispatches to the
#                               Triton kernel.  Catches silent fallbacks
#                               before we waste an hour of compute.
#   smoke_sparsity_readout    : after the last iter, flip every block to
#                               kernel_mode='pytorch' for ONE forward,
#                               then print model.collect_eml_sparsity().
#                               The Triton path cannot materialise eta so
#                               it cannot count freeze-outs; this gives
#                               one telemetry sample for the smoke report.
#   smoke_block_skip_readout  : pure_rrt_sparse runs only.  After the
#                               last iter, attach a forward hook on each
#                               PureRRTAttention block's c_attn, run one
#                               val batch, and report per-layer
#                               block-skip % from the admissibility
#                               bitmap.  Independent of the eta-based
#                               telemetry above.
smoke_assert_triton = False
smoke_sparsity_readout = False
smoke_block_skip_readout = False
# When > 0 and smoke_block_skip_readout=True and pure_rrt_sparse=True, the
# per-layer admissibility skip % is also measured every N iters during
# training (in addition to the existing one-shot end-of-training readout)
# and appended to <out_dir>/block_skip_ledger.jsonl as one JSONL line per
# measurement: {"iter": ..., "mean_skip": ..., "per_layer": [...]}.
# Cost: one extra forward over a single val batch per measurement.  Default
# 0 keeps the local 100-iter smoke flow unchanged.
block_skip_log_interval = 0
# adamw optimizer
learning_rate = 6e-4 # max learning rate
max_iters = 600000 # total number of training iterations
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0 # clip gradients at this value, or disable if == 0.0
# learning rate decay settings
decay_lr = True # whether to decay the learning rate
warmup_iters = 2000 # how many steps to warm up for
lr_decay_iters = 600000 # should be ~= max_iters per Chinchilla
min_lr = 6e-5 # minimum learning rate, should be ~= learning_rate/10 per Chinchilla
# DDP settings
backend = 'nccl' # 'nccl', 'gloo', etc.
# system
device = 'cuda' # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1' etc., or try 'mps' on macbooks
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16' # 'float32', 'bfloat16', or 'float16', the latter will auto implement a GradScaler
compile = True # use PyTorch 2.0 to compile the model to be faster
# -----------------------------------------------------------------------------
config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
exec(open('configurator.py').read()) # overrides from command line or config file
config = {k: globals()[k] for k in config_keys} # will be useful for logging
# -----------------------------------------------------------------------------

# various inits, derived attributes, I/O setup
ddp = int(os.environ.get('RANK', -1)) != -1 # is this a ddp run?
if ddp:
    init_process_group(backend=backend)
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
    seed_offset = ddp_rank # each process gets a different seed
    # world_size number of processes will be training simultaneously, so we can scale
    # down the desired gradient accumulation iterations per process proportionally
    assert gradient_accumulation_steps % ddp_world_size == 0
    gradient_accumulation_steps //= ddp_world_size
else:
    # if not ddp, we are running on a single gpu, and one process
    master_process = True
    seed_offset = 0
    ddp_world_size = 1
tokens_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size * block_size
print(f"tokens per iteration will be: {tokens_per_iter:,}")

if master_process:
    os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(1337 + seed_offset)
torch.backends.cuda.matmul.allow_tf32 = True # allow tf32 on matmul
torch.backends.cudnn.allow_tf32 = True # allow tf32 on cudnn
device_type = 'cuda' if 'cuda' in device else 'cpu' # for later use in torch.autocast
# note: float16 data type will automatically use a GradScaler
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# poor man's data loader
data_dir = os.path.join('data', dataset)
def get_batch(split):
    # We recreate np.memmap every batch to avoid a memory leak, as per
    # https://stackoverflow.com/questions/45132940/numpy-memmap-memory-usage-want-to-iterate-once/61472122#61472122
    if split == 'train':
        data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
    else:
        data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint16, mode='r')
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    if device_type == 'cuda':
        # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y

# init these up here, can override if init_from='resume' (i.e. from a checkpoint)
iter_num = 0
best_val_loss = 1e9

# attempt to derive vocab_size from the dataset
meta_path = os.path.join(data_dir, 'meta.pkl')
meta_vocab_size = None
if os.path.exists(meta_path):
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    meta_vocab_size = meta['vocab_size']
    print(f"found vocab_size = {meta_vocab_size} (inside {meta_path})")

# model init
model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size,
                  bias=bias, vocab_size=None, dropout=dropout,
                  engine=engine, c_decoh_start=c_decoh_start, rrt_p_max=rrt_p_max,
                  mlp=mlp, rrt_mlp_n=rrt_mlp_n,
                  grassmann_r=grassmann_r, grassmann_offsets=grassmann_offsets,
                  pure_rrt_kernel=pure_rrt_kernel,
                  pure_rrt_block_m=pure_rrt_block_m,
                  pure_rrt_block_n=pure_rrt_block_n,
                  pure_rrt_sparse=pure_rrt_sparse,
                  pure_rrt_sparse_bound=pure_rrt_sparse_bound) # start with model_args from command line
if init_from == 'scratch':
    # init a new model from scratch
    print("Initializing a new model from scratch")
    # determine the vocab size we'll use for from-scratch training
    if meta_vocab_size is None:
        print("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)")
    model_args['vocab_size'] = meta_vocab_size if meta_vocab_size is not None else 50304
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
elif init_from == 'resume':
    print(f"Resuming training from {out_dir}")
    # resume training from a checkpoint.
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    checkpoint = torch.load(ckpt_path, map_location=device)
    checkpoint_model_args = checkpoint['model_args']
    # force these config attributes to be equal otherwise we can't even resume training
    # the rest of the attributes (e.g. dropout) can stay as desired from command line
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = checkpoint_model_args[k]
    # create the model
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    state_dict = checkpoint['model']
    # fix the keys of the state dictionary :(
    # honestly no idea how checkpoints sometimes get this prefix, have to debug more
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    iter_num = checkpoint['iter_num']
    best_val_loss = checkpoint['best_val_loss']
elif init_from.startswith('gpt2'):
    print(f"Initializing from OpenAI GPT-2 weights: {init_from}")
    # initialize from OpenAI GPT-2 weights
    override_args = dict(dropout=dropout)
    model = GPT.from_pretrained(init_from, override_args)
    # read off the created config params, so we can store them into checkpoint correctly
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = getattr(model.config, k)
# crop down the model block size if desired, using model surgery
if block_size < model.config.block_size:
    model.crop_block_size(block_size)
    model_args['block_size'] = block_size # so that the checkpoint will have the right value
model.to(device)

# ---- smoke: hard-assert Triton dispatch -----------------------------------
# Only useful when the run forces engine='pure_rrt' + pure_rrt_kernel='triton'.
# Builds a 4D dummy q tensor in the dtype the kernel will actually see and
# asks each PureRRTAttention block whether it would dispatch to Triton.
# If even one block falls back to PyTorch (e.g. missing triton install,
# import error, wrong dtype), we crash at startup instead of silently
# burning hours of compute on the wrong code path.
if smoke_assert_triton:
    assert engine == 'pure_rrt', \
        "smoke_assert_triton requires engine='pure_rrt'"
    head_dim = n_embd // n_head
    probe = torch.zeros(1, n_head, 1, head_dim, device=device, dtype=ptdtype)
    pure_blocks = 0
    for i, blk in enumerate(model.transformer.h):
        attn = blk.attn
        assert hasattr(attn, '_should_use_triton_kernel'), \
            f"block {i}: engine='pure_rrt' but attn is {type(attn).__name__}"
        assert attn._should_use_triton_kernel(probe), \
            f"block {i}: pure_rrt_kernel={pure_rrt_kernel!r} but would fall back to PyTorch"
        pure_blocks += 1
    print(f"[smoke] All {pure_blocks} pure_rrt blocks confirmed on Triton path.")

# initialize a GradScaler. If enabled=False scaler is a no-op
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))

# optimizer
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)
if init_from == 'resume':
    optimizer.load_state_dict(checkpoint['optimizer'])
checkpoint = None # free up memory

# compile the model
if compile:
    print("compiling the model... (takes a ~minute)")
    unoptimized_model = model
    model = torch.compile(model) # requires PyTorch 2.0

# wrap model into DDP container
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])

# helps estimate an arbitrarily accurate loss over either split using many batches
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# learning rate decay scheduler (cosine with warmup)
def get_lr(it):
    # 1) linear warmup for warmup_iters steps
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    # 2) if it > lr_decay_iters, return min learning rate
    if it > lr_decay_iters:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff ranges 0..1
    return min_lr + coeff * (learning_rate - min_lr)

# logging
if wandb_log and master_process:
    import wandb
    wandb.init(project=wandb_project, name=wandb_run_name, config=config)

# ---- block-skip readout helper -------------------------------------------
# Probes the live model's QKV outputs and rebuilds the admissibility bitmap
# on the host to read per-block skip %.  Hooks each block's ``c_attn`` (the
# QKV linear), captures its output during a single val-batch forward, then
# runs the same ``_build_bitmap`` the sparse kernel uses internally.  This
# is OBSERVATIONAL only: it adds the cost of one extra forward + one host
# bitmap pass per block, not a second sparse training step.  Lazy-imports
# the kernel helpers so train.py still imports on non-Triton boxes.
def _measure_block_skip(model_to_probe, get_batch_fn, ctx_obj, is_ddp):
    from rrt_pure_kernel import _build_bitmap, estimate_block_skip_ratio
    raw = model_to_probe.module if is_ddp else model_to_probe
    captured = []
    def _make_hook(attn):
        n_head_ = attn.n_head
        n_embd_ = attn.n_embd
        def _hook(_mod, _inp, outp):
            B_, T_, _ = outp.shape
            q_, k_, _ = outp.split(n_embd_, dim=2)
            hs = n_embd_ // n_head_
            q_ = q_.view(B_, T_, n_head_, hs).transpose(1, 2).contiguous()
            k_ = k_.view(B_, T_, n_head_, hs).transpose(1, 2).contiguous()
            captured.append((q_, k_))
        return _hook
    handles = [
        blk.attn.c_attn.register_forward_hook(_make_hook(blk.attn))
        for blk in raw.transformer.h
    ]
    try:
        raw.eval()
        with torch.no_grad():
            X_probe, _Y = get_batch_fn('val')
            with ctx_obj:
                _ = raw(X_probe)
        bm = raw.transformer.h[0].attn.kernel_block_m
        bn = raw.transformer.h[0].attn.kernel_block_n
        bound = raw.transformer.h[0].attn.sparse_bound
        per_layer_skip = []
        per_layer_counts = []
        for q_, k_ in captured:
            bitmap = _build_bitmap(q_, k_, bound=bound, BLOCK_M=bm, BLOCK_N=bn)
            stats = estimate_block_skip_ratio(bitmap, q_.shape[2], bm, bn)
            per_layer_skip.append(float(stats['skip_ratio']))
            per_layer_counts.append(
                (int(stats['skipped_tiles']), int(stats['total_tiles']))
            )
        mean_skip = sum(per_layer_skip) / len(per_layer_skip) if per_layer_skip else 0.0
        return {
            'per_layer': per_layer_skip,
            'per_layer_counts': per_layer_counts,
            'mean_skip': mean_skip,
            'bound': bound,
        }
    finally:
        for h in handles:
            h.remove()
        raw.train()

# Per-eval JSONL ledger of block-skip ratios so we can watch the network
# crystallise live.  Opened lazily on first write so the file only appears
# for runs that actually enable the readout.
_BLOCK_SKIP_LEDGER_PATH = os.path.join(out_dir, 'block_skip_ledger.jsonl')

# training loop
X, Y = get_batch('train') # fetch the very first batch
t0 = time.time()
local_iter_num = 0 # number of iterations in the lifetime of this process
raw_model = model.module if ddp else model # unwrap DDP container if needed
running_mfu = -1.0
while True:

    # determine and set the learning rate for this iteration
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # evaluate the loss on train/val sets and write checkpoints
    if iter_num % eval_interval == 0 and master_process:
        losses = estimate_loss()
        # RRT Landauer Ledger snapshot (silent when engine='dense' — all zeros)
        ledger_snap = raw_model.ledger.snapshot() if hasattr(raw_model, 'ledger') else None
        if ledger_snap is not None and ledger_snap['edges_seen'] > 0:
            print(
                f"step {iter_num}: train loss {losses['train']:.4f}, "
                f"val loss {losses['val']:.4f} | "
                f"rrt sparsity={ledger_snap['global_sparsity']:.1%} "
                f"bits_severed={ledger_snap['bits_severed']:.2e} "
                f"bits_decohered={ledger_snap['bits_decohered']:.2e}"
            )
        else:
            print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        # Per-eval block-skip readout: append one JSONL line per
        # measurement so we can watch the network crystallise over time.
        if (smoke_block_skip_readout
                and pure_rrt_sparse
                and block_skip_log_interval > 0
                and iter_num % block_skip_log_interval == 0):
            try:
                bs_stats = _measure_block_skip(model, get_batch, ctx, ddp)
                bs_line = (
                    f"step {iter_num}: block-skip mean {bs_stats['mean_skip']*100:5.2f}%"
                    f"  per-layer min/max {min(bs_stats['per_layer'])*100:5.2f}/"
                    f"{max(bs_stats['per_layer'])*100:5.2f}%"
                    f"  (bound={bs_stats['bound']!r})"
                )
                print(bs_line)
                import json as _json
                with open(_BLOCK_SKIP_LEDGER_PATH, 'a', encoding='utf-8') as _fh:
                    _fh.write(_json.dumps({
                        'iter': iter_num,
                        'mean_skip': bs_stats['mean_skip'],
                        'per_layer': bs_stats['per_layer'],
                        'bound': bs_stats['bound'],
                    }) + '\n')
            except Exception as _exc:  # noqa: BLE001 -- telemetry must never kill training
                print(f"[warn] block-skip readout failed at iter {iter_num}: {_exc!r}")
        if wandb_log:
            log_dict = {
                "iter": iter_num,
                "train/loss": losses['train'],
                "val/loss": losses['val'],
                "lr": lr,
                "mfu": running_mfu*100, # convert to percentage
            }
            if ledger_snap is not None and ledger_snap['edges_seen'] > 0:
                log_dict["rrt/global_sparsity"] = ledger_snap['global_sparsity']
                log_dict["rrt/bits_severed"] = ledger_snap['bits_severed']
                log_dict["rrt/bits_decohered"] = ledger_snap['bits_decohered']
                for blk, sp in ledger_snap['per_layer_sparsity'].items():
                    log_dict[f"rrt/sparsity_layer_{blk}"] = sp
            wandb.log(log_dict)
        if losses['val'] < best_val_loss or always_save_checkpoint:
            best_val_loss = losses['val']
            if iter_num > 0:
                checkpoint = {
                    'model': raw_model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'model_args': model_args,
                    'iter_num': iter_num,
                    'best_val_loss': best_val_loss,
                    'config': config,
                }
                print(f"saving checkpoint to {out_dir}")
                torch.save(checkpoint, os.path.join(out_dir, 'ckpt.pt'))
    if iter_num == 0 and eval_only:
        break

    # forward backward update, with optional gradient accumulation to simulate larger batch size
    # and using the GradScaler if data type is float16
    for micro_step in range(gradient_accumulation_steps):
        if ddp:
            # in DDP training we only need to sync gradients at the last micro step.
            # the official way to do this is with model.no_sync() context manager, but
            # I really dislike that this bloats the code and forces us to repeat code
            # looking at the source of that context manager, it just toggles this variable
            model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)
        with ctx:
            logits, loss = model(X, Y)
            loss = loss / gradient_accumulation_steps # scale the loss to account for gradient accumulation
        # immediately async prefetch next batch while model is doing the forward pass on the GPU
        X, Y = get_batch('train')
        # backward pass, with gradient scaling if training in fp16
        scaler.scale(loss).backward()
    # clip the gradient
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    # step the optimizer and scaler if training in fp16
    scaler.step(optimizer)
    scaler.update()
    # flush the gradients as soon as we can, no need for this memory anymore
    optimizer.zero_grad(set_to_none=True)

    # timing and logging
    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    if iter_num % log_interval == 0 and master_process:
        # get loss as float. note: this is a CPU-GPU sync point
        # scale up to undo the division above, approximating the true total loss (exact would have been a sum)
        lossf = loss.item() * gradient_accumulation_steps
        if local_iter_num >= 5: # let the training loop settle a bit
            mfu = raw_model.estimate_mfu(batch_size * gradient_accumulation_steps, dt)
            running_mfu = mfu if running_mfu == -1.0 else 0.9*running_mfu + 0.1*mfu
        print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, mfu {running_mfu*100:.2f}%")
    iter_num += 1
    local_iter_num += 1

    # termination conditions
    if iter_num > max_iters:
        break

# ---- smoke: one-shot sparsity readout -------------------------------------
# The Triton kernel never materialises eta (that's the whole point of the
# fused tile-loop), so model.collect_eml_sparsity() reads zero on that
# path -- by design.  For the smoke report we want at least ONE sample of
# what fraction of edges actually froze out on a real GPT-2 Base forward
# under live weights.  Trick: flip every block's kernel_mode to 'pytorch'
# in place, run a single eval-mode forward on a real batch, then snapshot
# the ledger.  Adds ~one forward of overhead; no training-state mutation.
if smoke_sparsity_readout and master_process:
    assert engine == 'pure_rrt', \
        "smoke_sparsity_readout requires engine='pure_rrt'"
    raw_model = model.module if ddp else model
    raw_model._eml_bits_severed_cum = 0.0  # report this single forward only
    prev_modes = []
    for blk in raw_model.transformer.h:
        prev_modes.append(blk.attn.kernel_mode)
        blk.attn.kernel_mode = 'pytorch'
        # discard any stale stats that may have been buffered before the
        # mode flip (under kernel_mode='triton' there should be none, but
        # this keeps the readout exclusively about the single PyTorch
        # forward we are about to run)
        blk.attn.pop_sparsity_stats()
    try:
        raw_model.eval()
        with torch.no_grad():
            X, Y = get_batch('val')
            with ctx:
                _ = raw_model(X, Y)
        stats = raw_model.collect_eml_sparsity()
        if stats.get('telemetry_available'):
            print("[smoke] EML sparsity readout (PyTorch-path forward on val batch):")
            print(f"[smoke]   global zero fraction: {stats['global_sparsity']*100:.2f}%")
            for li, s in sorted(stats['per_layer_sparsity'].items()):
                print(f"[smoke]   layer {li:02d}: {s*100:.2f}%  edges zeroed")
            print(f"[smoke]   bits severed (single forward): {stats['bits_severed']:.3e}")
        else:
            print("[smoke] EML sparsity telemetry unavailable (no PureRRTAttention layer logged).")
    finally:
        for blk, mode in zip(raw_model.transformer.h, prev_modes):
            blk.attn.kernel_mode = mode
        raw_model.train()

if smoke_block_skip_readout and master_process and pure_rrt_sparse:
    bs_stats = _measure_block_skip(model, get_batch, ctx, ddp)
    print("[smoke] Sparse admissibility readout (val batch, per-block):")
    for li, ((skipped, total), ratio) in enumerate(
        zip(bs_stats['per_layer_counts'], bs_stats['per_layer'])
    ):
        print(
            f"[smoke]   layer {li:02d}: tiles skipped {ratio*100:5.1f}%  "
            f"({skipped:>5}/{total:<5})"
        )
    print(
        f"[smoke]   mean across layers: {bs_stats['mean_skip']*100:.1f}%  "
        f"(bound={bs_stats['bound']!r})"
    )

if smoke_assert_triton and master_process and device_type == 'cuda':
    # Capture peak VRAM AFTER the sparsity-readout forward so the number
    # reflects the largest single forward we actually ran (kernel + the
    # one PyTorch fallback forward, whichever is bigger).
    peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_resv_mib = torch.cuda.max_memory_reserved() / (1024 ** 2)
    print(f"[smoke] peak VRAM allocated: {peak_mib:8.1f} MiB")
    print(f"[smoke] peak VRAM reserved : {peak_resv_mib:8.1f} MiB")

if ddp:
    destroy_process_group()
