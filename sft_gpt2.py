from dataclasses import dataclass
import inspect
import json
import math
import os
import time

import numpy as np
import tiktoken
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed import destroy_process_group, init_process_group
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from hellaswag import iterate_examples, render_example

#model architecture
class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))

        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, "NANOGPT_SCALE_INIT"):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.size()
        assert T <= self.config.block_size, (
            f"Cannot forward sequence of length {T}, block size {self.config.block_size}"
        )
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        pos_emb = self.transformer.wpe(pos)
        tok_emb = self.transformer.wte(idx)
        x = tok_emb + pos_emb
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
        return logits, loss

    def configure_optimizers(self, weight_decay, learning_rate, device_type):
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        decay_params = [p for pn, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for pn, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        if master_process:
            print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
            print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
        if master_process:
            print(f"using fused AdamW: {use_fused}")
        optimizer = torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8, fused=use_fused
        )
        return optimizer

# sft DataLoader (reads CSR .npy files from prepare_sft.py with -1 masking)
class SFTDataLoader:
    def __init__(self, data_dir, split, B, block_size, pad_id, process_rank=0, num_processes=1, shuffle=True, seed=42):
        assert split in {"train", "val"}
        self.B = B
        self.block_size = block_size
        self.pad_id = pad_id
        self.process_rank = process_rank
        self.num_processes = num_processes
        self.shuffle = shuffle
        self.seed = seed

        self.tokens = np.load(os.path.join(data_dir, f"{split}_tokens.npy"))
        self.mask = np.load(os.path.join(data_dir, f"{split}_mask.npy"))
        self.offsets = np.load(os.path.join(data_dir, f"{split}_offsets.npy"))
        self.num_examples = len(self.offsets) - 1
        assert self.num_examples >= B * num_processes, (
            f"Not enough examples ({self.num_examples}) for B={B}, world_size={num_processes}"
        )

        if master_process:
            total_toks = len(self.tokens)
            sup_toks = int(self.mask.sum())
            print(
                f"loaded SFT {split}: {self.num_examples:,} conversations | "
                f"{total_toks:,} tokens ({sup_toks:,} supervised assistant tokens)"
            )
        self.reset(epoch=0)

    def _build_order(self, epoch):
        order = np.arange(self.num_examples, dtype=np.int64)
        if self.shuffle:
            rng = np.random.default_rng(self.seed + epoch)
            rng.shuffle(order)
        return order

    def reset(self, epoch=0):
        self.epoch = epoch
        self.order = self._build_order(epoch)
        self.cursor = self.process_rank * self.B

    def set_state(self, epoch, cursor):
        self.epoch = epoch
        self.order = self._build_order(epoch)
        self.cursor = cursor

    def next_batch(self):
        step_stride = self.B * self.num_processes
        if self.cursor + self.B > self.num_examples:
            self.epoch += 1
            self.order = self._build_order(self.epoch)
            self.cursor = self.process_rank * self.B

        batch_indices = self.order[self.cursor : self.cursor + self.B]
        self.cursor += step_stride

        seqs = []
        masks = []
        max_xy_len = 0
        for idx in batch_indices:
            start = int(self.offsets[idx])
            end = int(self.offsets[idx + 1])
            seq = self.tokens[start:end].astype(np.int64)
            msk = self.mask[start:end]
            seqs.append(seq)
            masks.append(msk)
            max_xy_len = max(max_xy_len, len(seq) - 1)

        #dynamic right-padding rounded up to a multiple of 8 (capped at block_size)
        T = min(self.block_size, ((max_xy_len + 7) // 8) * 8)
        T = max(8, T)

        x = torch.full((self.B, T), self.pad_id, dtype=torch.long)
        y = torch.full((self.B, T), -1, dtype=torch.long)

        for i, (seq, msk) in enumerate(zip(seqs, masks)):
            L = min(len(seq) - 1, T)
            if L <= 0:
                continue
            x[i, :L] = torch.from_numpy(seq[:L])
            targets = seq[1 : L + 1].copy()
            # Mask out all user prompt tokens (mask == 0) with -1
            targets[msk[1 : L + 1] == 0] = -1
            y[i, :L] = torch.from_numpy(targets)

        n_supervised = int((y != -1).sum().item())
        return x, y, n_supervised


# helper functions: hellaswag+ chat prevew
def get_most_likely_row(tokens, mask, logits):
    shift_logits = logits[..., :-1, :].contiguous()
    shift_tokens = tokens[..., 1:].contiguous()
    flat_shift_logits = shift_logits.view(-1, shift_logits.size(-1))
    flat_shift_tokens = shift_tokens.view(-1)
    shift_losses = F.cross_entropy(flat_shift_logits, flat_shift_tokens, reduction="none")
    shift_losses = shift_losses.view(tokens.size(0), -1)
    shift_mask = mask[..., 1:].contiguous()
    masked_shift_losses = shift_losses * shift_mask
    sum_loss = masked_shift_losses.sum(dim=1)
    avg_loss = sum_loss / shift_mask.sum(dim=1)
    return avg_loss.argmin().item()


@torch.no_grad()
def evaluate_hellaswag(model, device, device_type, ddp, ddp_rank, ddp_world_size):
    model.eval()
    num_correct_norm = 0
    num_total = 0
    for i, example in enumerate(iterate_examples("val")):
        if i % ddp_world_size != ddp_rank:
            continue
        _, tokens, mask, label = render_example(example)
        tokens = tokens.to(device)
        mask = mask.to(device)
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            logits, _ = model(tokens)
        pred_norm = get_most_likely_row(tokens, mask, logits)
        num_total += 1
        num_correct_norm += int(pred_norm == label)
    if ddp:
        t_total = torch.tensor(num_total, dtype=torch.long, device=device)
        t_corr = torch.tensor(num_correct_norm, dtype=torch.long, device=device)
        dist.all_reduce(t_total, op=dist.ReduceOp.SUM)
        dist.all_reduce(t_corr, op=dist.ReduceOp.SUM)
        num_total = t_total.item()
        num_correct_norm = t_corr.item()
    return num_correct_norm, num_total, num_correct_norm / max(1, num_total)


@torch.no_grad()
def generate_chat_samples(model, enc, eot_id, device, device_type, prompts, max_new_tokens=96, temp=0.6, top_k=30):
    model.eval()
    rng = torch.Generator(device=device)
    rng.manual_seed(42)

    for idx, user_prompt in enumerate(prompts):
        formatted = f"### User:\n{user_prompt}\n\n### Assistant:\n"
        prompt_toks = enc.encode_ordinary(formatted)
        x = torch.tensor(prompt_toks, dtype=torch.long, device=device).unsqueeze(0)
        generated = []
        stopped_cleanly = False

        for _ in range(max_new_tokens):
            x_cond = x[:, -model.config.block_size :]
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                logits, _ = model(x_cond)
            logits = logits[:, -1, :].float()
            logits[:, 50257:] = float("-inf")  # mask padded vocab IDs
            logits = logits / temp
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1, generator=rng)
            tok_id = next_tok.item()
            if tok_id == eot_id:
                stopped_cleanly = True
                break
            generated.append(tok_id)
            x = torch.cat((x, next_tok), dim=1)

        reply = enc.decode(generated).strip().replace("\n", " \\n ")
        eos_tag = "[EOS]" if stopped_cleanly else "[MAX_LEN]"
        print(f"  sample {idx} {eos_tag} | Q: {user_prompt}")
        print(f"             -> A: {reply}")

# sft training setup
ddp = int(os.environ.get("RANK", -1)) != -1
if ddp:
    assert torch.cuda.is_available(), "DDP mode requires CUDA"
    init_process_group(backend="nccl")
    ddp_rank = int(os.environ["RANK"])
    ddp_local_rank = int(os.environ["LOCAL_RANK"])
    ddp_world_size = int(os.environ["WORLD_SIZE"])
    device = f"cuda:{ddp_local_rank}"
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0
else:
    ddp_rank = 0
    ddp_local_rank = 0
    ddp_world_size = 1
    master_process = True
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    print(f"using device = {device}")

device_type = "cuda" if device.startswith("cuda") else ("mps" if device == "mps" else "cpu")

torch.manual_seed(42)
if device_type == "cuda":
    torch.cuda.manual_seed(42)
torch.set_float32_matmul_precision("high")

enc = tiktoken.get_encoding("gpt2")
EOT_ID = enc._special_tokens["<|endoftext|>"]

sft_data_dir = "sft_smoltalk"
init_from = os.path.join("log_fineweb1B_stage2", "model_latest.pt")
log_dir = "log_sft_smoltalk"
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "log.txt")
latest_ckpt_path = os.path.join(log_dir, "model_latest.pt")
best_ckpt_path = os.path.join(log_dir, "model_best.pt")

B = 4 # micro-batch size (conversations) — safe for 8 GB VRAM
block_size = 1024
effective_batch_convs = 64 # 64 conversations per optimizer step
assert effective_batch_convs % (B * ddp_world_size) == 0
grad_accum_steps = effective_batch_convs // (B * ddp_world_size)

num_epochs = 2 # 2 epochs over curated smol-smoltalk (~45-75 mins on RTX 5050)
max_lr = 5e-5  # gentle SFT peak LR (vs 2.5e-4 in Stage 2 pretraining)
min_lr = 5e-6   # 10% cosine floor
weight_decay = 0.01 # lighter decay preserves FineWeb-Edu weights
eval_interval = 100  # validate every 100 steps
sample_interval = 200  # print live chat replies every 200 steps
ckpt_interval = 250    # save model_latest.pt every 250 steps
eval_hellaswag_start_end = True

if master_process:
    print(f"effective batch size: {effective_batch_convs} conversations | grad_accum_steps: {grad_accum_steps}")

train_loader = SFTDataLoader(
    data_dir=sft_data_dir,
    split="train",
    B=B,
    block_size=block_size,
    pad_id=EOT_ID,
    process_rank=ddp_rank,
    num_processes=ddp_world_size,
    shuffle=True,
    seed=42,
)
val_loader = SFTDataLoader(
    data_dir=sft_data_dir,
    split="val",
    B=B,
    block_size=block_size,
    pad_id=EOT_ID,
    process_rank=ddp_rank,
    num_processes=ddp_world_size,
    shuffle=False,
    seed=42,
)

steps_per_epoch = max(1, train_loader.num_examples // effective_batch_convs)
max_steps = steps_per_epoch * num_epochs
warmup_steps = max(20, int(0.05 * max_steps))
val_eval_batches = min(250, max(1, val_loader.num_examples // (B * ddp_world_size)))

if master_process:
    print(
        f"SFT schedule -> epochs: {num_epochs} | steps/epoch: {steps_per_epoch:,} | "
        f"max_steps: {max_steps:,} | warmup_steps: {warmup_steps}"
    )

def get_lr(it):
    if it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps
    if it >= max_steps:
        return min_lr
    decay_ratio = (it - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


# build model & optimizer
model = GPT(GPTConfig(vocab_size=50304, block_size=block_size))
model.to(device)
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])
raw_model = model.module if ddp else model

optimizer = raw_model.configure_optimizers(
    weight_decay=weight_decay, learning_rate=max_lr, device_type=device_type
)

# loading stage2 base weights or auto resume sft
start_step = 0
best_val_loss = float("inf")
last_val_loss = float("inf")

if os.path.exists(latest_ckpt_path):
    if master_process:
        print(f"Resuming SFT from: {latest_ckpt_path}")
    ckpt = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
    raw_model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    start_step = ckpt["step"] + 1
    best_val_loss = ckpt.get("best_val_loss", float("inf"))
    last_val_loss = ckpt.get("val_loss", float("inf"))
    train_loader.set_state(ckpt["train_epoch"], ckpt["train_cursor"])
    if master_process:
        print(
            f"Resumed SFT at step {start_step} (epoch {ckpt['train_epoch']}, "
            f"cursor {ckpt['train_cursor']}, best_val_loss {best_val_loss:.4f})"
        )
elif os.path.exists(init_from):
    if master_process:
        print(f"Initializing SFT weights from Stage 2 checkpoint: {init_from}")
    ckpt = torch.load(init_from, map_location="cpu", weights_only=False)
    sd = {
        k.removeprefix("_orig_mod."): v
        for k, v in ckpt["model"].items()
        if not k.endswith(".attn.bias")
    }
    raw_model.load_state_dict(sd, strict=True)
    if master_process:
        with open(log_file, "w", encoding="utf-8") as f:
            pass
else:
    raise FileNotFoundError(f"Stage 2 base checkpoint not found at: {init_from}")

PREVIEW_PROMPTS = [
    "Hi! Who are you and how can you help me?",
    "Explain how photosynthesis works in simple terms.",
    "Rewrite this sentence to sound more professional: hey can u send me that report asap?",
]

# sft training loop
for step in range(start_step, max_steps):
    last_step = step == max_steps - 1

    # validation loss
    if step % eval_interval == 0 or last_step:
        model.eval()
        val_loader.reset(epoch=0)
        val_loss_sum = torch.tensor(0.0, device=device)
        val_tok_sum = torch.tensor(0.0, device=device)
        with torch.no_grad():
            for _ in range(val_eval_batches):
                x, y, n_sup = val_loader.next_batch()
                if n_sup == 0:
                    continue
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    _, loss = model(x, y)
                val_loss_sum += loss.detach().float() * n_sup
                val_tok_sum += n_sup
        if ddp:
            dist.all_reduce(val_loss_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(val_tok_sum, op=dist.ReduceOp.SUM)
        val_loss = (val_loss_sum / val_tok_sum.clamp(min=1.0)).item()
        last_val_loss = val_loss

        if master_process:
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
                if step > 0:
                    best_ckpt = {
                        "model": raw_model.state_dict(),
                        "config": raw_model.config,
                        "step": step,
                        "val_loss": val_loss,
                        "best_val_loss": best_val_loss,
                        "sft_template": "### User:\\n{user}\\n\\n### Assistant:\\n{assistant}<|endoftext|>",
                    }
                    torch.save(best_ckpt, best_ckpt_path)
            tag = " [NEW BEST]" if (is_best and step > 0) else ""
            print(f"validation loss (assistant-only): {val_loss:.4f} (PPL {math.exp(val_loss):.2f}){tag}")
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"{step} val {val_loss:.4f}\n")

    # 2.hellaswag check
    if eval_hellaswag_start_end and (step == 0 or last_step):
        corr, total, acc_norm = evaluate_hellaswag(
            model, device, device_type, ddp, ddp_rank, ddp_world_size
        )
        if master_process:
            print(f"HellaSwag accuracy: {corr}/{total}={acc_norm:.4f}")
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"{step} hella {acc_norm:.4f}\n")

    # 3. chat generation preview
    if (step % sample_interval == 0 or last_step) and master_process:
        print(f"--- Chat samples at step {step} ---")
        generate_chat_samples(raw_model, enc, EOT_ID, device, device_type, PREVIEW_PROMPTS)

    # 4.single optimization step with exact token-weighted gradient accumulation
    t0 = time.time()
    model.train()
    optimizer.zero_grad(set_to_none=True)

    # prefetch micro-batches for this step so we know exact total supervised tokens
    micro_batches = []
    total_sup_tokens = 0
    total_batch_tokens = 0
    for _ in range(grad_accum_steps):
        x, y, n_sup = train_loader.next_batch()
        micro_batches.append((x, y, n_sup))
        total_sup_tokens += n_sup
        total_batch_tokens += x.numel()

    loss_accum = torch.tensor(0.0, device=device)
    denom = max(1, total_sup_tokens)

    for micro_step, (x, y, n_sup) in enumerate(micro_batches):
        if n_sup == 0:
            continue
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            _, loss = model(x, y)
        # Weight each micro-batch by its share of supervised assistant tokens
        scaled_loss = loss * (n_sup / denom)
        loss_accum += scaled_loss.detach().float()
        if ddp:
            model.require_backward_grad_sync = micro_step == grad_accum_steps - 1
        scaled_loss.backward()

    if ddp:
        dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)

    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    optimizer.step()

    if device_type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    tokens_per_sec = (total_batch_tokens * ddp_world_size) / max(dt, 1e-6)

    if master_process:
        epoch_float = (step + 1) / steps_per_epoch
        print(
            f"step {step:4d}/{max_steps} (ep {epoch_float:.2f}) | "
            f"loss: {loss_accum.item():.4f} | lr: {lr:.2e} | norm: {norm:.4f} | "
            f"sup_toks: {total_sup_tokens:5d} | dt: {dt*1000:6.1f}ms | tok/s: {tokens_per_sec:7.0f}"
        )
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"{step} train {loss_accum.item():.6f}\n")

        if step > 0 and (step % ckpt_interval == 0 or last_step):
            checkpoint = {
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": raw_model.config,
                "step": step,
                "val_loss": last_val_loss,
                "best_val_loss": best_val_loss,
                "train_epoch": train_loader.epoch,
                "train_cursor": train_loader.cursor,
                "sft_template": "### User:\\n{user}\\n\\n### Assistant:\\n{assistant}<|endoftext|>",
            }
            torch.save(checkpoint, latest_ckpt_path)
            print(f"saved checkpoint at step {step} -> {latest_ckpt_path}")

if ddp:
    destroy_process_group()