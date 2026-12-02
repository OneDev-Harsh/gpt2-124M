import argparse
import codecs
from contextlib import nullcontext
from dataclasses import dataclass
import glob
import os

import tiktoken
import torch
import torch.nn as nn
from torch.nn import functional as F

# model architecture
class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))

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
    vocab_size: int = 50304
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

    def forward(self, idx):
        B, T = idx.size()
        assert T <= self.config.block_size, f"Sequence length {T} exceeds block_size {self.config.block_size}"
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        for block in self.transformer.h:
            x = block(x)
        return self.lm_head(self.transformer.ln_f(x))

# checkpoint loader
def find_default_checkpoint():
    candidates = [
        os.path.join("log_sft_smoltalk", "model_best.pt"),
        os.path.join("log_sft_smoltalk", "model_latest.pt"),
        os.path.join("log_sft", "model_best.pt"),
        os.path.join("log_sft", "model_latest.pt"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    pts = sorted(glob.glob(os.path.join("log_sft*", "*.pt")), key=os.path.getmtime, reverse=True)
    if pts:
        return pts[0]
    raise FileNotFoundError(
        "No SFT .pt checkpoint found. Pass one explicitly with --ckpt path/to/model_best.pt"
    )

def load_model(ckpt_path, device):
    print(f"Loading SFT checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    if isinstance(ckpt, dict) and "model" in ckpt:
        state_dict = ckpt["model"]
        raw_cfg = ckpt.get("config", None)
        if isinstance(raw_cfg, dict):
            config = GPTConfig(**raw_cfg)
        elif raw_cfg is not None and hasattr(raw_cfg, "vocab_size"):
            config = GPTConfig(
                block_size=raw_cfg.block_size,
                vocab_size=raw_cfg.vocab_size,
                n_layer=raw_cfg.n_layer,
                n_head=raw_cfg.n_head,
                n_embd=raw_cfg.n_embd,
            )
        else:
            config = GPTConfig()

        step = ckpt.get("step", "unknown")
        val_loss = ckpt.get("val_loss", None)
        loss_str = f"{val_loss:.4f}" if isinstance(val_loss, float) else "unknown"
        print(f"Checkpoint metadata -> step: {step} | val_loss: {loss_str}")
    else:
        state_dict = ckpt
        config = GPTConfig()

    cleaned_sd = {}
    for k, v in state_dict.items():
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod.") :]
        if k.endswith(".attn.bias"):
            continue
        cleaned_sd[k] = v

    model = GPT(config)
    model.load_state_dict(cleaned_sd, strict=True)
    model.to(device)
    model.eval()
    return model

# multi-turn prompt builder & streaming decoder
def build_context_tokens(history, new_user_msg, enc, block_size, max_new_tokens):
    """
    Reconstruct the exact token sequence used in prepare_sft.py:
      ### User:\n{u0}\n\n### Assistant:\n{a0}<|endoftext|>\n\n### User:\n{u1}\n\n### Assistant:\n
    Drops oldest turns automatically if history + reply budget exceeds block_size.
    """
    eot_id = enc._special_tokens["<|endoftext|>"]
    user_prefix = enc.encode_ordinary("### User:\n")
    assist_prefix = enc.encode_ordinary("\n\n### Assistant:\n")
    turn_sep = enc.encode_ordinary("\n\n")

    # reserve room for the model's upcoming reply (at least 64 tokens)
    max_prompt_budget = max(64, block_size - min(max_new_tokens, block_size // 2))

    # build current user turn first (truncate only if a single prompt is huge)
    cur_user_toks = enc.encode_ordinary(new_user_msg.strip())
    max_cur_len = max(16, max_prompt_budget - len(user_prefix) - len(assist_prefix))
    if len(cur_user_toks) > max_cur_len:
        cur_user_toks = cur_user_toks[:max_cur_len]

    # prepend as many recent completed turns as fit inside max_prompt_budget
    kept_turns = []
    used = len(user_prefix) + len(cur_user_toks) + len(assist_prefix)
    for u_text, a_text in reversed(history):
        u_toks = enc.encode_ordinary(u_text)
        a_toks = enc.encode_ordinary(a_text)
        turn_toks = user_prefix + u_toks + assist_prefix + a_toks + [eot_id] + turn_sep
        if used + len(turn_toks) > max_prompt_budget:
            break
        kept_turns.append(turn_toks)
        used += len(turn_toks)

    kept_turns.reverse()
    tokens = []
    for t in kept_turns:
        tokens.extend(t)
    tokens.extend(user_prefix + cur_user_toks + assist_prefix)
    return tokens


@torch.no_grad()
def generate_reply(
    model,
    enc,
    prompt_tokens,
    device,
    device_type,
    max_new_tokens=200,
    temperature=0.65,
    top_k=40,
    top_p=0.90,
    repetition_penalty=1.15,
):
    eot_id = enc._special_tokens["<|endoftext|>"]
    x = torch.tensor(prompt_tokens, dtype=torch.long, device=device).unsqueeze(0)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    amp_ctx = (
        torch.autocast(device_type=device_type, dtype=torch.bfloat16)
        if device_type == "cuda"
        else nullcontext()
    )

    generated_ids = []
    collected_text = []

    # cap generation so total length never exceeds block_size
    allowed_new = min(max_new_tokens, model.config.block_size - x.size(1))
    if allowed_new <= 0:
        return ""

    print("Assistant > ", end="", flush=True)
    for _ in range(allowed_new):
        with amp_ctx:
            logits = model(x)
        logits = logits[:, -1, :].float()

        # mask padded vocab slots (50257..50303)
        logits[:, 50257:] = float("-inf")

        # sign-aware repetition penalty over recent generated tokens
        if repetition_penalty != 1.0 and generated_ids:
            recent_ids = set(generated_ids[-64:])
            for tid in recent_ids:
                if logits[0, tid] > 0:
                    logits[0, tid] /= repetition_penalty
                else:
                    logits[0, tid] *= repetition_penalty

        if temperature <= 0.0:
            next_tok = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cum_probs > top_p
                remove[..., 1:] = remove[..., :-1].clone()
                remove[..., 0] = False
                mask = remove.scatter(1, sorted_indices, remove)
                logits[mask] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)

        tok_id = next_tok.item()
        if tok_id == eot_id:
            break

        generated_ids.append(tok_id)
        x = torch.cat((x, next_tok), dim=1)

        chunk = decoder.decode(enc.decode_bytes([tok_id]))
        if chunk:
            print(chunk, end="", flush=True)
            collected_text.append(chunk)
            #safety stop if the model tries to start a fake next turn without <|endoftext|>
            joined = "".join(collected_text)
            if "### User:" in joined:
                break

    tail = decoder.decode(b"", final=True)
    if tail:
        print(tail, end="", flush=True)
        collected_text.append(tail)

    print("\n")
    reply = "".join(collected_text)
    if "### User:" in reply:
        reply = reply.split("### User:")[0]
    return reply.strip()


def main():
    parser = argparse.ArgumentParser(description="Interactive multi-turn chat with SFT GPT-2 (124M)")
    parser.add_argument("--ckpt", type=str, default=None, help="Path to SFT .pt checkpoint (auto-detects model_best.pt)")
    parser.add_argument("--max_new_tokens", type=int, default=200, help="Max tokens per assistant reply")
    parser.add_argument("--temp", type=float, default=0.65, help="Sampling temperature (0 for greedy)")
    parser.add_argument("--top_k", type=int, default=40, help="Top-k cutoff (0 to disable)")
    parser.add_argument("--top_p", type=float, default=0.90, help="Nucleus top-p cutoff (1.0 to disable)")
    parser.add_argument("--rep_penalty", type=float, default=1.15, help="Repetition penalty (>1.0 reduces loops)")
    parser.add_argument("--single_turn", action="store_true", help="Disable multi-turn memory (fresh context every prompt)")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_type = "cuda" if device.startswith("cuda") else "cpu"
    print(f"Using device: {device}")

    if args.seed is not None:
        torch.manual_seed(args.seed)
        if device_type == "cuda":
            torch.cuda.manual_seed(args.seed)

    ckpt_path = args.ckpt or find_default_checkpoint()
    model = load_model(ckpt_path, device)
    enc = tiktoken.get_encoding("gpt2")

    history = []  # list of (user_text, assistant_text)
    temp = args.temp
    rep_penalty = args.rep_penalty

    print("\nChat ready! Commands: /clear (reset memory), /history, /temp <val>, /rep <val>, /quit\n")

    while True:
        try:
            user_input = input("You > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting chat.")
            break

        if not user_input:
            continue

        low = user_input.lower()
        if low in {"/quit", "/exit", "exit", "quit"}:
            break
        if low in {"/clear", "/reset"}:
            history.clear()
            print("[Conversation history cleared]\n")
            continue
        if low == "/history":
            print(f"[Stored turns: {len(history)} | temp={temp} | top_k={args.top_k} | top_p={args.top_p} | rep={rep_penalty}]\n")
            continue
        if low.startswith("/temp "):
            try:
                temp = float(user_input.split()[1])
                print(f"[Set temperature = {temp}]\n")
            except (IndexError, ValueError):
                print("[Usage: /temp 0.65]\n")
            continue
        if low.startswith("/rep "):
            try:
                rep_penalty = float(user_input.split()[1])
                print(f"[Set repetition_penalty = {rep_penalty}]\n")
            except (IndexError, ValueError):
                print("[Usage: /rep 1.15]\n")
            continue

        active_history = [] if args.single_turn else history
        prompt_tokens = build_context_tokens(
            active_history, user_input, enc, model.config.block_size, args.max_new_tokens
        )

        reply = generate_reply(
            model=model,
            enc=enc,
            prompt_tokens=prompt_tokens,
            device=device,
            device_type=device_type,
            max_new_tokens=args.max_new_tokens,
            temperature=temp,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=rep_penalty,
        )

        if not args.single_turn and reply:
            history.append((user_input, reply))


if __name__ == "__main__":
    main()