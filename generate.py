from dataclasses import dataclass
import argparse
import glob
import os
import tiktoken
import torch
import torch.nn as nn
from torch.nn import functional as F
import codecs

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
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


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
        x = self.transformer.ln_f(x)
        return self.lm_head(x)

# Checkpoint Loading & Generation

def find_default_checkpoint():
    candidates = [
        os.path.join("log", "model_latest.pt"),
        os.path.join("log_fineweb1B_stage2", "model_latest.pt"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    pts = sorted(glob.glob(os.path.join("log*", "*.pt")), key=os.path.getmtime, reverse=True)
    if pts:
        return pts[0]
    raise FileNotFoundError("No .pt checkpoint found. Pass one explicitly with --ckpt path/to/model.pt")


def load_model(ckpt_path, device):
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    # Support both full checkpoint dicts and raw state_dicts
    if isinstance(ckpt, dict) and "model" in ckpt:
        state_dict = ckpt["model"]
        raw_cfg = ckpt.get("config", None)
        if isinstance(raw_cfg, dict):
            config = GPTConfig(**raw_cfg)
        elif isinstance(raw_cfg, GPTConfig):
            config = raw_cfg
        else:
            config = GPTConfig()
        step = ckpt.get("step", "unknown")
        val_loss = ckpt.get("val_loss", None)
        loss_str = f"{val_loss:.4f}" if isinstance(val_loss, float) else "unknown"
        print(f"Checkpoint metadata -> step: {step} | val_loss: {loss_str}")
    else:
        state_dict = ckpt
        config = GPTConfig()

    # clean up optional prefixes or leftover attention bias buffers
    cleaned_sd = {}
    for k, v in state_dict.items():
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod."):]
        if k.endswith(".attn.bias"):
            continue
        cleaned_sd[k] = v

    model = GPT(config)
    model.load_state_dict(cleaned_sd, strict=True)
    model.to(device)
    model.eval()
    return model

@torch.no_grad()
def generate_stream(model, enc, prompt, device, device_type, max_new_tokens=150, temperature=0.8, top_k=50):
    eot = enc._special_tokens["<|endoftext|>"]
    tokens = enc.encode(prompt)
    x = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    print(prompt, end="", flush=True)
    for _ in range(max_new_tokens):
        x_cond = x[:, -model.config.block_size:]
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            logits = model(x_cond)

        logits = logits[:, -1, :].float()
        # mask out padded vocab IDs (50257..50303) so tiktoken never throws a KeyError
        logits[:, 50257:] = float("-inf")

        if temperature <= 0:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        token_id = next_token.item()
        if token_id == eot:
            break

        x = torch.cat((x, next_token), dim=1)
        chunk = decoder.decode(enc.decode_bytes([token_id]))
        if chunk:
            print(chunk, end="", flush=True)

    tail = decoder.decode(b"", final=True)
    if tail:
        print(tail, end="", flush=True)
    print("\n")

def main():
    parser = argparse.ArgumentParser(description="Generate text from a trained GPT-2 checkpoint.")
    parser.add_argument("--ckpt", type=str, default=None, help="Path to .pt checkpoint (auto-detects if omitted)")
    parser.add_argument("--max_new_tokens", type=int, default=150, help="Max tokens to generate per prompt")
    parser.add_argument("--temp", type=float, default=0.8, help="Sampling temperature (0 for greedy)")
    parser.add_argument("--top_k", type=int, default=50, help="Top-k sampling cutoff")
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

    print("\nReady! Enter a prompt to complete (type 'exit' or Ctrl+C to quit).\n")
    while True:
        try:
            prompt = input("Prompt > ")
        except (KeyboardInterrupt, EOFError):
            break
        if prompt.strip().lower() in {"exit", "quit"}:
            break
        if not prompt.strip():
            continue
        generate_stream(
            model, enc, prompt, device, device_type,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temp,
            top_k=args.top_k,
        )


if __name__ == "__main__":
    main()