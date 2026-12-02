from dataclasses import asdict, dataclass, is_dataclass
import torch


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768


SRC = "log_sft_smoltalk/model_best.pt"
DST = "gpt2_124m_sft_fp16.pt"

ckpt = torch.load(SRC, map_location="cpu", weights_only=False)
sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

clean_sd = {}
for k, v in sd.items():
    k = k.removeprefix("_orig_mod.")
    if k.endswith(".attn.bias"):
        continue
    clean_sd[k] = v.half()

raw_cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
cfg_dict = asdict(raw_cfg) if is_dataclass(raw_cfg) else dict(raw_cfg)

torch.save(
    {
        "model": clean_sd,
        "config": cfg_dict,
        "sft_template": ckpt.get(
            "sft_template",
            "### User:\n{user}\n\n### Assistant:\n{assistant}<|endoftext|>",
        ),
    },
    DST,
)
print(f"Saved {DST} successfully.")