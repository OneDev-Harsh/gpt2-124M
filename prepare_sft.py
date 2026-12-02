"""
Prepares a curated, capacity-matched SFT dataset from HuggingFaceTB/smol-smoltalk
for a 124M GPT-2 base model pretrained on FineWeb-Edu (block_size=1024).

Outputs clean CSR-style .npy files in `sft_smoltalk/`:
  - train_tokens.npy  (uint16) : concatenated conversation token IDs
  - train_mask.npy    (uint8)  : 1 on assistant response + <|endoftext|>, 0 on prompts
  - train_offsets.npy (int64)  : start/end index of each conversation (len = N + 1)
  - val_tokens.npy / val_mask.npy / val_offsets.npy
  - meta.json                  : exact counts, subset mix, and formatting config

Run as:
$ python3 prepare_sft.py
"""

from collections import Counter
import json
import os
import random
import re
import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

#(tuning for 124M GPT-2, FineWeb-Edu 3B base, block_size=1024)

DATASET_NAME = "HuggingFaceTB/smol-smoltalk"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sft_smoltalk")
MAX_SEQ_LEN = 1024
MIN_ASSISTANT_TOKENS = 8
SEED = 42

# Allowlist of subsets best suited for a 124M prose-pretrained base model.
# Keys match exact HuggingFace `source` names (case-insensitive).
TRAIN_SUBSET_CAPS = {
    "everyday-conversations": 5_000,       # keep 100% (~2k rows) for natural chat/greetings
    "smol-magpie-ultra-short": 45_000,     # core conversational Q&A & explanations
    "openhermes-50k": 20_000,              # factual Q&A to preserve FineWeb-Edu knowledge
    "smollm-rewrite-30k": 7_000,           # prose editing & tone rewriting
    "smol-rewrite": 7_000,                 # alias safety net
    "explore-instruct-rewriting": 3_000,   # additional short rewriting variety
    "smol-summarize-20k": 10_000,          # grounded summarization (low hallucination risk)
    "smol-summarize": 10_000,              # alias safety net
}

VAL_SUBSET_CAPS = {
    "everyday-conversations": 200,
    "smol-magpie-ultra-short": 1_000,
    "openhermes-50k": 400,
    "smollm-rewrite-30k": 200,
    "smol-rewrite": 200,
    "explore-instruct-rewriting": 100,
    "smol-summarize-20k": 250,
    "smol-summarize": 250,
}

#subsets whose `system` message carries the actual task instruction (e.g. rewrite/summarize)
TASK_SYSTEM_SOURCES = {
    "smollm-rewrite-30k",
    "smol-rewrite",
    "explore-instruct-rewriting",
    "smol-summarize-20k",
    "smol-summarize",
}

#patterns indicating code-generation or heavy LaTeX math that exceed a prose-trained 124M model
BAD_CONTENT_RE = re.compile(
    r"(```|"
    r"\\frac\b|\\begin\{|\\end\{|\\sqrt\b|\\sum\b|\\int\b|\\\[|\\\]|\$\$|"
    r"\n\s*(def |class |#include\b|public static |function\s+\w+\s*\()|"
    r"<\s*(html|div|script|table)\b)",
    re.IGNORECASE,
)

GENERIC_SYSTEM_PREFIXES = (
    "you are an ai assistant",
    "you are a helpful",
    "you are a friendly",
    "you are a knowledgeable",
    "you are a concise",
    "you are a language model",
)

# tokenizer and chat template
# Uses standard GPT-2 tokens + <|endoftext|> (50256) so it stays 100% compatible with existing vocab_size=50304 and logits[:, 50257:] = -inf masking.

enc = tiktoken.get_encoding("gpt2")
EOT_ID = enc._special_tokens["<|endoftext|>"]

USER_PREFIX_TOKS = enc.encode_ordinary("### User:\n")
ASSIST_PREFIX_TOKS = enc.encode_ordinary("\n\n### Assistant:\n")
TURN_SEP_TOKS = enc.encode_ordinary("\n\n")


def clean_task_system_prompt(sys_text: str) -> str:
    """Remove redundant 'You're an AI assistant for ...' preamble when folding into user turn."""
    text = sys_text.strip()
    text = re.sub(
        r"^you(?:'re| are) an ai assistant(?: for [^.\n]+)?\.\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return text.strip()


def has_bad_content(messages) -> bool:
    for msg in messages:
        content = msg.get("content") or ""
        if BAD_CONTENT_RE.search(content):
            return True
    return False


def format_and_tokenize(messages, source: str):
    """
    Convert a conversation into (tokens, mask) where:
      mask[i] == 1 ONLY on assistant response tokens and each turn's closing <|endoftext|>.
      mask[i] == 0 on all user prompt tokens and role headers.
    Returns None if the conversation fails quality, structure, or length checks.
    """
    if not messages or not isinstance(messages, list):
        return None
    if has_bad_content(messages):
        return None

    msgs = [
        {"role": (m.get("role") or "").strip().lower(), "content": (m.get("content") or "").strip()}
        for m in messages
    ]

    #handle optional leading system message
    folded_instruction = None
    if msgs[0]["role"] == "system":
        sys_text = msgs[0]["content"]
        msgs = msgs[1:]
        if not msgs:
            return None
        if source in TASK_SYSTEM_SOURCES:
            folded_instruction = clean_task_system_prompt(sys_text)
        else:
            # drop generic assistant boilerplate; skip unusual roleplay/persona system prompts
            low = sys_text.lower()
            if not any(low.startswith(p) for p in GENERIC_SYSTEM_PREFIXES):
                return None

    # require strict alternating user -> assistant turns (even length >= 2)
    if len(msgs) < 2 or len(msgs) % 2 != 0:
        return None

    tokens = []
    mask = []
    total_assistant_toks = 0

    for turn_idx in range(0, len(msgs), 2):
        u_msg, a_msg = msgs[turn_idx], msgs[turn_idx + 1]
        if u_msg["role"] != "user" or a_msg["role"] != "assistant":
            return None
        u_text, a_text = u_msg["content"], a_msg["content"]
        if not u_text or not a_text:
            return None

        # fold rewrite/summarize system instruction directly onto turn 0's user prompt
        if turn_idx == 0 and folded_instruction:
            u_text = f"{folded_instruction}\n\n{u_text}"

        #use encode_ordinary so literal "<|endoftext|>" inside text never crashes tiktoken
        u_toks = enc.encode_ordinary(u_text)
        a_toks = enc.encode_ordinary(a_text)
        if not u_toks or len(a_toks) < 3:
            return None

        prompt_toks = (TURN_SEP_TOKS if turn_idx > 0 else []) + USER_PREFIX_TOKS + u_toks + ASSIST_PREFIX_TOKS
        reply_toks = a_toks + [EOT_ID]

        tokens.extend(prompt_toks)
        mask.extend([0] * len(prompt_toks))

        tokens.extend(reply_toks)
        mask.extend([1] * len(reply_toks))
        total_assistant_toks += len(reply_toks)

        #early exit if already past block_size
        if len(tokens) > MAX_SEQ_LEN:
            return None

    if len(tokens) > MAX_SEQ_LEN or total_assistant_toks < MIN_ASSISTANT_TOKENS:
        return None

    return tokens, mask


def process_split(split_name: str, subset_caps: dict, seed: int):
    print(f"\n=== Processing split: {split_name} ===")
    ds = load_dataset(DATASET_NAME, split=split_name)
    raw_counts = Counter(ds["source"])

    print(f"Found {len(ds):,} total rows across {len(raw_counts)} sources:")
    for src, cnt in raw_counts.most_common():
        src_key = src.strip().lower()
        status = f"KEEP (cap {subset_caps[src_key]:,})" if src_key in subset_caps else "DROP"
        print(f"  - {src:<30s}: {cnt:7,d}  -> {status}")

    # bucket indices by kept source so sampling is deterministic and uniform across each subset
    rng = random.Random(seed)
    indices_by_source = {k: [] for k in subset_caps}
    for idx, src in enumerate(ds["source"]):
        src_key = src.strip().lower()
        if src_key in indices_by_source:
            indices_by_source[src_key].append(idx)

    samples = []  # list of (tokens, mask, source)
    kept_counts = Counter()
    rejected_counts = Counter()

    for src_key, idxs in indices_by_source.items():
        if not idxs:
            continue
        rng.shuffle(idxs)
        cap = subset_caps[src_key]
        pbar = tqdm(total=min(cap, len(idxs)), desc=f"{split_name}:{src_key}", leave=False)

        for idx in idxs:
            if kept_counts[src_key] >= cap:
                break
            row = ds[idx]
            result = format_and_tokenize(row["messages"], src_key)
            if result is None:
                rejected_counts[src_key] += 1
                continue
            toks, msk = result
            samples.append((toks, msk, src_key))
            kept_counts[src_key] += 1
            pbar.update(1)
        pbar.close()

    # final global shuffle across all kept subsets
    rng.shuffle(samples)

    total_tokens = sum(len(t) for t, _, _ in samples)
    total_assist = sum(sum(m) for _, m, _ in samples)
    lengths = np.array([len(t) for t, _, _ in samples], dtype=np.int32)

    #ack into compact flat CSR arrays
    flat_tokens = np.empty(total_tokens, dtype=np.uint16)
    flat_mask = np.empty(total_tokens, dtype=np.uint8)
    offsets = np.empty(len(samples) + 1, dtype=np.int64)

    pos = 0
    for i, (toks, msk, _) in enumerate(samples):
        offsets[i] = pos
        n = len(toks)
        flat_tokens[pos : pos + n] = toks
        flat_mask[pos : pos + n] = msk
        pos += n
    offsets[len(samples)] = pos

    prefix = "train" if split_name == "train" else "val"
    np.save(os.path.join(OUT_DIR, f"{prefix}_tokens.npy"), flat_tokens)
    np.save(os.path.join(OUT_DIR, f"{prefix}_mask.npy"), flat_mask)
    np.save(os.path.join(OUT_DIR, f"{prefix}_offsets.npy"), offsets)

    stats = {
        "num_conversations": len(samples),
        "total_tokens": int(total_tokens),
        "assistant_tokens": int(total_assist),
        "assistant_token_ratio": round(total_assist / max(1, total_tokens), 4),
        "avg_seq_len": round(float(lengths.mean()), 1) if len(lengths) else 0.0,
        "p95_seq_len": int(np.percentile(lengths, 95)) if len(lengths) else 0,
        "max_seq_len": int(lengths.max()) if len(lengths) else 0,
        "kept_by_source": dict(kept_counts),
        "filtered_out_by_source": dict(rejected_counts),
    }

    print(f"\nSaved {prefix} split -> {len(samples):,} conversations | {total_tokens:,} total tokens ({total_assist:,} supervised assistant tokens)")
    print(f"  Avg len: {stats['avg_seq_len']} | P95 len: {stats['p95_seq_len']} | Max len: {stats['max_seq_len']}")
    for src, cnt in kept_counts.most_common():
        print(f"  kept {src:<28s}: {cnt:6,d}  (filtered out {rejected_counts[src]:,d} code/math/long rows)")

    return stats, samples[0] if samples else None


def preview_sample(sample):
    if sample is None:
        return
    toks, msk, src = sample
    print(f"\n--- Sample Sanity Check (source: {src}, len: {len(toks)} tokens) ---")
    # group contiguous spans of prompt (0) vs supervised assistant (1)
    spans = []
    cur_m = msk[0]
    cur_t = [toks[0]]
    for t, m in zip(toks[1:], msk[1:]):
        if m == cur_m:
            cur_t.append(t)
        else:
            spans.append((cur_m, cur_t))
            cur_m = m
            cur_t = [t]
    spans.append((cur_m, cur_t))

    for m, stoks in spans:
        tag = "[LOSS=1 ASSISTANT]" if m == 1 else "[LOSS=0 PROMPT]   "
        text = enc.decode(stoks)
        if len(text) > 350:
            text = text[:350] + " ...[truncated preview]..."
        print(f"{tag} {text!r}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    train_stats, train_preview = process_split("train", TRAIN_SUBSET_CAPS, seed=SEED)
    val_stats, _ = process_split("test", VAL_SUBSET_CAPS, seed=SEED + 1)

    meta = {
        "dataset": DATASET_NAME,
        "max_seq_len": MAX_SEQ_LEN,
        "eot_id": EOT_ID,
        "template": {
            "user_prefix": "### User:\\n",
            "assistant_prefix": "\\n\\n### Assistant:\\n",
            "turn_sep": "\\n\\n",
            "eos": "<|endoftext|>",
        },
        "train": train_stats,
        "val": val_stats,
    }
    meta_path = os.path.join(OUT_DIR, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    preview_sample(train_preview)
    print(f"\nDone! Metadata written to: {meta_path}")


if __name__ == "__main__":
    main()