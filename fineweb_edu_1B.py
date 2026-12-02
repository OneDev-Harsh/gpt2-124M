"""
FineWeb-Edu 1B dataset preparation script.
Downloads ~1B tokens of FineWeb-Edu, tokenizes with GPT-2 BPE,
and writes uint16 .npy shards to "edu_fineweb1B" (~2 GB total).

Run simply as:
$ python prepare_fineweb_1b.py
"""

import os
import multiprocessing as mp
import numpy as np
import tiktoken
from datasets import load_dataset  # pip install datasets
from tqdm import tqdm  # pip install tqdm

DATASET_NAME = "codelion/fineweb-edu-1B"
LOCAL_DIR = "edu_fineweb1B"
SHARD_SIZE = int(1e7)        # 10M tokens per shard (~100 shards; shard 0 = 1% val)
MIN_LAST_SHARD = int(1e6)    # skip tiny leftover shard that could break batching

DATA_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), LOCAL_DIR)
os.makedirs(DATA_CACHE_DIR, exist_ok=True)

# top-level tokenizer so spawned Windows worker processes can access it
enc = tiktoken.get_encoding("gpt2")
eot = enc._special_tokens["<|endoftext|>"]  # 50256


def tokenize(doc):
    """Tokenize a single document into a uint16 numpy array prefixed with <|endoftext|>."""
    tokens = [eot]
    tokens.extend(enc.encode_ordinary(doc["text"]))
    tokens_np = np.array(tokens, dtype=np.int64)
    assert (0 <= tokens_np).all() and (tokens_np < 2**16).all(), "token dictionary too large for uint16"
    return tokens_np.astype(np.uint16)


def write_datafile(filename, tokens_np):
    np.save(filename, tokens_np)


def main():
    print(f"Loading {DATASET_NAME}...")
    fw = load_dataset(DATASET_NAME, split="train")

    nprocs = max(1, (os.cpu_count() or 2) // 2)
    print(f"Tokenizing {len(fw):,} documents with {nprocs} workers into {DATA_CACHE_DIR}...")

    total_tokens_written = 0
    shard_index = 0
    all_tokens_np = np.empty((SHARD_SIZE,), dtype=np.uint16)
    token_count = 0
    progress_bar = None

    with mp.Pool(nprocs) as pool:
        for tokens in pool.imap(tokenize, fw, chunksize=32):
            offset = 0
            while offset < len(tokens):
                space_left = SHARD_SIZE - token_count
                take = min(space_left, len(tokens) - offset)

                if progress_bar is None:
                    progress_bar = tqdm(
                        total=SHARD_SIZE,
                        initial=token_count,
                        unit="tokens",
                        desc=f"Shard {shard_index:06d}",
                    )

                all_tokens_np[token_count : token_count + take] = tokens[offset : offset + take]
                token_count += take
                offset += take
                progress_bar.update(take)

                if token_count == SHARD_SIZE:
                    split = "val" if shard_index == 0 else "train"
                    filename = os.path.join(DATA_CACHE_DIR, f"edufineweb_{split}_{shard_index:06d}")
                    write_datafile(filename, all_tokens_np)
                    total_tokens_written += SHARD_SIZE
                    progress_bar.close()
                    progress_bar = None
                    shard_index += 1
                    token_count = 0

    if token_count >= MIN_LAST_SHARD:
        if progress_bar is not None:
            progress_bar.close()
        split = "val" if shard_index == 0 else "train"
        filename = os.path.join(DATA_CACHE_DIR, f"edufineweb_{split}_{shard_index:06d}")
        write_datafile(filename, all_tokens_np[:token_count])
        total_tokens_written += token_count
        shard_index += 1
    elif progress_bar is not None:
        progress_bar.close()

    print(f"\nDone! Wrote {shard_index} shards ({total_tokens_written:,} tokens) to {DATA_CACHE_DIR}")


if __name__ == "__main__":
    main()