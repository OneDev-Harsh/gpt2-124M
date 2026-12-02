"""
Prepares 2.0B fresh tokens from HuggingFaceFW/fineweb-edu (sample/10BT, first 3 parquet files)
for Stage 2 continued pretraining. Reuses Stage 1's validation shard for apples-to-apples val_loss.

Run as:
$ python3 prepare_fineweb_2b.py
"""

import multiprocessing as mp
import os
import shutil
import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

LOCAL_DIR = "edu_fineweb_stage2"
STAGE1_VAL_SHARD = os.path.join("edu_fineweb1B", "edufineweb_val_000000.npy")
SHARD_SIZE = int(1e7)       # 10M tokens per shard
TARGET_TRAIN_SHARDS = 200   # 200 x 10M = 2.0B fresh tokens

# Each sample/10BT parquet file is 2.15 GB (~750M tokens); 3 files = ~2.25B tokens
PARQUET_FILES = [
    "sample/10BT/000_00000.parquet",
    "sample/10BT/001_00000.parquet",
    "sample/10BT/002_00000.parquet",
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CACHE_DIR = os.path.join(BASE_DIR, LOCAL_DIR)
os.makedirs(DATA_CACHE_DIR, exist_ok=True)

enc = tiktoken.get_encoding("gpt2")
eot = enc._special_tokens["<|endoftext|>"]


def tokenize(doc):
    tokens = [eot]
    tokens.extend(enc.encode_ordinary(doc["text"]))
    tokens_np = np.array(tokens, dtype=np.int64)
    assert (0 <= tokens_np).all() and (tokens_np < 2**16).all(), "token IDs exceed uint16"
    return tokens_np.astype(np.uint16)


def main():
    # copy Stage 1's val shard so validation loss is directly comparable to 3.5750
    src_val = os.path.join(BASE_DIR, STAGE1_VAL_SHARD)
    dst_val = os.path.join(DATA_CACHE_DIR, "edufineweb_val_000000.npy")
    if os.path.exists(src_val):
        shutil.copy2(src_val, dst_val)
        print(f"Copied Stage 1 validation shard -> {dst_val}")
    else:
        raise FileNotFoundError(f"Could not find Stage 1 val shard at {src_val}")

    print(f"Loading 3 parquet files (~6.45 GB) from HuggingFaceFW/fineweb-edu...")
    fw = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        data_files={"train": PARQUET_FILES},
        split="train",
    )

    nprocs = max(1, (os.cpu_count() or 2) // 2)
    print(f"Tokenizing up to {TARGET_TRAIN_SHARDS} shards (2.0B tokens) with {nprocs} workers...")

    shard_index = 1  # start at 1 since shard 0 is the copied val shard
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
                        desc=f"Train Shard {shard_index:03d}/{TARGET_TRAIN_SHARDS}",
                    )

                all_tokens_np[token_count : token_count + take] = tokens[offset : offset + take]
                token_count += take
                offset += take
                progress_bar.update(take)

                if token_count == SHARD_SIZE:
                    filename = os.path.join(DATA_CACHE_DIR, f"edufineweb_train_{shard_index:06d}")
                    np.save(filename, all_tokens_np)
                    progress_bar.close()
                    progress_bar = None
                    if shard_index >= TARGET_TRAIN_SHARDS:
                        print(f"\nDone! Wrote {TARGET_TRAIN_SHARDS} train shards (2.0B tokens) to {DATA_CACHE_DIR}")
                        pool.terminate()
                        return
                    shard_index += 1
                    token_count = 0

    if progress_bar is not None:
        progress_bar.close()
    print(f"\nFinished available rows. Wrote {shard_index - 1} train shards to {DATA_CACHE_DIR}")


if __name__ == "__main__":
    main()