# GPT-2 (124M) From Scratch — Pretraining (3B Tokens) & Conversational SFT

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20%7C%20CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Architecture](https://img.shields.io/badge/Architecture-GPT--2%20(124M)-4B8BBE)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
[![Pretraining](https://img.shields.io/badge/Pretraining-3B%20FineWeb--Edu%20Tokens-2EA44F)](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
[![SFT](https://img.shields.io/badge/SFT-smol--smoltalk-8957E5)](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)
[![Hardware](https://img.shields.io/badge/Trained%20On-RTX%205050%20Laptop%20(8GB%20VRAM)-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)

A complete, from-scratch PyTorch implementation of **GPT-2 (124M)** — progressing from foundational single-file experiments (`section1` -> `section3`) to a **2-stage, 3-billion-token FineWeb-Edu pretraining pipeline**, **capacity-matched Supervised Fine-Tuning (SFT)** on curated `smol-smoltalk`, **streaming text completion**, **interactive multi-turn chat**, **HellaSwag evaluation**, and **FP16 checkpoint export** — all trained on a single **8 GB VRAM laptop GPU** (with multi-GPU `torchrun` DDP support built in).

---

## Table of Contents

- [Highlights](#highlights)
- [Model Architecture & Optimizations](#model-architecture--optimizations)
- [3-Stage Training Pipeline & Results](#3-stage-training-pipeline--results)
  - [Stage 1: Pretraining on ~1B FineWeb-Edu Tokens](#stage-1-pretraining-on-1b-fineweb-edu-tokens)
  - [Stage 2: Continued Pretraining on +2B Tokens (3B Cumulative)](#stage-2-continued-pretraining-on-2b-tokens-3b-cumulative)
  - [Stage 3: Supervised Fine-Tuning (SFT) on Curated smol-smoltalk](#stage-3-supervised-fine-tuning-sft-on-curated-smol-smoltalk)
- [Repository Structure](#repository-structure)
- [Environment Setup](#environment-setup)
- [How to Reproduce the Full Pipeline](#how-to-reproduce-the-full-pipeline)
  - [1. Prepare Pretraining Data](#1-prepare-pretraining-data)
  - [2. Run Pretraining (Stage 1 & Stage 2)](#2-run-pretraining-stage-1--stage-2)
  - [3. Prepare & Run Supervised Fine-Tuning (SFT)](#3-prepare--run-supervised-fine-tuning-sft)
- [Inference, Chat & Weight Export](#inference-chat--weight-export)
  - [Base Model Text Completion (`generate.py`)](#base-model-text-completion-generatepy)
  - [Multi-Turn Assistant Chat (`chat.py`)](#multi-turn-assistant-chat-chatpy)
  - [Standalone HellaSwag Evaluation (`hellaswag.py`)](#standalone-hellaswag-evaluation-hellaswagpy)
  - [FP16 Export (`export_weights.py`)](#fp16-export-export_weightspy)
- [Checkpoint Format & Auto-Resume](#checkpoint-format--auto-resume)
- [Acknowledgments](#acknowledgments)

---

## Highlights

- **Pure PyTorch GPT-2 (124M)** built cleanly without external training frameworks (`CausalSelfAttention`, `MLP`, `Block`, `GPTConfig`, `GPT`), including an optional OpenAI/HuggingFace weight importer (`GPT.from_pretrained`).
- **8 GB VRAM Friendly**: Micro-batching (`B = 4`, `T = 1024`) combined with gradient accumulation simulates **262,144 tokens/step** during pretraining (`grad_accum_steps = 64`) and **64 conversations/step** during SFT (`grad_accum_steps = 16`).
- **Two-Stage 3B Token Pretraining**: Reaches **`3.3346` best validation loss** and **`0.2739` HellaSwag `acc_norm`** (approaching OpenAI's 124M baseline of `~3.297` val loss and `0.2955` HellaSwag on this evaluator).
- **Capacity-Matched SFT (`smol-smoltalk`)**: Filters out code, heavy LaTeX math, HTML, and persona bloat; masks user prompts (`ignore_index=-1`) so loss trains **only** on assistant turns + `<|endoftext|>`; drops assistant validation loss from **`2.5871` (PPL `13.29`)** to **`1.6841` (PPL `5.39`)** while actually *improving* HellaSwag retention (`0.2738` -> `0.2757`).
- **Production-Style Tooling**: Memory-mapped `.npy` data streaming, exact mid-run checkpoint resume (model, optimizer, step, shard, and cursor), UTF-8 incremental streaming CLI (`generate.py` and `chat.py`), and FP16 weight export (`export_weights.py`).

---

## Model Architecture & Optimizations

```mermaid
flowchart TB
    IDX["Input Token IDs (B, T)"] --> WTE["Token Embedding wte (50304 x 768)"]
    POS["Positions 0..T-1 (T)"] --> WPE["Position Embedding wpe (1024 x 768)"]
    WTE --> ADD["tok_emb + pos_emb (B, T, 768)"]
    WPE --> ADD

    subgraph BLOCK["Transformer Block x 12 (Pre-LN)"]
        direction TB
        LN1["LayerNorm (768)"] --> ATTN["CausalSelfAttention (12 heads x 64, SDPA FlashAttention)"]
        ATTN --> RES1["Residual Add: x + attn(ln_1(x))"]
        RES1 --> LN2["LayerNorm (768)"]
        LN2 --> MLP["MLP: Linear(768->3072) -> GELU(tanh) -> Linear(3072->768)"]
        MLP --> RES2["Residual Add: x + mlp(ln_2(x))"]
    end

    ADD --> BLOCK
    BLOCK --> LNF["Final LayerNorm (768)"]
    LNF --> LMHEAD["lm_head (768 -> 50304, no bias, weight-tied with wte)"]
    LMHEAD --> LOGITS["Next-Token Logits (B, T, 50304)"]
```

### Architecture Specifications

| Component | Setting | Notes |
| --- | --- | --- |
| **Layers (`n_layer`)** | `12` | Pre-LayerNorm decoder blocks |
| **Attention Heads (`n_head`)** | `12` | `head_size = 64` (`768 / 12`) |
| **Embedding Width (`n_embd`)** | `768` | MLP expands `4x` to `3072` with `GELU(approximate='tanh')` |
| **Context Window (`block_size`)** | `1024` | Learned positional embeddings (`wpe`) |
| **Vocabulary Size (`vocab_size`)** | `50304` | GPT-2 BPE (`50257` real tokens) padded to a multiple of `128` |
| **Total Parameters** | `124,475,904` | vs `124,439,808` unpadded (`wte` & `lm_head` share weights) |

### Key Performance & Stability Engineering

1. **Tensor Core Vocabulary Padding (`50257` -> `50304`)**: Pads the embedding/output matrix width by just 47 unused token rows (`+36,096` parameters) so `lm_head` dimensions align cleanly with GPU Tensor Core tiles (`128 x 393`). During inference (`generate.py`, `chat.py`, `sft_gpt2.py`), logits `[:, 50257:]` are masked to `-inf` so dummy tokens can never be sampled.
2. **FlashAttention via `F.scaled_dot_product_attention(..., is_causal=True)`**: Avoids materializing the full `(B, nh, T, T)` attention matrix in GPU memory, cutting VRAM usage and speeding up training/inference.
3. **Mixed Precision (`bfloat16` + TF32)**: Uses `torch.set_float32_matmul_precision('high')` and `torch.autocast(..., dtype=torch.bfloat16)` during forward/loss computation.
4. **Weight Tying**: `self.transformer.wte.weight = self.lm_head.weight` ties input token embeddings and the output projection matrix, saving ~38.6M parameters and improving generalization.
5. **Depth-Scaled Residual Initialization**: Output projections (`attn.c_proj` and `mlp.c_proj`) carry `NANOGPT_SCALE_INIT = 1`, rescaling initialization standard deviation by $1 / \sqrt{2 \cdot n\_layer}$ (`0.02 / sqrt(24)`) to prevent residual stream variance from growing with depth.
6. **Selective Weight Decay & Fused AdamW**: `configure_optimizers` applies `weight_decay` only to `2D+` weight tensors/embeddings (excluding `1D` biases and LayerNorm parameters) and automatically enables `fused=True` AdamW when running on CUDA.
7. **Gradient Accumulation & DDP Sync Skipping**: In multi-GPU mode, `model.require_backward_grad_sync` is disabled on intermediate micro-steps and triggered only on the final micro-step of each optimizer update.

---

## 3-Stage Training Pipeline & Results

```mermaid
flowchart LR
    S1DATA["FineWeb-Edu 1B (fineweb_edu_1B.py)"] --> S1["Stage 1 Pretrain (section3/train_gpt2.py) - ~1B tokens, max_lr 6e-4"]
    S1 --> CKPT1["log_fineweb1B/model_latest.pt (val 3.5750, HellaSwag 0.2617)"]
    S2DATA["FineWeb-Edu +2B (fineweb_edu_2B.py) - sample/10BT"] --> S2["Stage 2 Continued Pretrain (train_gpt2.py) - +2B tokens, max_lr 2.5e-4"]
    CKPT1 --> S2
    S2 --> CKPT2["log_fineweb1B_stage2/model_latest.pt (val 3.3346, HellaSwag 0.2739)"]
    SFTDATA["Curated smol-smoltalk (prepare_sft.py) - CSR tokens + mask"] --> S3["Stage 3 SFT (sft_gpt2.py) - 2 epochs, max_lr 5e-5"]
    CKPT2 --> S3
    S3 --> CKPT3["log_sft_smoltalk/model_best.pt (assistant val 1.6841, PPL 5.39)"]
    CKPT3 --> CHAT["chat.py / export_weights.py"]
```

### Pretraining Curves (3B Cumulative Tokens)

![GPT-2 124M 3B Token Pretraining Curves](assets/training_curves_3B.png)

### Stage 1: Pretraining on ~1B FineWeb-Edu Tokens

- **Data Script**: [`fineweb_edu_1B.py`](fineweb_edu_1B.py) (`codelion/fineweb-edu-1B` -> `edu_fineweb1B/`, `uint16` shards of `10M` tokens, shard `0` held out as validation).
- **Training Script**: [`section3/train_gpt2.py`](section3/train_gpt2.py) -> outputs to `log_fineweb1B/`.
- **Schedule**: `total_batch_size = 262,144` (`B = 4`, `T = 1024`, `grad_accum_steps = 64`), `max_lr = 6e-4`, `min_lr = 6e-5`, 5% linear warmup + cosine decay, `weight_decay = 0.1`, grad clip `1.0`, `3,776` steps (`0..3775`).
- **Observed Results** (`log_fineweb1B/log.txt`):
  - **Validation Loss**: `10.9409` (step `0`) -> **`3.5750`** (step `3775`)
  - **HellaSwag (`acc_norm`)**: `0.2421` (step `0`) -> **`0.2617`** (step `3775`)

### Stage 2: Continued Pretraining on +2B Tokens (3B Cumulative)

- **Data Script**: [`fineweb_edu_2B.py`](fineweb_edu_2B.py) downloads 3 parquet files (`sample/10BT/000_00000.parquet` .. `002_00000.parquet`) from `HuggingFaceFW/fineweb-edu`, writes **200 fresh training shards** (`2.0B` tokens) to `edu_fineweb_stage2/`, and copies Stage 1's `edufineweb_val_000000.npy` so validation loss remains directly comparable.
- **Training Script**: [`train_gpt2.py`](train_gpt2.py) -> initializes weights from `log_fineweb1B/model_latest.pt` with fresh AdamW state and writes checkpoints/logs to `log_fineweb1B_stage2/`.
- **Schedule**: `total_batch_size = 262,144` (`B = 4`, `T = 1024`, `grad_accum_steps = 64`), `max_lr = 2.5e-4`, `min_lr = 2.5e-5`, `warmup_steps = 381` (5% of `7,629` steps), cosine decay, `weight_decay = 0.1`, grad clip `1.0`, `7,629` steps (`0..7628`).
- **Observed Results** (`log_fineweb1B_stage2/log.txt`):
  - **Train Loss**: `3.5060` (step `0`) -> `3.3043` (step `7628`)
  - **Validation Loss**: `3.5749` (step `0`) -> **`3.3346`** best (step `7500`) / `3.3347` (step `7628`)
  - **HellaSwag (`acc_norm`)**: `0.2621` (step `0`) -> **`0.2739`** (step `7628`)

### Stage 3: Supervised Fine-Tuning (SFT) on Curated `smol-smoltalk`

![GPT-2 124M Supervised Fine-Tuning Curves](assets/sft_curves.png)

- **Data Curation (`prepare_sft.py`)**:
  - Selects high-signal conversational, Q&A, rewriting, and summarization subsets from `HuggingFaceTB/smol-smoltalk` with per-source caps tailored for a prose-pretrained 124M model:
    - `smol-magpie-ultra-short` (cap `45,000` train / `1,000` val), `openhermes-50k` (`20,000` / `400`), `smol-summarize-20k` (`10,000` / `250`), `smollm-rewrite-30k` (`7,000` / `200`), `everyday-conversations` (`5,000` / `200`), `explore-instruct-rewriting` (`3,000` / `100`), plus alias safety nets (`smol-rewrite`, `smol-summarize`).
  - Filters out code snippets (```` ``` ````, `def `, `class `, `#include`, `public static`, `function ...()`), heavy LaTeX math (`\frac`, `\begin{`, `\sqrt`, `\sum`, `\int`, `$$`), HTML tags, unusual persona system prompts, short assistant answers (`<3` tokens/turn or `<8` total), and conversations exceeding `1024` tokens.
  - Folds task-specific system prompts into turn 0's user message and formats dialogues with standard GPT-2 tokens:
    ```text
    ### User:
    {user_message}

    ### Assistant:
    {assistant_response}<|endoftext|>
    ```
  - Writes compact CSR `.npy` arrays (`train_tokens.npy`, `train_mask.npy`, `train_offsets.npy`, `val_*`, `meta.json`) into `sft_smoltalk/`.
- **SFT Training (`sft_gpt2.py`)**:
  - Initializes from `log_fineweb1B_stage2/model_latest.pt`.
  - Masks all user prompts, headers, and padding tokens with `-1` (`ignore_index=-1`) so cross-entropy loss trains **only on assistant responses + `<|endoftext|>`**.
  - Uses **dynamic right-padding** rounded up to multiples of `8` (up to `1024`) and **exact token-weighted gradient accumulation** across `64` conversations/step (`B = 4`, `grad_accum_steps = 16`).
  - Trains for `2` epochs (`steps_per_epoch = 1,312`, `max_steps = 2,624`, steps `0..2623`) with `max_lr = 5e-5`, `min_lr = 5e-6`, `warmup_steps = 131`, and lighter `weight_decay = 0.01`.
- **Observed Results** (`log_sft_smoltalk/log.txt`):
  - **Assistant-Only Train Loss**: `2.5161` (step `0`) -> `1.6080` (step `2623`)
  - **Assistant-Only Validation Loss**: `2.5871` (PPL `13.29`, step `0`) -> **`1.6841`** (PPL **`5.39`**, step `2623`)
  - **HellaSwag Retention (`acc_norm`)**: `0.2738` (step `0`) -> **`0.2757`** (step `2623`) — zero degradation in commonsense reasoning

### Summary Benchmark Progression

| Stage | Cumulative Tokens / Epochs | Best Val Loss | HellaSwag (`acc_norm`) | Checkpoint |
| --- | --- | --- | --- | --- |
| Random Initialization | `0` | `10.9409` | `0.2421` (`0.2500` random chance) | — |
| **Stage 1 Pretrain** | `~1.0B` tokens (`3,776` steps) | `3.5750` | `0.2617` | `log_fineweb1B/model_latest.pt` |
| **Stage 2 Pretrain** | `~3.0B` tokens (`+7,629` steps) | **`3.3346`** | **`0.2739`** | `log_fineweb1B_stage2/model_latest.pt` |
| **Stage 3 SFT** | `2` epochs (`2,624` steps) | **`1.6841`** *(assistant-only, PPL `5.39`)* | **`0.2757`** | `log_sft_smoltalk/model_best.pt` |
| *OpenAI GPT-2 124M (Reference)* | *~100B+ tokens (WebText)* | *~3.297* | *`0.2955` (`hellaswag.py`)* | *HuggingFace `gpt2`* |

---

## Repository Structure

```text
gpt-2-124M/
├── train_gpt2.py            # Stage 2 continued pretraining (+2B tokens -> 3B total, auto-resume, DDP)
├── fineweb_edu_1B.py        # Downloads & tokenizes ~1B FineWeb-Edu tokens into edu_fineweb1B/
├── fineweb_edu_2B.py        # Downloads & tokenizes 2.0B fresh FineWeb-Edu tokens into edu_fineweb_stage2/
├── fineweb.py               # Optional 10BT FineWeb-Edu shard builder (sample-10BT -> edu_fineweb10B/)
├── prepare_sft.py           # Curates, filters, masks, and packs smol-smoltalk into sft_smoltalk/
├── sft_gpt2.py              # Stage 3 SFT script (assistant-only loss, dynamic padding, best checkpointing)
├── generate.py              # Streaming base-model text completion CLI
├── chat.py                  # Interactive multi-turn conversational CLI for SFT checkpoints
├── hellaswag.py             # HellaSwag dataset loader, prompt renderer, and standalone evaluator
├── export_weights.py        # Exports log_sft_smoltalk/model_best.pt to FP16 (gpt2_124m_sft_fp16.pt)
├── assets/
│   ├── training_curves_3B.png  # Stage 1 + Stage 2 pretraining loss & HellaSwag progression plot
│   └── sft_curves.png          # SFT assistant loss, perplexity, & HellaSwag retention plot
├── section1/
│   └── train_gpt2.py        # Step 1: Core GPT-2 architecture, HF weight loader, & tiny Shakespeare test
├── section2/
│   └── train_gpt2.py        # Step 2: Throughput optimization (FlashAttention, vocab 50304, bf16, TF32, compile)
└── section3/
    └── train_gpt2.py        # Step 3: Full Stage 1 pretraining loop (DDP, FineWeb-Edu 1B, HellaSwag eval)
```

> **Note:** Training logs, checkpoints (`log_fineweb1B/`, `log_fineweb1B_stage2/`, `log_sft_smoltalk/`), and local `.venv/` are excluded via `.gitignore`.

---

## Environment Setup

Tested on **Python 3.14**, **PyTorch 2.11.0+cu128**, `tiktoken 0.14.0`, `numpy 2.5.5`, `datasets 5.2.0`, and `transformers 5.24.0`.

```bash
# 1. Clone the repository
git clone https://github.com/OneDev-Harsh/gpt2-124M.git
cd gpt2-124M

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 3. Install PyTorch with CUDA support (adjust CUDA index for your GPU)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 4. Install remaining dependencies
pip install numpy tiktoken datasets transformers tqdm requests
```

---

## How to Reproduce the Full Pipeline

### 1. Prepare Pretraining Data

```bash
# Step A: Download and tokenize ~1B tokens into edu_fineweb1B/ (~2 GB disk)
python fineweb_edu_1B.py

# Step B: Download 3 sample/10BT parquet files and tokenize 2.0B fresh tokens into edu_fineweb_stage2/
# (Also copies edu_fineweb1B/edufineweb_val_000000.npy for consistent validation comparison)
python fineweb_edu_2B.py
```

*(Optional)* If you want to tokenize the full 10B-token FineWeb-Edu sample (`sample-10BT`), run `python fineweb.py` (writes 100M-token shards into `edu_fineweb10B/`).

### 2. Run Pretraining (Stage 1 & Stage 2)

```bash
# Stage 1 (~1B tokens -> saves checkpoints & log to log_fineweb1B/)
python section3/train_gpt2.py

# Stage 2 (+2B tokens initialized from log_fineweb1B/model_latest.pt -> saves to log_fineweb1B_stage2/)
# Automatically resumes from log_fineweb1B_stage2/model_latest.pt if interrupted!
python train_gpt2.py
```

**Multi-GPU DDP Launch (e.g., 8 GPUs):**
```bash
torchrun --standalone --nproc_per_node=8 section3/train_gpt2.py
torchrun --standalone --nproc_per_node=8 train_gpt2.py
```

### 3. Prepare & Run Supervised Fine-Tuning (SFT)

```bash
# Curate, filter, and pack HuggingFaceTB/smol-smoltalk into sft_smoltalk/
python prepare_sft.py

# Fine-tune Stage 2 checkpoint for 2 epochs -> saves model_best.pt & model_latest.pt in log_sft_smoltalk/
python sft_gpt2.py
```

**Multi-GPU SFT Launch:**
```bash
torchrun --standalone --nproc_per_node=8 sft_gpt2.py
```

---

## Inference, Chat & Weight Export

### Base Model Text Completion (`generate.py`)

Streams token-by-token completions from a pretraining checkpoint (auto-detects `log/model_latest.pt`, `log_fineweb1B_stage2/model_latest.pt`, or newest `log*/*.pt`):

```bash
python generate.py --ckpt log_fineweb1B_stage2/model_latest.pt --max_new_tokens 150 --temp 0.8 --top_k 50
```

| Flag | Default | Description |
| --- | --- | --- |
| `--ckpt` | Auto-detect | Path to `.pt` checkpoint |
| `--max_new_tokens` | `150` | Maximum tokens to generate per prompt |
| `--temp` | `0.8` | Sampling temperature (`0` for greedy decoding) |
| `--top_k` | `50` | Top-k sampling cutoff |
| `--seed` | `None` | Optional random seed for reproducible output |

### Multi-Turn Assistant Chat (`chat.py`)

Interactive terminal assistant for SFT checkpoints (auto-detects `log_sft_smoltalk/model_best.pt`) with rolling context management inside `block_size = 1024`, top-k + nucleus (`top_p`) sampling, and sign-aware repetition penalty:

```bash
python chat.py --ckpt log_sft_smoltalk/model_best.pt --temp 0.65 --top_k 40 --top_p 0.90 --rep_penalty 1.15
```

| Flag | Default | Description |
| --- | --- | --- |
| `--ckpt` | Auto-detect `model_best.pt` | Path to SFT `.pt` checkpoint |
| `--max_new_tokens` | `200` | Maximum tokens per assistant reply |
| `--temp` | `0.65` | Sampling temperature (`0` for greedy) |
| `--top_k` | `40` | Top-k cutoff (`0` to disable) |
| `--top_p` | `0.90` | Nucleus top-p cutoff (`1.0` to disable) |
| `--rep_penalty` | `1.15` | Repetition penalty (`>1.0` discourages loops) |
| `--single_turn` | `False` | Disable multi-turn memory (fresh context every prompt) |
| `--seed` | `None` | Optional random seed |

**In-Chat Commands:** `/clear` (or `/reset`), `/history`, `/temp <val>`, `/rep <val>`, `/quit` (or `/exit`).

### Standalone HellaSwag Evaluation (`hellaswag.py`)

Evaluate any HuggingFace GPT-2 checkpoint (`gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl`) on the 10,042 HellaSwag validation examples:

```bash
python hellaswag.py -m gpt2 -d cuda
```

### FP16 Export (`export_weights.py`)

Strips optimizer state, `_orig_mod.` compile prefixes, and legacy `.attn.bias` buffers, casts weights to FP16, and saves a compact inference file (`gpt2_124m_sft_fp16.pt`):

```bash
python export_weights.py
```

---

## Checkpoint Format & Auto-Resume

- **Pretraining (`log_fineweb1B_stage2/model_latest.pt` & `model_XXXXX.pt`)**: Stores `'model'`, `'optimizer'`, `'config'`, `'step'`, `'val_loss'`, `'train_shard'`, and `'train_pos'`. Restarting `train_gpt2.py` automatically resumes at `step + 1` from the exact shard and token offset.
- **SFT (`log_sft_smoltalk/model_latest.pt`)**: Stores `'model'`, `'optimizer'`, `'config'`, `'step'`, `'val_loss'`, `'best_val_loss'`, `'train_epoch'`, `'train_cursor'`, and `'sft_template'`. Restarting `sft_gpt2.py` resumes mid-epoch seamlessly.
- **SFT Best (`log_sft_smoltalk/model_best.pt`)**: Lightweight inference/export checkpoint saved whenever validation loss improves (`step > 0`), omitting optimizer buffers.

---

## Acknowledgments

- Architecture and training recipe inspired by Andrej Karpathy's **[nanoGPT](https://github.com/karpathy/nanoGPT)** and **Let's reproduce GPT-2 (124M)**.
- Pretraining corpora from **[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)** (`HuggingFaceFW/fineweb-edu` & `codelion/fineweb-edu-1B`).
- Supervised fine-tuning data from HuggingFaceTB's **[smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)**.
- Commonsense evaluation via **[HellaSwag](https://github.com/rowanz/hellaswag)** (`Rowan/hellaswag`).
