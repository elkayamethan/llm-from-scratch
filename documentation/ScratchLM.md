# ScratchLM
> A 780M-parameter LM built and trained from scratch.

## Architecture
ScratchLM is a decoder-only causal language model, in a nutshell:

| | |
|---|---|
| Layers | 40 |
| Width | 1,280 |
| Query heads / KV heads | 20 / 5 |
| Head dimension | 64 |
| FFN | SwiGLU with hidden width 3,584 |
| Context | 4,096 tokens |
| Tokenizer | GPT-2 BPE (tiktoken's `gpt2`) |
| Vocabulary | 50,304 embedding rows (after padding to a multiple of 64) |
| Positions | split-half RoPE on `q` and `k` in every layer, θ = 10,000 |
| Normalization | RMSNorm with eps = 1e-6, applied before attention and the FFN in every block, per head on `q` and `k` (QK-norm), and also once at the end |
| Biases | None |
| Output head | Tied to the token embedding |
| Parameters | 778,840,320 |

### Tokenizer and Token embeddings
- **The tokenizer:** GPT-2 BPE (tiktoken's `gpt2`), with a vocabulary size of 50,257.
- **Padding:** `vocab_size` for embedding purposes is chosen as the smallest multiple of 64 that is larger than the tokenizer's vocabulary size, which comes out to `50,304`, reason being so that GEMM has a tensor-core friendly width.
- **Unused tokens:** the padded tokens are never trained (no input ever uses them) and during the forward pass the logits are cut down (`logits[..., :tokenizer_vocab_size]`).
- `nn.Embedding(vocab_size, embedding_dim)`: handles token embeddings and has 64.4M parameters.

### The transformer block
> Architecturaly - it is Qwen3's block.

```
x ─┬─ RMSNorm ─ GroupedQueryAttention ─(+)─┬─ RMSNorm ─ SwiGLU ─(+)─>
   └────────────────────────────────────┘  └─────────────────────┘
```

- **Shape:** width is 1280, 20 query heads, 5 KV heads, and SwiGLU's hidden width is 3584.
- **Parameters:** 17,861,248 (4,096,128 for attention, 13,762,560 for SwiGLU, 2,560 for pre-norms).

### Grouped-Query Attention
> Causal grouped-query attention without biases, with QK-norm and RoPE (for q,k). Grouped attention is calculated via one of the following implementations (both mathematically equivalent): `manual` where the context vectors are computed manually (GQA from scratch, implemented mainly for learning purposes), and `sdpa` which uses PyTorch's `F.scaled_dot_product_attention` (used in the actual training since it is highly optimized).

**Grouped:** `W_k , W_v`'s out_features are `head_dim * num_kv_heads` (instead of embedding_dim, as it is in multi-head attention), and, in the `manual` path, before computing attention we expand the keys and values with `.repeat_interleave(...)`, so each contiguous group of query heads will be assigned to the same keys and values - matching `sdpa`.

**QK-norm:** each GQA layer gets two learned 64-vectors via RMSNorm, one for queries and one for keys (shared by all heads), normalizing the queries and keys helps bound the attention scores (logits), normalization happens just before the queries and keys are inputted to `RoPE`.

**RoPE:** encodes relative position, uses split-half layout (feature `i` with feature `i + 32`). At position `m`, with frequencies `omega_i = 10000^(-2i/64)` for `i = 0,...,31`, we rotate like so: 
```
x1' = x1 * cos(m * omega) - x2 * sin(m * omega)  ,  x1 = x[..., :32]
x2' = x2 * cos(m * omega) + x1 * sin(m * omega)  ,  x2 = x[..., 32:]
```

### SwiGLU (FFN)
```
SwiGLU(x) = down_proj(silu(gate_proj(x)) * up_proj(x))

gate_proj, up_proj: 1,280 -> 3,584
down_proj: 3,584 -> 1,280
```

### RMSNorm
```
y = x / sqrt(mean(x^2, dim=-1) + 1e-6) * γ
```
- Four instances per transformer block (`attention_norm`, `ff_norm`, `q_norm`, `k_norm`) plus `final_norm`.

### Output head
- `self.out = nn.Linear(1280, 50304, bias=False)`, with `self.out.weight = self.token_embedding.weight`.
- The weight tying saves 64.4M parameters, and makes the input and output representations of a token the same vector.

### Initialization
1. Every `Linear` and `Embedding` weight is drawn from N(0, 0.02).
2. `attention.final_proj` and `ff.down_proj` are re-drawn with std `0.02 / sqrt(2*40)`.
3. Every RMSNorm scale is set to 1.

- **At initialization:** step 0 loss was measured to be 11.0826 (expected: ln(50257) + 0.5*Var(logits) = 11.0809).

## Pretraining
ScratchLM was pretrained on 30B tokens of the [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) dataset (specifically, from its 100BT sample), for one epoch, on one 8xH100 GPU node.

### Data
#### Preparing the data
```bash
prepare-fineweb-edu --sample 100BT --max-train-tokens 30000000000 --out-dir datasets/fineweb-edu-100bt-30b
```

- **Source:** `HuggingFaceFW/fineweb-edu` - English educational web text (filtered by an 'educational' classifier).
- **Tokenization:** tiktoken's `gpt2`, ids are stored as uint16, each document is followed by an EOT.
- **Split:** documents go into `val.bin` until it has >= 100M tokens, then every document goes into `train.bin` until it has >= 30B tokens.

#### Using the data
- **Windows:** [`PretrainingDataset`](../src/data/dataset.py) cuts every file into windows with context (and stride) of 4,096, with no overlap - the last target of window `i` is the first input of window `i + 1`.
- **Order:** [`ResumableSampler`](../src/data/sampler.py) draws one permutation of all of the windows, rank `r` then takes positions `r, r+8, r+16, ...`

### Optimization
#### Batching
Each optimizer step is comprised of 8 accumulation steps per GPU, each with a micro-batch of 4 windows (16,384 tokens), across 8 GPUs, which comes out to **1,048,576 tokens per optimizer step**, accumulation is necessary because of memory constraints of the H100.

#### Loss
The loss of a step is the cross-entropy averaged over all 1,048,576 (input, target)s in it.

#### Optimizer
The optimizer used is PyTorch's AdamW, with the following hyperparameters:

- **Betas:** (0.9, 0.95) 
- **Eps:** 1e-8.
- **Weight decay:** 0.1, applied to all tensors except for the RMSNorm scales.

#### Learning rate
1. **Warmup:** for the first 1,000 steps, the learning rate warms up linearly:

    `lr(s) = 3e-4 * (s+1) / 1000`
2. **Cosine decay:** after warmup, learning rate decays all the way to 1/10th of its peak:

    `lr(s) = 3e-5 + 0.5*(3e-4 - 3e-5)*(1 + cos(pi * (s - 1000) / 27610))`

    
    | Step | 0 | 999 | 5,000 | 10,000 | 14,805 | 20,000 | 25,000 | 28,609 |
    |---|---|---|---|---|---|---|---|---|
    | LR | 3.0e-7 | 3.0e-4 | 2.86e-4 | 2.35e-4 | 1.65e-4 | 8.98e-5 | 4.12e-5 | 3.0e-5 |

#### Gradient clipping
On every optimizer step the (L2) norm over all gradients is calculated, and if it exceeds 1 - the gradients are normalized to 1.

- **Practically:** clipping happened on 592 steps - 584 of them during the warmup, and for the last time at step 2,470.
- **Note:** Since the optimizer we use is AdamW - clipping mainly make sures that there is a limit to how much each step can affect the moments, the effect on the update is 'weaker' than it would have been under, say, SGD (since AdamW divides the update by the square root of the second moment).

### Evaluation during training
- **Frequency:** evaluation on the validation and training sets happened every 250 steps starting from step 0, and at the final step.
- **Subset:** every evaluation scored only the first 256 windows of the validation and training splits, hence the training subset for the evaluation included windows that also appeared during training, only validation is truly held-out, these windows were introduced in the order of the permutation that was drawn - see the following table:

    | Step | Share of training subset already seen |
    |---:|---:|
    | 0 | 0% |
    | 250 | 2.3% |
    | 1,000 | 5.9% |
    | 2,000 | 9.8% |
    | 4,000 | 16.0% |
    | 7,000 | 30.1% |
    | 10,000 | 41.0% |
    | 14,000 | 57.0% |
    | 20,000 | 74.2% |
    | 28,610 | 100% |
- **Loss curves:** The following table describe the validation and training losses per token:
    
    | Step | Tokens (B) | LR | val | train | step_loss |
    |---:|---:|---:|---:|---:|---:|
    | 0 | 0.00 | 3.0e-7 | 11.0826 | 11.0831 | ------- |
    | 250 | 0.26 | 7.5e-5 | 5.7846 | 5.7482 | 5.7318 |
    | 500 | 0.52 | 1.5e-4 | 4.8096 | 4.7878 | 4.7556 |
    | 1,000 | 1.05 | 3.0e-4 | 3.7934 | 3.7845 | 3.7569 |
    | 1,500 | 1.57 | 3.0e-4 | 3.3884 | 3.3918 | 3.3388 |
    | 2,000 | 2.10 | 3.0e-4 | 3.2149 | 3.2175 | 3.1757 |
    | 3,000 | 3.15 | 3.0e-4 | 3.0433 | 3.0448 | 3.0132 |
    | 4,000 | 4.19 | 2.9e-4 | 2.9516 | 2.9525 | 2.9192 |
    | 5,000 | 5.24 | 2.9e-4 | 2.8906 | 2.8845 | 2.8591 |
    | 7,500 | 7.86 | 2.6e-4 | 2.7927 | 2.7804 | 2.7728 |
    | 10,000 | 10.49 | 2.4e-4 | 2.7325 | 2.7175 | 2.7107 |
    | 12,500 | 13.11 | 2.0e-4 | 2.6840 | 2.6711 | 2.6590 |
    | 15,000 | 15.73 | 1.6e-4 | 2.6478 | 2.6364 | 2.6162 |
    | 17,500 | 18.35 | 1.2e-4 | 2.6178 | 2.6029 | 2.6116 |
    | 20,000 | 20.97 | 9.0e-5 | 2.5907 | 2.5744 | 2.5766 |
    | 22,500 | 23.59 | 6.1e-5 | 2.5707 | 2.5532 | 2.5608 |
    | 25,000 | 26.21 | 4.1e-5 | 2.5546 | 2.5370 | 2.5451 |
    | 27,500 | 28.84 | 3.1e-5 | 2.5451 | 2.5274 | 2.5268 |
    | **28,610** | **30.00** | 3.0e-5 | **2.5422** | 2.5233 | 2.5160 |

    **Note:** `step_loss` is the mean of the loss of the last 10 steps.

### Gradient norm
Global L2 norm throughout the run (before potentially clipping):

| Steps | LR | Median | p5–p95 | Max | Steps clipped |
|---|---|---:|---:|---:|---:|
| 0–9 | <= 3.0e-6 | 19.18 | 9.88–21.15 | 21.15 | 10 of 10 |
| 10–99 | <= 3.0e-5 | 2.81 | 1.72–5.81 | 8.67 | 90 of 90 |
| 100–499 | <= 1.5e-4 | 1.53 | 1.06–2.20 | 4.07 | 391 of 400 |
| 500–999 | <= 3.0e-4 | 0.641 | 0.333–1.558 | 5.11 | 93 of 500 |
| 1,000–1,999 | 3.0e-4 | 0.217 | 0.167–0.349 | 3.30 | 7 |
| 2,000–4,999 | 3.0e-4–2.9e-4 | 0.141 | 0.126–0.172 | 1.23 | 1 |
| 5,000–9,999 | 2.9e-4–2.4e-4 | 0.131 | 0.122–0.145 | 0.333 | 0 |
| 10,000–14,999 | 2.4e-4–1.6e-4 | 0.141 | 0.131–0.153 | 0.205 | 0 |
| 15,000–19,999 | 1.6e-4–9.0e-5 | 0.146 | 0.138–0.157 | 0.173 | 0 |
| 20,000–24,999 | 9.0e-5–4.1e-5 | 0.149 | 0.143–0.157 | 0.445 | 0 |
| 25,000–28,609 | 4.1e-5–3.0e-5 | 0.151 | 0.146–0.159 | 0.190 | 0 |

### Precision
- **fp32:** weights, gradients, AdamW moments, the residual stream and cross-entropy, RMSNorm and RoPE internal computations (their results are returned as their input's data type).
- **bf16 (autocast):** linear layers and attention.
- **TF32:** fp32 matmuls outside of autocast (`torch.set_float32_matmul_precision("high")`).

## Supervised Fine-Tuning (ScratchLM-Instruct)
I also created an instruction-tuned variant of ScratchLM (ScratchLM-Instruct), using SFT for 3 epochs of the [TuluTalk](https://huggingface.co/datasets/aladinDJ/tulutalk-annotated) dataset, starting with the weights of the final pretraining checkpoint and a new AdamW.

### Data
#### Preparing the data
```bash
prepare-tulutalk
```

- **Source:** `aladinDJ/tulutalk-annotated` - a mixture of 808,322 chat conversations, rendered in `ChatML` format (by the preparation script, the source itself stores messages as lists of {role, content}).
- **Tokenization:** same as the base ScratchLM, with two added tokens: `<|im_start|>` and `<|im_end|>`, which take ids 50,257 and 50,258, which already existed as [padding](#tokenizer-and-token-embeddings).
- **Split:** some conversations share their first user message with others, so to make sure there is no leakage from the training split to the validation split - for each conversation, we take the first 8 bytes of the sha256 of the first user message and select those where it satisfies `mod 1000 < 5` to `val.bin`, the rest of the conversations go into `train.bin` (0.5% of the conversations go into validation (4,126,155 tokens), 99.5% go into training (822,682,802 tokens)).
- **Supervised tokens:** when calculating the loss over a batch from a specific split, some tokens shouldn't be taken into account (user prompts, system prompts, `<im_start>`, ...), hence alongside the splits we also output `val_mask.bin` and `train_mask.bin`, where for each token in each split: 1 denotes a supervised token and 0 an unsupervised token (599,385,793 supervised tokens in training, 3,084,148 supervised tokens in validation).

#### Using the data
[`SFTDataset`](../src/data/dataset.py) builds the windows upon construction:

- **Fitting:** Some conversations are longer than the context window allows, so each such conversation is cut to the end of its last supervised span of tokens such that the total number of tokens is <= 4,097 (including a closing EOT), this ensures that the conversation still ends on a whole answer, practically - 9,126 conversations were cut and 1,789 conversations were dropped (since a valid cut could not be made) out of the total 808,322 conversations.
- **Packing:** Most conversations don't come close to filling a whole window, and so we pack them together "best-fit decreasing" - conversations are sorted longest-first and are placed into the open window with the least room that fits them, a new window is created when a conversation does not fit in any existing one. 
- **Supervision mask:** For each label (window[1:]) we also apply the mask (`val_mask` / `train_mask`) such that each unsupervised token in it gets `-100` (PyTorch's cross-entropy `ignore_index`).

#### Document Causal mask
Because we [packed](#using-the-data-1) multiple conversations into the same window, under an ordinary causal mask - every token would attend to tokens that are in conversations that were packed before it. So during each forward pass of the model we build a mask that lets the token in index `i` attend to the one in index `j` only if `j <= i` and they are **in the same document** (assigning each token to a document is calculated by seeing how many EOTs are present before that token), and we wire it to every GQA block, its usage inside GQA is similar to that of an ordinary causal mask (set the attention scores to `-inf` where the mask prohibits attention).

- **Positions:** no position reset is needed since RoPE scores already depend only on relative positions, and nothing else in the model uses the absolute positions of the tokens in the window.

### Optimization
#### Batching
Each optimizer step is comprised of 4 windows per GPU (16,384 tokens), with no accumulation, across 8 GPUs, which comes out to **131,072 tokens per optimizer step**.

#### Loss
The loss of a step is the cross-entropy averaged only over the [supervised tokens](#using-the-data-1).

#### Optimizer
Like [pretraining](#pretraining), the optimizer used is PyTorch's AdamW, with the following hyperparameters:

- **Betas:** (0.9, 0.95) (matching pretraining).
- **Eps:** 1e-8 (matching pretraining).
- **Weight decay:** None (matching the TuluTalk paper's recipes).

#### Learning rate
1. **Warmup:** for the first 500 steps, the learning rate warms up linearly:

    `lr(s) = 1e-4 * (s+1) / 500`
2. **Cosine decay:** after warmup, learning rate decays all the way to 1/10th of its peak:

    `lr(s) = 1e-5 + 0.5*(1e-4 - 1e-5)*(1 + cos(pi * (s - 500) / 16954))`

    
    | Step | 0 | 499 | 5818 | 8977 | 11000 | 11636 | 15000 | 17453 |
    |---|---|---|---|---|---|---|---|---|
    | LR | 2.0e-7 | 1.0e-4 | 7.99e-5 | 5.50e-5 | 3.85e-5 | 3.37e-5 | 1.46e-5 | 1.0e-5 |

#### Gradient clipping
Global norm is clipped at 1.0, matching [pretraining](#gradient-clipping).

- **Practically:** clipping happened on 24 steps - 19 of them during the warmup, and for the last time at step 15,239.

### Evaluation during training
- **Frequency:** evaluation on the validation and training sets happened every 1000 steps starting from step 0, and at the final step.
- **Subset:** every evaluation scored only the first 928 windows of the validation and training splits, hence - similar to pretraining - the training subset for the evaluation included windows that also appeared during training, only validation is truly held-out, see the following table:
    
    | Step | Mean times each window was trained on |
    |---:|---:|
    | 0 | 0 |
    | 1,000 | 0.16 |
    | 2,000 | 0.33 |
    | 3,000 | 0.50 |
    | 4,000 | 0.68 |
    | 5,000 | 0.86 |
    | 6,000 | 1.03 |
    | 8,000 | 1.37 |
    | 11,000 | 1.89 |
    | 12,000 | 2.06 |
    | 14,000 | 2.43 |
    | 17,454 | 3.00 |
- **Loss curves:** The following table describe the validation and training loss per supervised token:

    | Step | Epoch | LR | val | train | step_loss |
    |---:|---:|---:|---:|---:|---:|
    | 0 | 1 | 2.0e-7 | 1.8306 | 1.8406 | ------- |
    | 1,000 | 1 | 9.98e-5 | 0.9838 | 0.9564 | 0.9995 |
    | 2,000 | 1 | 9.83e-5 | 0.9185 | 0.8775 | 0.9213 |
    | 3,000 | 1 | 9.53e-5 | 0.8837 | 0.8268 | 0.8996 |
    | 4,000 | 1 | 9.09e-5 | 0.8582 | 0.7855 | 0.8693 |
    | 5,000 | 1 | 8.52e-5 | 0.8394 | 0.7565 | 0.8567 |
    | 6,000 | 2 | 7.86e-5 | 0.8253 | 0.7198 | 0.7471 |
    | 7,000 | 2 | 7.11e-5 | 0.8145 | 0.6983 | 0.7285 |
    | 8,000 | 2 | 6.31e-5 | 0.8043 | 0.6776 | 0.7331 |
    | 9,000 | 2 | 5.48e-5 | 0.7918 | 0.6538 | 0.7332 |
    | 10,000 | 2 | 4.65e-5 | 0.7818 | 0.6372 | 0.7224 |
    | 11,000 | 2 | 3.85e-5 | 0.7721 | 0.6175 | 0.7180 |
    | 12,000 | 3 | 3.11e-5 | 0.7820 | 0.5897 | 0.6140 |
    | 13,000 | 3 | 2.45e-5 | 0.7793 | 0.5731 | 0.6036 |
    | 14,000 | 3 | 1.89e-5 | 0.7756 | 0.5615 | 0.6083 |
    | 15,000 | 3 | 1.46e-5 | 0.7723 | 0.5512 | 0.6073 |
    | 16,000 | 3 | 1.16e-5 | 0.7696 | 0.5426 | 0.6043 |
    | 17,000 | 3 | 1.02e-5 | 0.7684 | 0.5377 | 0.6068 |
    | **17,454** | 3 | 1.0e-5 | **0.7677** | 0.5354 | 0.6024 |

    **Note:** `step_loss` is the mean of the loss of the last 100 steps.

### Gradient norm
Global L2 norm throughout the run (before potentially clipping):

| Steps | LR | Median | p5–p95 | Max | Steps clipped |
|---|---|---:|---:|---:|---:|
| 0–9 | <= 2.0e-6 | 3.18 | 2.20–3.63 | 3.65 | 10 of 10 |
| 10–99 | <= 2.0e-5 | 0.608 | 0.525–1.318 | 1.61 | 9 of 90 |
| 100–499 | <= 1.0e-4 | 0.525 | 0.469–0.596 | 0.674 | 0 of 400 |
| 500–999 | 1.0e-4 | 0.427 | 0.389–0.484 | 0.858 | 0 of 500 |
| 1,000–1,999 | 1.0e-4–9.8e-5 | 0.382 | 0.354–0.427 | 1.37 | 2 |
| 2,000–5,817 (rest of epoch 1) | 9.8e-5–8.0e-5 | 0.345 | 0.321–0.379 | 1.29 | 1 |
| 5,818–11,635 (epoch 2) | 8.0e-5–3.4e-5 | 0.340 | 0.318–0.366 | 1.30 | 1 |
| 11,636–17,453 (epoch 3) | 3.4e-5–1.0e-5 | 0.362 | 0.338–0.386 | 1.01 | 1 |

### Precision
Same as [Pretraining's precision](#precision).

## Evaluations
lm-eval 0.4.13, zero-shot, full sets, in fp32.

- **Note:** The "gap in SE" column in some of the following tables is the difference between the two models divided by `sqrt(SE1^2 + SE2^2)`.

### ScratchLM on HellaSwag
10,042 validation documents with 4 endings each.

| Model | Params | Pretraining tokens | `acc` | `acc_norm` | `acc_norm` - ScratchLM | Gap in SE |
|---|---|---|---|---|---|---|
| **ScratchLM** | 779M | 30B | 0.3771 | **0.4760** | ------- | ------- |
| Pythia-1B, `step143000` (final) | 1.01B | 300B | 0.3778 | 0.4716 | -0.0044 | 0.6 |
| Pythia-1B, `step14000` (mid-schedule) | 1.01B | 29.4B | 0.3169 | 0.3627 | -0.1133 | 16.4 |
| GPT-2 large | 774M | undisclosed | 0.3640 | 0.4535 | -0.0225 | 3.2 |
| Qwen3-0.6B-Base | 0.6B | 36T | 0.4100 | 0.5375 | +0.0615 | 8.7 |

**ScratchLM ties Pythia-1B's final checkpoint (0.4760 vs 0.4716, 0.6 SE) with a tenth of its pretraining in tokens, and beats GPT-2 large (+3.2 SE). Qwen3-0.6B-Base (trained on ~1200x more tokens) clearly wins (+0.062, 8.7 SE).**

### ScratchLM-Instruct on IFEval
541 prompts holding 834 verifiable instructions, greedy decoding up to 1,280 new tokens.

| Model | Params | Pretraining | Post-training | Prompt strict | Inst strict | Prompt loose | Inst loose | Mean of strict |
|---|---|---|---|---|---|---|---|---|
| **ScratchLM-Instruct** | 779M | 30B | SFT on TuluTalk | **0.3771** | 0.4844 | 0.4104 | 0.5204 | **43.1** |
| OLMo-2-0425-1B-SFT | 1.48B | 4T | SFT only, on Tülu 3 | 0.4529 | 0.5635 | 0.4787 | 0.5899 | 50.8 |
| SmolLM2-360M-Instruct | 362M | 4T | SFT, then DPO | 0.3401 | 0.4568 | 0.3660 | 0.4916 | 39.8 |
| Qwen3-0.6B, thinking disabled | 0.6B | 36T | distilled from bigger Qwen3 models | 0.5767 | 0.6799 | 0.6248 | 0.7182 | 62.8 |

Gaps on prompt-level strict:

| Model | Prompt strict - ScratchLM | Gap in SE | Meaning |
|---|---|---|---|
| OLMo-2-0425-1B-SFT | +0.076 | 2.5 | probably a real gap |
| SmolLM2-360M-Instruct | -0.037 | -1.3 | within noise |
| Qwen3-0.6B | +0.200 | 6.7 | clearly a real gap |

## Checkpoints
- The final checkpoints of **ScratchLM** and **ScratchLM-Instruct** are available [here](https://huggingface.co/ethanelkayam/llm-from-scratch/tree/main/).
- **Note:** both checkpoints contain the weights (model's state dict), as well as the optimizer's state, and the training history.

## Chat with it
You can chat with a 4-bit quantization (MLC q4f16_1) of ScratchLM-Instruct locally [here](https://elkayamethan.github.io/ScratchLM-web/)

- **Inference:** the web app uses WebLLM for inference, with a KV cache and a temperature slider, the model is downloaded straight into memory and nothing stays on the device after closing the tab. **Note:** the web app requires WebGPU (and its shader-f16 feature), which are often available on modern hardware if 'Hardware acceleration' is enabled in the browser settings.
