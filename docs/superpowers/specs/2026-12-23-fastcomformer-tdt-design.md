# FastConformer-TDT Design Document

**Date:** 2026-12-23  
**Project:** `/home/framadhita/Documents/Projects/personal/fastcomformer-tdt`  
**Reference Repo:** `/home/framadhita/Documents/Projects/personal/conformer-CTC-encoder` (Granite 5.0 TurboCTC PyTorch implementation)  
**Target Scale:** ~48.42M parameters (pure TDT, `vocab_size=1280`, no auxiliary CTC head)

---

## 1. Intent & Why

Build a compact, standalone, pure-PyTorch **FastConformer + Token-and-Duration Transducer (TDT)** ASR model inspired by **NVIDIA Parakeet TDT v3** and **E-Gaborformer**, targeting Indonesian speech with:
- Native **Punctuation and Capitalization (PnC)**
- **English words, pronunciations, and spelling** (code-switching)
- **Indonesian slang / informal vocabulary**

The encoder reuses the proven 8× subsampling design (2 strided Conformer layers + `frame_stack=2` → 12.5 Hz / 80 ms/frame) and `SDPBackend.EFFICIENT_ATTENTION` backend from `conformer-CTC-encoder`, while replacing the CTC-only head with a **TDT decoder** whose **Prediction Network** uses a **3:1 interleaved Gated DeltaNet-2 (GDN-2) + causal token (sliding-window) self-attention** stack (inspired by E-Gaborformer) instead of a 2-layer LSTM.

Why GDN-2 + causal token attention instead of LSTM or stateless conv?
- **Vs. stateless (`context_size=2`):** Retains long-range textual context (internal language model) needed for PnC, English spelling consistency, and slang without relying on an external LM.
- **Vs. 2-layer LSTM:** All projections, short convolutions, output gating, and FFNs run **fully in parallel** across token length `U` (only the lightweight rank-1 `fp32` state scan loops over `U`, which is short for ASR: typically `U ≈ 10–80`), keeps a **constant/bounded decoding state** (fixed-size matrix state $S_t$ per GDN-2 head + rolling KV cache on the single attention layer), and provides decoupled channel-wise erase/write memory control.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Clean, standalone PyTorch + Lightning Fabric codebase reusing/adapting battle-tested components from `conformer-CTC-encoder` (frontend, attention, conformer blocks, `MuonP` optimizer, Lhotse Shar data pipeline, Hydra config, checkpointing, logging, evaluation).
- Non-causal **24-layer FastConformer encoder** (`D=256`, decoupled `6 × 64` attention, `ff_mult=4`, `conv_kernel_size=9`, 8× subsampling via `frame_stack=2` + stride-2 at layers `0, 1`).
- Strictly causal **4-layer 3:1 Prediction Network** (3× GDN-2 + 1× causal token sliding-window self-attention, each with `FFN ff_mult=2`, `pred_dim=256`).
- Pure PyTorch **`fp32` TDT loss** with `durations=(0, 1, 2, 3, 4)` (pure TDT objective, no auxiliary CTC head).
- Hybrid **`MuonP` + `AdamW`** optimizer (with `optimizer_type="adamw"` config switch for baseline ablation).
- Small **SentencePiece BPE (`vocab_size=1280`, `byte_fallback=True`, `<blank>=0`, `<unk>=1`, leaving 1,022 BPE subword pieces)** supporting PnC, English, and slang without `<unk>`.
- Greedy TDT decoding with bounded cache state, `max_symbols_per_step` loop guard, and optional token timestamps (80 ms resolution).

### Non-Goals
- Causal / streaming encoder mode (encoder is strictly **non-causal / offline**).
- Full `nemo_toolkit` integration or dependency.
- Custom Triton / Numba CUDA kernels in the initial implementation.
- External KenLM / neural LM fusion at inference.
- Reusing weights from the causal `indonesian_41m_causal` checkpoint (different depth, width, head layout, and non-causal mode).

### Anti-Goals (Failure Even If It Runs)
- Silently falling back from `SDPBackend.EFFICIENT_ATTENTION` to `MATH` on CUDA due to non-contiguous tensors, mismatched dtypes, or nonzero SDPA dropout.
- Running the TDT forward-backward log-sum-exp lattice or GDN-2 recurrent state update in `fp16` (risks overflow/underflow, NaN gradients, or state explosion).
- Applying `MuonP` orthogonalization to GDN-2 gate projections (`b_proj`, `w_proj`, `g_a_proj`, `g_b_proj`, `o_gate_proj`), `A_log`/`dt_bias`, convolutions, embeddings, norms, biases, `input_linear`, or Joint Network.
- Duration/blank collapse during training (e.g., always emitting blank or always emitting `d=0` causing infinite loops at decode time).

---

## 3. Constraints

- **Software stack:** `torch>=2.6.0`, `lightning>=2.4.0` (Lightning Fabric), `numpy>=1.24.0`; optional `lhotse`, `hydra-core`, `torchaudio`, `soundfile`, `sentencepiece`, `tensorboard`, `comet-ml`.
- **Source reuse:** The builder has read access to `/home/framadhita/Documents/Projects/personal/conformer-CTC-encoder` (via unsandboxed read/copy when needed) and adapts tested code verbatim rather than reimplementing from scratch:
  - `turboctc/preprocessing/features.py` (`AcousticFrontend`: Mel filterbank, `delta_win_length=3`, `logmel_floor_db=8.0`, CMVN, `frame_stack=2` odd-length handling)
  - `turboctc/models/attention.py` (`_efficient_sdpa`, `ChunkedBlockSelfAttention` non-causal path)
  - `turboctc/models/conformer.py` (`ConformerFeedForward`, `ConformerConvModule`, stride-2 `_pool_residual` and `_compute_new_lengths`)
  - `turboctc/training/optim.py` (`MuonP`, PolarExpress coefficients, `build_optimizer_and_scheduler`)
  - `turboctc/data/lhotse/`, `turboctc/preprocessing/text.py`, `turboctc/augmentation/`, `turboctc/training/{runtime,logging,checkpoint,evaluation}.py`
- **Precision & multi-GPU training:** Default **`fp16` (`16-mixed`)** with `GradScaler` and **multi-GPU DDP via PyTorch Lightning Fabric** (`strategy="ddp"` / `"auto"`, matching `conformer-CTC-encoder`). Also supports `bf16` and `fp32`. TDT loss lattice and GDN-2 state update **must execute in `fp32`** (`torch.amp.autocast(..., enabled=False)`). Joint+Loss must support memory-safe **batch/time micro-chunking** (`tdt_chunk_size`) as a first-class path so 16 GB GPUs never OOM on `log_softmax` + autograd intermediates.
- **Attention backend:** `SDPBackend.EFFICIENT_ATTENTION` on CUDA (with `SDPBackend.MATH` fallback) and `SDPBackend.MATH` on CPU, using Shaw's relative positional bias (`dropout_p=0.0` inside SDPA, contiguous `(B, H, T, D)` inputs).
- **Existing tokenizer convention:** Match `conformer-CTC-encoder` ID layout (`pad_id=0`, `pad_piece="<blank>"`, `unk_id=1`, `bos_id=-1`, `eos_id=-1`), changing `byte_fallback=True` for PnC/English/slang robustness.
- **No external network / CUDA compiler requirement** to run unit tests or CPU smoke tests.

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
| :--- | :--- | :--- | :--- |
| **A. Pure PyTorch + Lightning Fabric** | Adapt proven modules from `conformer-CTC-encoder`; implement GDN-2 decoder, Joint, `fp32` TDT loss, and greedy decoder purely in PyTorch. | Zero extra CUDA/compiler deps; runs on CPU/T4/DDP; easy to debug numerics and duration collapse. With `V=1280`, 12.5 Hz `T`, and short ASR text `U`, pure PyTorch DP/GDN-2 overhead is modest. Slower than fused CUDA kernels at massive scale. | **Selected** |
| **B. Triton / Numba CUDA from day 1** | Custom CUDA/Triton kernels for TDT loss and GDN-2 (`fla`). | Faster GPU throughput and lower VRAM from the start, but high debugging risk, numerical mismatch risk, and `sm_75` (T4) / CUDA toolchain sensitivity. | Rejected |
| **C. Pure PyTorch reference + pluggable backend interface** | Same as A initially, with abstract backend dispatch (`"torch" \| "triton"`). | Slight extra abstraction before profiling proves TDT loss or GDN-2 is actually the bottleneck. | Rejected (keep code simple; can refactor later if profiled) |

**Decoder family considered:**
- **2-layer LSTM (Parakeet TDT v3 default):** Strong internal LM, but sequential over `U` during training. Replaced at user request.
- **Stateless Conv1d (`context_size=2`):** Parallel and tiny, but weak long-range context for PnC and English/slang without external LM. Replaced at user request.
- **4-layer 3:1 GDN-2 + causal token attention with `FFN ff_mult=2` (E-Gaborformer pattern):** **Selected** — parallel over `U`, bounded decoding state, strong internal LM.

*(Note: In the original E-Gaborformer paper, 3:1 GDN-2 + sliding-window attention is used in the **causal acoustic encoder**. Here, by user choice, the acoustic encoder stays non-causal FastConformer and the 3:1 GDN-2 + causal token attention stack is used in the **TDT Prediction Network / decoder**.)*

---

## 5. Architecture & Parameter Budget

### 5.1 Overall Pipeline

```text
Audio (16 kHz)
  └─ AcousticFrontend (non-causal, reused from conformer-CTC-encoder)
       80 log-Mel + 80 delta @ 100 Hz -> frame_stack=2 -> (B, T0, 320) @ 50 Hz
  └─ FastConformerEncoder (non-causal, 24L, D=256, 6x64 decoupled, ff_mult=4, k=9)
       input_linear: Linear(320 -> 256)
       Layers 0, 1: stride=2 depthwise conv + avg_pool1d residual (total 8x = 12.5 Hz / 80 ms)
       Layers 2..23: stride=1
       -> encoder_out: (B, T, 256)
       └─ JointNetwork.enc_proj: Linear(256 -> 256)

Target Tokens (u = 0..U: [<blank>, y_0, ..., y_{U-1}])
  └─ GDN2HybridPredictionNetwork (strictly causal, 4L, D=256)
       Embedding(1280, 256)
       Layer 0: GDN-2 Block (4x64, short_conv k=4, low-rank g_rank=64, FFN ff_mult=2)
       Layer 1: GDN-2 Block
       Layer 2: GDN-2 Block
       Layer 3: Causal Token Attention Block (4x64, window=64, Shaw rel_pos, FFN ff_mult=2)
       RMSNorm(256)
       -> pred_out: (B, U+1, 256)
       └─ JointNetwork.pred_proj: Linear(256 -> 256)

JointNetwork
  h = act(enc_proj(encoder_out).unsqueeze(2) + pred_proj(pred_out).unsqueeze(1))  # default ReLU matching NeMo
  logits = joint_out(h)  # (B, T, U+1, 1280 + 5)
    ├─ token_logits    = logits[..., :1280]  # ID 0 = <blank>
    └─ duration_logits = logits[..., 1280:]  # durations = (0, 1, 2, 3, 4)
```

### 5.2 Exact Component Specs

#### Acoustic Frontend (Reused)
- `sample_rate=16000`, `n_mels=80`, `n_fft=512`, `win_length=400`, `hop_length=160` (10 ms / 100 Hz)
- `delta_win_length=3`, `logmel_floor_db=8.0`, `frame_stack=2` → `input_dim=320` @ 50 Hz
- `causal=False`

#### Encoder: `FastConformerEncoder` (Non-Causal)
- `num_layers=24`, `hidden_dim=256`
- **Decoupled attention** (`attn_dim = num_heads * head_dim = 6 * 64 = 384`):
  - `q_proj, k_proj, v_proj`: `Linear(256, 384, bias=False)`
  - `o_proj`: `Linear(384, 256, bias=True)`
  - `num_heads=6`, `head_dim=64`, `block_size=128`, `max_position_embeddings=127` (Shaw's rel_pos within each non-overlapping 128-frame chunk)
  - Executed via `_efficient_sdpa` (`SDPBackend.EFFICIENT_ATTENTION` + `MATH` fallback on CUDA; `MATH` on CPU; `dropout_p=0.0`; contiguous tensors)
- **Macaron FFN:** `ff_mult=4` (`256 → 1024 → 256`), SiLU activation, half-step (`0.5 *`) residual
- **Conv module:** Linear GLU (`256 → 1024 → 512`), depthwise `Conv1d(512, 512, kernel_size=9, groups=512)`, `BatchNorm1d(512)`, SiLU, Linear (`512 → 256`). Layers `0, 1` use `stride=2` + `avg_pool1d` residual alignment (exact same subsampling logic as `conformer-CTC-encoder`).
- **Norms:** Pre-`LayerNorm` before FF1, Attention, Conv, FF2, plus `norm_out` (`LayerNorm`) — 5 LayerNorms per block.
- **Dropout:** `block_dropout=0.1`, `ffn_hidden_dropout=0.1`, `output_dropout=0.1` (configurable; `0.0` in overfit gate).

#### Prediction Network: `GDN2HybridPredictionNetwork` (Strictly Causal, 3:1 Pattern)
- `token_embedding`: `Embedding(1280, 256)` (`padding_idx=None`; ID `0` is actively embedded as BOS/`<blank>`).
- `pred_dim=256`, `num_layers=4`, schedule: `[GDN2, GDN2, GDN2, TokenAttn]`.
- **Pre-norm residual blocks** using `RMSNorm(256)`:
  - `x = x + dropout(mixer(norm1(x)))`
  - `x = x + dropout(ffn(norm2(x)))`
  - where `ffn` is 2-layer MLP (`Linear(256, 512)` → SiLU → Dropout → `Linear(512, 256)`).
- **GDN-2 Mixer (`num_heads=4, head_dim=64`):**
  - Projections (no bias): `q_proj, k_proj, v_proj, b_proj, w_proj: Linear(256, 256, bias=False)`
  - Low-rank channel-wise decay gate: `g_a_proj: Linear(256, 64, bias=False)` → `g_b_proj: Linear(64, 256, bias=True)`, combined with learnable `A_log` `(4,)` and `dt_bias` `(256,)` to produce bounded negative log-decay `g_t = -exp(A_log) * softplus(g_raw + dt_bias)` → $\alpha_t = \exp(g_t) \in (0, 1]$ per channel.
  - Short causal depthwise `Conv1d(256, 256, kernel_size=4, groups=256)` + SiLU on each of `q, k, v` (left-padded by `3`, no future leakage).
  - L2 normalization on `q_t` and `k_t` per head (`q_t = q_t / sqrt(head_dim)` scaling for query read).
  - Decoupled gates:
    - Erase gate: $b_t = \sigma(\text{b\_proj}(x_t)) \in (0, 1)^D$
    - Write gate: $w_t = \sigma(\text{w\_proj}(x_t)) \in (0, 1)^D$
  - **Execution mode & stability (executed strictly in `fp32`):**
    - All linear projections (`q, k, v, b, w, g_a, g_b, o_gate, o_proj`), causal short `Conv1d`, L2 norms, and FFNs execute in parallel across `U`.
    - For Approach A (pure PyTorch), the state recurrence over `U` runs as a clean sequential `fp32` loop (acceptable since ASR `U` is short and state `(B, 4, 64, 64)` is small; no chunkwise WY derivation required upfront):
      $$S_t = \left(I - k_t (b_t \odot k_t)^T\right) \operatorname{Diag}(\alpha_t) S_{t-1} + k_t (w_t \odot v_t)^T$$
      $$y_t = S_t^T q_t$$
    - Implemented algebraically without materializing the `(D_k, D_k)` identity matrix:
      1. `S = S * alpha_t.unsqueeze(-1)` (shape `(B, H, D_k, D_v)`)
      2. `erased_k = b_t * k_t` → `mem = (erased_k.unsqueeze(-2) @ S).squeeze(-2)`
      3. `S = S + k_t.unsqueeze(-1) * (w_t * v_t - mem).unsqueeze(-2)`
      4. `y_t = (q_t.unsqueeze(-2) @ S).squeeze(-2)`
    - Note: the asymmetric erase matrix $I - k_t (b_t \odot k_t)^T$ can have spectral norm slightly > 1 (up to ~1.14). We rely on channel-wise decay $\alpha_t \in (0, 1]$, L2-normalized $k_t$, `fp32` accumulation, and short ASR `U`. Optionally expose `stable_symmetric_erase: bool = False`, which replaces `k_t` in the outer product with `erased_k = sqrt(b_t) * k_t` so the erase operator becomes symmetric $I - \tilde{k}_t \tilde{k}_t^T$ with eigenvalues strictly in $[0, 1]$.
  - Output gating: `o_gate_proj: Linear(256, 256, bias=False)` with SiLU gate + per-head `RMSNorm(64)` (`y = o_norm(y) * silu(o_gate)`), followed by `o_proj: Linear(256, 256, bias=False)`.
  - Streaming / autoregressive state: `(conv_q, conv_k, conv_v)` each `(B, 256, 3)` + `S` `(B, 4, 64, 64)` in `fp32` (constant size regardless of decoded text length!).
- **Causal Token Attention Mixer (Layer 3, `num_heads=4, head_dim=64`):**
  - `q_proj, k_proj, v_proj: Linear(256, 256, bias=False)`, `o_proj: Linear(256, 256, bias=True)`
  - Strictly causal sliding window `window_size=64` tokens (`max_pos_emb=63`, Shaw's relative positional embedding).
  - Executed via `_efficient_sdpa` (`SDPBackend.EFFICIENT_ATTENTION` + `MATH` fallback on CUDA; `MATH` on CPU; `dropout_p=0.0`).
  - Streaming / autoregressive state: rolling KV cache `(k_cache, v_cache)` capped at `window_size - 1 = 63` past tokens.
- Final `norm_out`: `RMSNorm(256)`.

#### Joint Network
- `enc_proj: Linear(256, 256)` + `pred_proj: Linear(256, 256)`
- Activation: `ReLU` (default, matching NeMo Parakeet TDT) + optional dropout (`joint_dropout=0.0`)
- `joint_out: Linear(256, 1280 + 5)` → splits into `token_logits (..., 1280)` and `duration_logits (..., 5)` for `durations=(0, 1, 2, 3, 4)`.

### 5.3 Verified Parameter Breakdown

| Component | Exact Params | Size |
| :--- | ---: | ---: |
| Encoder (`24L, D=256, 6×64 decoupled, ff_mult=4, k=9`) | 44,821,248 | **44.82M** |
| Token Embedding (`V=1280, D=256`) | 327,680 | 0.33M |
| Decoder Layer 0–2 (3× GDN-2 block, `4×64, g_rank=64, ff_mult=2`) | 3 × 759,364 = 2,278,092 | 2.28M |
| Decoder Layer 3 (1× Causal Token Attn block, `4×64, win=64, ff_mult=2`) | 533,952 | 0.53M |
| Decoder final `RMSNorm(256)` | 256 | 0.00M |
| Joint Network (`256 → 256 → 1280 + 5`) | 461,829 | 0.46M |
| **Total (Training & Inference)** | **48,423,057** | **48.42M** |

---

## 6. Loss Function: Pure PyTorch `fp32` TDT Loss

### 6.1 Exact TDT Lattice (`tdt_loss_fp32`)
All log-prob computations and forward/backward DP run strictly in **`fp32`** (`torch.float32`, autocast disabled).

Given `token_logits: (B, T, U+1, V)`, `duration_logits: (B, T, U+1, K)` where `K = len(durations)` and `durations = (0, 1, 2, 3, 4)`, encoder lengths `enc_lens: (B,)`, target token IDs `targets: (B, U)` (non-blank IDs in `1..V-1`), target lengths `tgt_lens: (B,)`:

1. `log_p_tok = F.log_softmax(token_logits.float(), dim=-1)`
2. `log_p_dur = F.log_softmax(duration_logits.float(), dim=-1)`
3. Extract per-step emission log-probs:
   - **Label transition** $(t, u) \to (t + d, u + 1)$ for all $d \in \text{durations}$ (including $d = 0$):
     $$\log P_{\text{emit}}(t, u, d) = \log P_{\text{tok}}(y_u \mid t, u) + \log P_{\text{dur}}(d \mid t, u) + \text{fastemit\_bonus}$$
   - **Blank transition** $(t, u) \to (t + d, u)$ for all **$d \in \text{durations}$ with $d > 0$** (strictly forbid $d=0$ on blank so paths always progress and cannot loop infinitely!):
     $$\log P_{\text{blank}}(t, u, d) = \log P_{\text{tok}}(\varnothing \mid t, u) + \log P_{\text{dur}}'(d \mid t, u)$$
     where $\log P_{\text{dur}}'(d \mid t, u)$ masks out $d = 0$ (Wait: verify exact NeMo TDT convention! In NeMo `tdt.py` / Xu et al. 2023, blank can only skip $d > 0$; `duration_logits` is normalized via `log_softmax` over all $K$ durations OR renormalized over $d > 0$ for blank using `sigma` — using exact NeMo formulation with `fastemit_lambda=0.0` and blank restricted to $d \in \{1, 2, 3, 4\}$ with renormalization over $d > 0$ ensures probability mass sums to 1 at every node $(t, u)$! Note this cleanly as a builder's call to verify probability conservation with finite-difference / exact small-lattice brute-force enumeration test).
4. **Canonical Lattice Boundary & Terminal Semantics (exact NeMo TDT / RNN-T compatible):**
   - Nodes are `(t, u)` for `t in [0, T_b - 1]` and `u in [0, U_b]`, plus an absorbing terminal state `TERMINAL`.
   - Initial: `alpha[0, 0] = 0`, all other entries `-inf`.
   - **Label transition** `(t, u) -> (t + d, u + 1)` for `u < U_b` and all `d in durations` (including `d = 0`): valid **only if `t + d < T_b`** (overshoot `t + d >= T_b` is excluded/not added to `alpha`).
   - **Blank transition** `(t, u) -> (t + d, u)` for `d in durations` with **`d > 0`** (using `log_p_dur_blank` renormalized over `d > 0`):
     - When `u < U_b`: valid **only if `t + d < T_b`**.
     - When `u == U_b`: transitions with **`t + d >= T_b`** go to `TERMINAL` (matching NeMo TDT semantics: ending at or past `T_b` emits the terminal blank).
   - `log_likelihood = logaddexp` over all blank transitions from `(t, U_b)` with `t + d >= T_b` into `TERMINAL`.
   - Check at `durations = (0, 1)`: label emits only `d=0` staying inside `t < T_b`, blank emits only `d=1`, and `t + 1 >= T_b` holds **exclusively** for `t == T_b - 1` — **100% mathematically identical to standard RNN-T (`torchaudio.functional.rnnt_loss`)!**
   - Loss per sample: `-log_likelihood`, default `reduction="mean"` per utterance (configurable).
5. **Memory management (first-class path):** Because `V=1280`, a batch with `B=16, T=150, U=60` gives `~376 MB` (fp16) / `~753 MB` (fp32) for raw logits alone, and `~2.5+ GB` once `fp32` casting, `log_softmax` saved intermediates, and gradients are counted. Implement **batch-level (or micro-chunked) Joint + `tdt_loss_fp32`** (`tdt_chunk_size: Optional[int]`, e.g., chunking along `B`) in the core training path so peak VRAM stays bounded on 16 GB `fp16` GPUs under DDP.
6. **Optional `sigma` / blank penalty & `fastemit_lambda`:** Expose `fastemit_lambda: float = 0.0` and `blank_logit_bias` config hooks (disabled by default until needed).
7. **Target length filtering:** Unlike CTC, TDT allows `d=0`, so `U` is not strictly bounded by `T`; still retain configurable `max_target_len` / `max_duration_sec` filtering to avoid extreme `(T, U)` outliers causing OOM.

### 6.2 Total Loss
$$\mathcal{L} = \mathcal{L}_{\text{TDT}}$$
Pure TDT training with no auxiliary CTC head. Monitor `blank_ratio` and `duration_hist` closely from Gate 2 onward (since there is no CTC anchor to stabilize early alignment).

### 6.3 Required Mathematical Unit Tests for `tdt_loss_fp32`
1. **Brute-force path enumeration check:** On tiny `(T=3, U=2, V=4, durations=(0,1,2))` random logits, `tdt_loss_fp32` matches `-log(sum_all_valid_paths P(path))` to `< 1e-5`.
2. **Probability conservation check:** For fixed logits where all label paths are summed across all valid `targets` (or small `U`), verify partition function behavior.
3. **Gradient check:** `torch.autograd.gradcheck` on small `float64` lattice matches analytical gradients to `< 1e-5`.
4. **RNN-T equivalence:** With `durations=(0, 1)`, verify alignment/loss semantics match standard RNN-T (`torchaudio.functional.rnnt_loss` if installed).
5. **Variable lengths / padding invariance:** Changing padded regions beyond `enc_lens[b]` or `tgt_lens[b]` produces zero difference in loss or gradients.

---

## 7. Optimizer & Scheduler (`MuonP` Hybrid + `AdamW` Switch)

Adapted directly from `conformer-CTC-encoder/turboctc/training/optim.py`, with explicit partitioning for GDN-2 + TDT:

- **`MuonP` (PolarExpress orthogonalized Nesterov momentum, `use_muon=True`):**
  - 2D hidden linear weight matrices in `encoder` (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `linear1`, `linear2`, `pointwise_lin1`, `pointwise_lin2`)
  - 2D hidden linear weight matrices in `decoder` FFN (`linear1`, `linear2`) and `TokenAttn` (`q_proj`, `k_proj`, `v_proj`, `o_proj`)
- **`AdamW` with weight decay (`use_muon=False`):**
  - `input_linear`, `enc_proj`, `pred_proj`, `joint_out`
  - `token_embedding` (`nn.Embedding`)
  - All GDN-2 projections & parameters except `q/k/v/o_proj` and FFN? **Explicitly route ALL GDN-2 gates & state params to AdamW:** `b_proj`, `w_proj`, `g_a_proj`, `g_b_proj`, `o_gate_proj`, `short_conv` (`Conv1d`), `depthwise_conv` (`Conv1d`).
  - *(Note: `q_proj, k_proj, v_proj, o_proj` inside GDN-2 are also standard 2D projections — route them to **AdamW** initially if conservative, or **MuonP**; builder's call marked in Section 10: default **AdamW for `b/w/g_a/g_b/o_gate/convs/A_log/dt_bias`**, **MuonP for `q/k/v/o_proj` and FFN** — and expose `muon_decoder: bool = True` so toggling decoder MuonP off takes 1 flag.)*
- **`AdamW` with NO weight decay (`use_muon=False, weight_decay=0.0`):**
  - All biases, `LayerNorm`, `RMSNorm`, `BatchNorm1d`, `A_log`, `dt_bias`, `rel_pos_emb` (if treated as embedding → actually `nn.Embedding` gets `adamw_decay` or `no_decay`; keep matching `conformer-CTC-encoder` convention: `nn.Embedding` in `adamw_decay` unless `rel_pos_emb`).
- **Config switch:** `optimizer_type: "muonp" | "adamw"` to allow clean baseline comparisons.
- **Default LR schedule:** Linear warmup + cosine decay (matching Gate 3/4 in `conformer-CTC-encoder`). Monitor `val/wer`, `val/cer`, `val/blank_ratio`, `val/mean_duration`, `val/duration_hist`, and `val/tdt_loss`.

---

## 8. Tokenizer, Text Normalization & Data Pipeline

- **Tokenizer:** SentencePiece BPE (`vocab_size=1280`, `pad_id=0`, `pad_piece="<blank>"`, `unk_id=1`, `bos_id=-1`, `eos_id=-1`, **`byte_fallback=True`** — reserving 256 UTF-8 bytes + `<blank>` + `<unk>`, leaving **1,022 BPE subword pieces**).
- **Text mode:** `text_mode="pnc"` preserving casing and punctuation (`.,?!:;-`), **`numbers_to_words=False`** (digits kept raw), plus support for English loanwords/acronyms and Indonesian slang preserved naturally via `byte_fallback=True` without `<unk>`.
- **Data pipeline:** Reuse/adapt **streaming Lhotse Shar** (`DynamicBucketingSampler`, HF streaming/cache), `ManifestDataset`, `SyntheticSmokeDataset`, `SpecAugment`, and waveform noise augmentation from `conformer-CTC-encoder`.
- **Health metrics logged during training & validation:**
  - `tdt_loss`
  - `blank_ratio` (fraction of blank emissions at decode)
  - `duration_hist` (fraction of `d = 0, 1, 2, 3, 4` predicted on validation — catches duration collapse early!)
  - **Dual WER/CER evaluation:** both **PnC WER/CER** (case & punctuation preserved, with `sub`/`del`/`ins`) AND **normalized WER/CER** (lowercased, punctuation stripped)
  - Representative `[DEV]` PnC sample transcripts.

---

## 9. Greedy TDT Decoding

Exact autoregressive greedy decoder (`FastConformerTDT.greedy_decode`):
1. Run `encoder(feats, feat_lens)` once → `enc_out: (B, T, 256)`.
2. Initialize decoder state:
   - `last_token = 0` (`<blank>` serves as BOS)
   - `gdn_states = [(conv_q, conv_k, conv_v, S_fp32) for _ in range(3)]` (all zeros)
   - `attn_kv_cache = None` (layer 3 rolling cache, max length `63`)
   - Compute initial `pred_vec` by stepping `decoder.step(0, state)`.
3. For each utterance `b`, starting at `t = 0`, `symbols_on_frame = 0`:
   - While `t < T_b`:
     - `tok_logits, dur_logits = joint.forward_step(enc_out[b, t], pred_vec)`
     - `k = argmax(tok_logits)`, `d = durations[argmax(dur_logits)]`
     - If `k == blank_id`:
       - Advance `t += max(1, d)` (guard against `d=0` on blank even if model predicts it!)
       - `symbols_on_frame = 0`
     - Else (non-blank token `k`):
       - Append `(k, t)` (frame timestamp = `t * 0.08` seconds)
       - Commit `pred_vec, state = decoder.step(k, state)` (only advance decoder state on non-blank!)
       - If `d == 0`:
         - `symbols_on_frame += 1`
         - If `symbols_on_frame >= max_symbols_per_step` (default `10`): force `t += 1`, `symbols_on_frame = 0`
       - Else:
         - `t += d`
         - `symbols_on_frame = 0`
4. Decode emitted token IDs with `IndonesianBPETokenizer.decode`.

*(Note: verify `decoder.step` matches `decoder.forward` on full sequences to `< 1e-4` in `fp32` unit tests!)*

---

## 10. Repository Structure, Training Gates & Builder's Calls

### Proposed Layout
```text
fastcomformer-tdt/
├── configs/
│   ├── config.yaml
│   ├── model/default.yaml              # fastconformer_tdt_48m (24L D=256 6x64 dec, 3:1 GDN-2 + Attn)
│   ├── train/{default,overfit,mini,full}.yaml
│   └── data/{default,lhotse_shar,manifest}.yaml
├── docs/superpowers/specs/2026-12-23-fastcomformer-tdt-design.md
├── fastconformer_tdt/
│   ├── config.py                       # FastConformerTDTConfig, TrainConfig + Gate presets
│   ├── hydra_config.py
│   ├── models/
│   │   ├── attention.py                # Non-causal ChunkedBlockSelfAttention + CausalSlidingWindowAttention (EFFICIENT_ATTENTION)
│   │   ├── conformer.py                # Decoupled 6x64 ConformerBlock (k=9), 2-layer 8x subsampling, FastConformerEncoder
│   │   ├── gdn2.py                     # GatedDeltaNet2 (fp32 recurrence + step cache) + HybridPredictionNetwork (3:1)
│   │   ├── tdt_loss.py                 # Pure PyTorch fp32 TDT forward-backward loss
│   │   └── tdt.py                      # JointNetwork, FastConformerTDT, greedy_decode (w/ timestamps)
│   ├── preprocessing/                  # Reused/adapted AcousticFrontend & text/SentencePiece (byte_fallback=True)
│   ├── augmentation/                   # Reused SpecAugment & waveform noise
│   ├── data/                           # Reused datasets, collate_tdt_batch, lhotse Shar pipeline
│   └── training/
│       ├── optim.py                    # MuonP hybrid (extended non-muon list for GDN-2/TDT) + AdamW switch
│       ├── metrics.py                  # WER/CER, blank_ratio, duration_hist
│       ├── runtime.py, logging.py, checkpoint.py, evaluation.py
│       └── train_tdt.py                # Fabric loop: Gate 2 overfit, Gate 3 mini, Gate 4 full
├── tests/
│   ├── test_encoder.py                 # Shapes, 8x subsampling, param count (48.42M), EFFICIENT_ATTENTION path
│   ├── test_gdn2_decoder.py            # Causality check, forward-vs-step equivalence, bounded KV/state cache
│   ├── test_tdt_loss.py                # Brute-force path sum, gradcheck, RNN-T equivalence, padding invariance
│   ├── test_model_and_decode.py        # End-to-end forward/backward, greedy_decode loop guard, timestamps
│   └── test_optim_partition.py         # Verify GDN-2 gates, convs, norms, embeddings, joint -> AdamW
├── convert.py                          # Export .pt -> .safetensors
├── inference.py
└── requirements.txt
```

### Training Gates (Following `conformer-CTC-encoder` Discipline)
1. **Gate 1 (Data & Tokenizer):** Prepare streaming Lhotse Shar PnC dataset (`numbers_to_words=False`) + train `vocab_size=1280` SentencePiece BPE with `byte_fallback=True` and `<blank>=0`.
2. **Gate 2 (Overfit Sanity):** Single batch (`dropout=0`, SpecAugment off, `~500` steps) — verify `tdt_loss` drops cleanly near `0`, exact transcript match, no NaN/Inf, healthy `duration_hist`.
3. **Gate 3 (Mini Validation Run):** ~50h subset with `fp16` (`16-mixed`) + Lightning Fabric DDP — verify no blank/duration collapse, TDT loss converges cleanly, log dual WER/CER (PnC + normalized), speed/VRAM to confirm pure PyTorch TDT loss throughput is acceptable.
4. **Gate 4 (Full Run):** Full streaming Lhotse Shar dataset with multi-GPU DDP (`fp16`), auto-resume, periodic checkpoints, external eval (dual PnC + normalized WER/CER across clean, English/code-switch, slang).

### Explicitly Marked Builder's Calls (Minor Decisions Made by Agent)
- **GDN-2 & Causal Token Attention head geometry:** `num_heads=4, head_dim=64` (cleanly divides `pred_dim=256`, tensor-core friendly).
- **GDN-2 decay gate parameterization:** Low-rank `g_rank=64` (`g_a_proj: 256→64`, `g_b_proj: 64→256`) + `A_log` + `dt_bias` (matches FLA style and keeps parameter count compact).
- **Causal Token Attention window & pos encoding:** `window_size=64` tokens with causal Shaw's relative positional bias (`max_pos_emb=63`) + `SDPBackend.EFFICIENT_ATTENTION` (matches encoder backend consistency).
- **Joint activation & dim:** `joint_dim=256`, `ReLU` activation (standard NeMo Parakeet TDT choice), `joint_out` outputs `1280 + 5 = 1285`.
- **Blank duration renormalization & terminal overshoot semantics:** Disallow `d=0` on blank (renormalizing blank duration log-probs over `d > 0`). Non-blank and interior blank (`u < U_b`) transitions must satisfy `t + d < T_b`; at `u == U_b`, blank transitions with `t + d >= T_b` terminate cleanly (exact match to RNN-T at `durations=(0, 1)`).
- **GDN-2 training recurrence & `stable_symmetric_erase`:** Pure-PyTorch sequential `fp32` state scan over short `U` (all projections/convs/FFNs remain parallel), with optional symmetric erase mode $I - (\sqrt{b_t} \odot k_t)(\sqrt{b_t} \odot k_t)^T$.
- **Joint + TDT loss memory chunking:** First-class batch micro-chunking (`tdt_chunk_size`) in `train_tdt.py` for 16 GB GPU safety.
- **GDN-2 `MuonP` scope:** Route `b_proj, w_proj, g_a_proj, g_b_proj, o_gate_proj, short_conv, A_log, dt_bias` to `AdamW`; keep `q/k/v/o_proj` and FFN `linear1/linear2` in `MuonP` (toggleable via `muon_decoder=False`).
- **`batch` normalization / reduction in TDT loss:** Configurable (`mean` per utterance default).

### Left to the Builder
- Exact initialization scales for `A_log`, `dt_bias`, `joint_out` blank/duration biases (follow standard Mamba-2/GDN-2/NeMo conventions: small positive initial blank bias or zero bias verified in Gate 2).
- Whether to implement `tdt_loss_fp32` via pure diagonal/anti-diagonal vectorized PyTorch loops or sequential `t`/`u` loops with careful tensor indexing (must pass all 5 unit tests in Section 6.3).
- Exact learning rate, warmup steps, batch duration, and SpecAugment schedule tuning across Gate 2–4 configs.
