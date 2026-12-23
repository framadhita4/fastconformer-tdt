# FastConformer-TDT Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone, pure-PyTorch **FastConformer-TDT** ASR repository (~48.42M params) with a non-causal 24-layer decoupled `6×64` FastConformer encoder (8× subsampling, `k=9`), a strictly causal 4-layer 3:1 **GDN-2 + Causal Token Attention** Prediction Network (`FFN ff_mult=2`), pure-PyTorch `fp32` TDT loss, hybrid `MuonP` + `AdamW` optimizer, streaming Lhotse Shar data pipeline, and `fp16` multi-GPU DDP training via PyTorch Lightning Fabric.

**Architecture:** Adapt proven preprocessing, non-causal attention, Conformer subsampling, `MuonP`, Lhotse Shar streaming, and Fabric runtime modules from `/home/framadhita/Documents/Projects/personal/conformer-CTC-encoder`, replacing the CTC head with a new `GDN2HybridPredictionNetwork`, `JointNetwork`, `tdt_loss_fp32`, and bounded-state greedy TDT decoder.

**Tech Stack:** Python (`~/conda-env/`), `torch>=2.6.0`, `lightning>=2.4.0`, `numpy>=1.24.0`, `pytest`; optional `lhotse`, `hydra-core`, `torchaudio`, `soundfile`, `sentencepiece`, `safetensors`, `tensorboard`, `comet-ml`.

**Spec:** [2026-12-23-fastcomformer-tdt-design.md](file:///home/framadhita/Documents/Projects/personal/fastcomformer-tdt/docs/superpowers/specs/2026-12-23-fastcomformer-tdt-design.md)

## Global Constraints

- Execute shell commands wrapped in `zsh -ic '...'` and Python inside `~/conda-env/`.
- Total parameter count: **48,423,057 (~48.42M)** (Encoder `44,821,248` + Embedding `327,680` + 4L Decoder + norm `2,812,300` + Joint `461,829`). No `aux_ctc` head.
- Non-causal encoder: `24` layers, `hidden_dim=256`, decoupled `num_heads=6, head_dim=64` (`attn_dim=384`), `ff_mult=4`, `conv_kernel_size=9`, `conv_expansion_factor=2`, `frame_stack=2` + `subsampling_layers=(0, 1)` (8× total = 12.5 Hz / 80 ms/frame).
- Attention backend: `SDPBackend.EFFICIENT_ATTENTION` (+ `MATH` fallback) on CUDA and `SDPBackend.MATH` on CPU; `dropout_p=0.0` inside SDPA; contiguous `(B, H, T, D)` tensors; Shaw's relative positional bias.
- Prediction Network (strictly causal, 3:1): `[GDN2, GDN2, GDN2, TokenAttn]`, `pred_dim=256`, `num_heads=4, head_dim=64`, `g_rank=64`, `short_conv_kernel=4`, `window_size=64`, `ff_mult=2` MLP.
- Tokenizer: SentencePiece BPE `vocab_size=1280`, `pad_id=0`, `pad_piece="<blank>"`, `unk_id=1`, `bos_id=-1`, `eos_id=-1`, **`byte_fallback=True`** (1,022 BPE subwords + 256 bytes), `text_mode="pnc"`, **`numbers_to_words=False`**.
- Precision & DDP: default `amp_dtype="fp16"` (`16-mixed`) + `GradScaler`, Lightning Fabric `strategy="ddp"`/`"auto"`. TDT forward-backward lattice and GDN-2 recurrent state update **must run strictly in `fp32`** (`torch.amp.autocast(..., enabled=False)`).
- First-class memory safety: batch micro-chunking `tdt_chunk_size` in Joint + TDT loss path for 16 GB GPUs.
- Evaluation: always report **both** PnC WER/CER (case & punctuation preserved) and normalized WER/CER (lowercase, punctuation stripped), plus `blank_ratio` and `duration_hist`.
- Reference source reuse: read/copy tested code verbatim from `/home/framadhita/Documents/Projects/personal/conformer-CTC-encoder` (`turboctc/`). No `nemo_toolkit`, no custom Triton/Numba CUDA kernels.

## Review Focus

1. **Empty targets (`tgt_lens[b] == 0`), zero-length audio (`enc_lens[b] == 0`), or all-padding tail batch:** Must never produce NaN/Inf or index errors in `FastConformerEncoder`, `GDN2HybridPredictionNetwork`, `tdt_loss_fp32` (blank-only path scores cleanly), or `greedy_decode` (returns `""`). → Pinned in Tasks 3, 4, 5, 6.
2. **Repeated `d=0` predictions on non-blank or blank during `greedy_decode`:** Blank must always advance `t += max(1, d)` and non-blank must stop looping on the same frame at `max_symbols_per_step=10` (forcing `t += 1`). → Pinned in Task 6.
3. **`fp16` AMP autocast & extreme logits / long `U` stability:** GDN-2 state recurrence and `tdt_loss_fp32` must stay finite (no NaN/Inf loss or gradients) inside `fp16` autocast, with logits ±50, and with `U=128`. → Pinned in Tasks 4, 5, 6.
4. **Short audio where `T_b < max(durations)` (e.g., `T_b = 1` or `2` with `durations=(0, 1, 2, 3, 4)`):** Overshoot blank transitions (`t + d >= T_b`) at `u == U_b` must terminate cleanly (not yield `-inf` loss), and label transitions with `t + d >= T_b` must never index out of bounds. → Pinned in Task 5.
5. **PnC raw digits (`numbers_to_words=False`), English code-switch, slang, and unseen UTF-8 symbols with `vocab_size=1280, byte_fallback=True`:** Round-trip encode/decode must never emit `<blank>=0` or collapse to `<unk>`, and dual WER/CER must score PnC vs normalized distinctly. → Pinned in Tasks 1, 7.

---

### Task 1: Project Scaffolding, Configs & Adapted Preprocessing/Augmentation

**Files:**
- Create: `requirements.txt`
- Create: `fastconformer_tdt/__init__.py`
- Create: `fastconformer_tdt/config.py`
- Create: `fastconformer_tdt/preprocessing/__init__.py`
- Create: `fastconformer_tdt/preprocessing/audio.py` (adapted verbatim from `conformer-CTC-encoder/turboctc/preprocessing/audio.py`)
- Create: `fastconformer_tdt/preprocessing/features.py` (adapted verbatim from `conformer-CTC-encoder/turboctc/preprocessing/features.py`)
- Create: `fastconformer_tdt/preprocessing/text.py` (adapted from `conformer-CTC-encoder/turboctc/preprocessing/text.py`, default `byte_fallback=True` in `IndonesianBPETokenizer.train`)
- Create: `fastconformer_tdt/augmentation/__init__.py`
- Create: `fastconformer_tdt/augmentation/{spec_augment,waveform,multi_turn}.py` (adapted verbatim from `conformer-CTC-encoder/turboctc/augmentation/`)
- Test: `tests/test_config_and_tokenizer.py`

**Interfaces:**
- Produces:
  - `FastConformerTDTConfig` dataclass with exact defaults from Global Constraints (`vocab_size=1280`, `blank_id=0`, `num_layers=24`, `hidden_dim=256`, `num_heads=6`, `head_dim=64`, `ff_mult=4`, `conv_kernel_size=9`, `conv_expansion_factor=2`, `attention_block_size=128`, `max_position_embeddings=127`, `subsampling_layers=(0, 1)`, `pred_dim=256`, `pred_num_layers=4`, `pred_num_heads=4`, `pred_head_dim=64`, `pred_ff_mult=2`, `gdn_g_rank=64`, `gdn_conv_kernel_size=4`, `stable_symmetric_erase=False`, `pred_attn_window_size=64`, `joint_dim=256`, `joint_dropout=0.0`, `durations=(0, 1, 2, 3, 4)`, `fastemit_lambda=0.0`, `max_symbols_per_step=10`, `input_dim=320`, `frame_stack=2`, `n_mels=80`, `n_fft=512`, `win_length=400`, `hop_length=160`, `delta_win_length=3`, `logmel_floor_db=8.0`, `block_dropout=0.1`, `ffn_hidden_dropout=0.1`, `output_dropout=0.1`). Property `attn_dim -> int`, `num_durations -> int`, `subsampling_factor -> int`, classmethod `fastconformer_tdt_48m(**overrides) -> FastConformerTDTConfig`.
  - `TrainConfig` dataclass with `text_mode="pnc"`, `numbers_to_words=False`, `amp_dtype="fp16"`, `strategy="auto"`, `optimizer_type="muonp"`, `muon_decoder=True`, `tdt_chunk_size: Optional[int] = None`, `tdt_reduction="mean"`, `max_target_len: Optional[int] = 256`, plus presets `overfit()`, `mini_50h()`, `full()`.
  - `AcousticFrontend(sample_rate, n_mels, n_fft, win_length, hop_length, delta_win_length, logmel_floor_db, frame_stack, causal=False)`
  - `IndonesianBPETokenizer.train(..., vocab_size=1280, byte_fallback=True, pad_id=0, pad_piece="<blank>", unk_id=1, bos_id=-1, eos_id=-1)`
  - `normalize_text_for_mode(text, text_mode="pnc", numbers_to_words=False)`

- [ ] **Step 1: Initialize git repo & write `tests/test_config_and_tokenizer.py`**
  - Verify `FastConformerTDTConfig()` defaults match Global Constraints (`attn_dim == 384`, `num_durations == 5`, `subsampling_factor == 4`, `frame_stack * subsampling_factor == 8`, `durations == (0, 1, 2, 3, 4)`, `vocab_size == 1280`).
  - Verify `TrainConfig()` defaults (`text_mode == "pnc"`, `numbers_to_words is False`, `amp_dtype == "fp16"`, `optimizer_type == "muonp"`, `muon_decoder is True`).
  - Verify `FastConformerTDTConfig` raises `ValueError` on `0 not in durations` or negative durations or non-strictly-increasing `durations`, and on `pred_dim != pred_num_heads * pred_head_dim`.
  - Verify `AcousticFrontend(causal=False)` maps `(2, 16000)` waveforms to `(2, 50, 320)` (with `hop=160 -> 100 Hz`, `frame_stack=2 -> 50 Hz`) and `output_lengths` matches valid frames.
  - Verify `normalize_text_for_mode("Halo Rp50.000, literally vibe banget! 2026?", text_mode="pnc", numbers_to_words=False)` preserves casing, digits, punctuation, English words, and slang.
  - If `sentencepiece` is installed, test `IndonesianBPETokenizer.train(..., vocab_size=320, byte_fallback=True)` on a small PnC+English+slang temp corpus and assert: `blank_id == 0`, encoded IDs never contain `0`, unseen ASCII/UTF-8 symbol (e.g., `"~"`, `"é"`) decodes without `<unk>`.
- [ ] **Step 2: Run test to verify it fails**
  - Run: `zsh -ic 'conda activate ~/conda-env && pytest tests/test_config_and_tokenizer.py -v'`
  - Expected: FAIL (`ModuleNotFoundError: fastconformer_tdt`).
- [ ] **Step 3: Create `requirements.txt`, `fastconformer_tdt/{__init__,config}.py`, and adapt `preprocessing/` & `augmentation/`**
  - Copy `audio.py`, `features.py`, `spec_augment.py`, `waveform.py`, `multi_turn.py` verbatim updating imports from `turboctc.` → `fastconformer_tdt.`.
  - Copy `text.py` updating imports and setting default `byte_fallback: bool = True` in `IndonesianBPETokenizer.train`, and preserving raw digits when `numbers_to_words=False` in `normalize_text_for_mode`.
- [ ] **Step 4: Run test to verify it passes**
  - Run: `zsh -ic 'conda activate ~/conda-env && pytest tests/test_config_and_tokenizer.py -v'`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git init && git add .gitignore requirements.txt fastconformer_tdt/__init__.py fastconformer_tdt/config.py fastconformer_tdt/preprocessing fastconformer_tdt/augmentation tests/test_config_and_tokenizer.py docs/superpowers/ && git commit -m "feat: scaffold project, configs, preprocessing, and augmentation"`

---

### Task 2: Attention Modules (Decoupled Non-Causal Chunked + Causal Sliding-Window)

**Files:**
- Create: `fastconformer_tdt/models/__init__.py`
- Create: `fastconformer_tdt/models/attention.py`
- Test: `tests/test_attention.py`

**Interfaces:**
- Produces:
  - `_efficient_sdpa(q, k, v, attn_mask=None) -> torch.Tensor` (CUDA: `[SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]`; CPU: `SDPBackend.MATH`; `dropout_p=0.0`, `is_causal=False`).
  - `ChunkedBlockSelfAttention(hidden_dim: int, num_heads: int = 6, head_dim: int = 64, block_size: int = 128, dropout: float = 0.1, max_pos_emb: Optional[int] = None)`
    - Decoupled: `attn_dim = num_heads * head_dim` (no assertion requiring `hidden_dim == attn_dim`). `q_proj/k_proj/v_proj: Linear(hidden_dim, attn_dim, bias=False)`, `o_proj: Linear(attn_dim, hidden_dim, bias=True)`, `rel_pos_emb: Embedding(2 * max_pos_emb + 1, head_dim)`.
    - `forward(x: Tensor, lengths: Optional[Tensor] = None) -> Tensor` (non-causal chunked block-diagonal, handles `T=0` and all-masked chunks safely).
  - `CausalSlidingWindowAttention(hidden_dim: int, num_heads: int = 4, head_dim: int = 64, window_size: int = 64, dropout: float = 0.1, max_pos_emb: Optional[int] = None)`
    - Uses `q_proj/k_proj/v_proj: Linear(hidden_dim, attn_dim, bias=False)`, `o_proj: Linear(attn_dim, hidden_dim, bias=True)`, `rel_pos_emb: Embedding(2 * (window_size - 1) + 1, head_dim)` (default `max_pos_emb = window_size - 1`).
    - `forward(x: Tensor, lengths: Optional[Tensor] = None) -> Tensor` (strictly causal: position `i` attends only to `j` with `max(0, i - window_size + 1) <= j <= i`, Shaw bias computed from `i - j`).
    - `step(x_step: Tensor, kv_cache: Optional[Tuple[Tensor, Tensor]] = None) -> Tuple[Tensor, Tuple[Tensor, Tensor]]` where `x_step` is `(B, 1, D)` and returned `kv_cache` has `(k, v)` trimmed to at most `window_size - 1` tokens along seq dim (shape `(B, H, <=window_size-1, head_dim)`).

- [ ] **Step 1: Write `tests/test_attention.py`**
  - Test decoupled `ChunkedBlockSelfAttention(hidden_dim=256, num_heads=6, head_dim=64, block_size=128)`: output shape `(2, 200, 256)`, `q_proj.weight.shape == (384, 256)`, `o_proj.weight.shape == (256, 384)`.
  - Test padding invariance: mutating `x[b, lengths[b]:]` produces zero change in valid output positions.
  - Test `T=0` and `lengths=[0, 0]` return zero tensor with same shape/dtype.
  - Test `CausalSlidingWindowAttention(256, 4, 64, window_size=8, dropout=0.0)`:
    - Strict causality: changing `x[:, t+1:]` produces zero diff on `out[:, :t+1]` (`atol=1e-6`).
    - Window bound: changing `x[:, 0]` produces zero diff on `out[:, 8:]` (`atol=1e-6`).
    - `forward` vs token-by-token `step` equivalence across `seq_len=20` (`> window_size=8`) to `< 1e-5` in `fp32`, and assert `kv_cache[0].shape[2] <= 7` at every step!
- [ ] **Step 2: Run test to verify it fails**
  - Run: `zsh -ic 'conda activate ~/conda-env && pytest tests/test_attention.py -v'`
  - Expected: FAIL.
- [ ] **Step 3: Implement `fastconformer_tdt/models/attention.py`**
  - Reuse `_efficient_sdpa` and non-causal path of `ChunkedBlockSelfAttention` from `conformer-CTC-encoder`, removing the `hidden_dim == num_heads * head_dim` assert and adding `attn_dim = num_heads * head_dim`.
  - Implement `CausalSlidingWindowAttention` with vectorized 4D float bias (Shaw rel_pos + `-inf` outside `[i - window_size + 1, i]`, safe diagonal for invalid query rows) routed through `_efficient_sdpa`, plus rolling `kv_cache` in `step`.
- [ ] **Step 4: Run test to verify it passes**
  - Run: `zsh -ic 'conda activate ~/conda-env && pytest tests/test_attention.py -v'`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git add fastconformer_tdt/models/__init__.py fastconformer_tdt/models/attention.py tests/test_attention.py && git commit -m "feat: add decoupled chunked attention and causal sliding-window attention"`

---

### Task 3: Non-Causal 24L `FastConformerEncoder` (8× Subsampling, `k=9`)

**Files:**
- Create: `fastconformer_tdt/models/conformer.py`
- Test: `tests/test_encoder.py`

**Interfaces:**
- Consumes: `FastConformerTDTConfig`, `ChunkedBlockSelfAttention`.
- Produces:
  - `Swish`, `ConformerFeedForward`, `ConformerConvModule` (non-causal, Linear GLU + depthwise `Conv1d` + `BatchNorm1d` + SiLU + Linear), `ConformerBlock(cfg, subsample: bool)` (with `_pool_residual`), `FastConformerEncoder(cfg: FastConformerTDTConfig)` with `forward(x: Tensor, lengths: Optional[Tensor] = None) -> Tuple[Tensor, Optional[Tensor]]` (returns `(enc_out, enc_lens)`).

- [ ] **Step 1: Write `tests/test_encoder.py`**
  - Assert exact encoder parameter count for `FastConformerTDTConfig()` is **`44,821,248`**.
  - Assert `input_linear` maps `(2, 100, 320)` → after layers `0, 1` stride-2 → `(2, 25, 256)` (4× inside encoder, 8× total from 100 Hz mel), and `lengths=[100, 73]` produces exact expected `enc_lens=[25, 19]`.
  - Assert padding invariance on valid frames when mutating padded input beyond `lengths[b]`.
  - Assert `T=0` and `lengths=[0, 0]` do not error or produce NaN.
  - Assert backward pass gives finite non-zero gradients to `input_linear`, layer 0, and layer 23.
- [ ] **Step 2: Run test to verify it fails**
  - Run: `zsh -ic 'conda activate ~/conda-env && pytest tests/test_encoder.py -v'`
  - Expected: FAIL.
- [ ] **Step 3: Implement `fastconformer_tdt/models/conformer.py`**
  - Adapt non-causal `Swish`, `ConformerFeedForward`, `ConformerConvModule`, `ConformerBlock` (using decoupled `ChunkedBlockSelfAttention` with `num_heads=cfg.num_heads, head_dim=cfg.head_dim, block_size=cfg.attention_block_size, max_pos_emb=cfg.max_position_embeddings`), and `FastConformerEncoder` (NO `out`/`out_mid` CTC heads — ends at `self.dropout` after `self.layers`!).
- [ ] **Step 4: Run test to verify it passes**
  - Run: `zsh -ic 'conda activate ~/conda-env && pytest tests/test_encoder.py -v'`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git add fastconformer_tdt/models/conformer.py tests/test_encoder.py && git commit -m "feat: add non-causal 24L decoupled FastConformer encoder"`

---

### Task 4: `GDN2HybridPredictionNetwork` (3:1 GDN-2 + Causal Token Attention)

**Files:**
- Create: `fastconformer_tdt/models/gdn2.py`
- Test: `tests/test_gdn2_decoder.py`

**Interfaces:**
- Consumes: `FastConformerTDTConfig`, `CausalSlidingWindowAttention`.
- Produces:
  - `RMSNorm(dim: int, eps: float = 1e-6)`
  - `DecoderFFN(dim: int, ff_mult: int = 2, dropout: float = 0.0)`
  - `GDN2State = Tuple[Tensor, Tensor, Tensor, Tensor]` (`(conv_q, conv_k, conv_v, S_fp32)`)
  - `GatedDeltaNet2(hidden_dim=256, num_heads=4, head_dim=64, g_rank=64, conv_kernel_size=4, stable_symmetric_erase=False, eps=1e-6)`
    - Exact parameter layout matching Spec Section 5.2/5.3:
      - `q_proj, k_proj, v_proj, b_proj, w_proj, o_gate_proj, o_proj: Linear(hidden_dim, hidden_dim, bias=False)`
      - `g_a_proj: Linear(hidden_dim, g_rank, bias=False)`, `g_b_proj: Linear(g_rank, hidden_dim, bias=True)`
      - `A_log: Parameter(num_heads,)`, `dt_bias: Parameter(hidden_dim,)`
      - `q_conv, k_conv, v_conv: Conv1d(hidden_dim, hidden_dim, kernel_size=conv_kernel_size, groups=hidden_dim, bias=True)` (causal left-pad `conv_kernel_size - 1`, `bias=True`)
      - `o_norm: RMSNorm(head_dim)`
    - `init_state(batch_size, device, dtype) -> GDN2State` (`conv_*` shape `(B, D, k-1)`, `S` shape `(B, H, head_dim, head_dim)` in **`fp32`**)
    - `forward(x: Tensor, state: Optional[GDN2State] = None) -> Tuple[Tensor, GDN2State]` (parallel projections/convs/L2norm + **`fp32` autocast-disabled** sequential state update: `S = S * alpha; erased_k = sqrt(b)*k if stable_symmetric_erase else b*k; mem = (erased_k @ S); S = S + k * (w*v - mem); y = q @ S` with `q` scaled by `head_dim ** -0.5`).
    - `step(x_step: Tensor, state: Optional[GDN2State] = None) -> Tuple[Tensor, GDN2State]`
  - `HybridDecoderBlock(cfg: FastConformerTDTConfig, use_attention: bool)`
  - `GDN2HybridPredictionNetwork(cfg: FastConformerTDTConfig)`:
    - `token_embedding: Embedding(cfg.vocab_size, cfg.pred_dim)`
    - `layers: ModuleList` (`[GDN2, GDN2, GDN2, TokenAttn]`)
    - `norm_out: RMSNorm(cfg.pred_dim)`
    - `init_state(batch_size, device, dtype) -> List[Any]` (3 `GDN2State` + 1 `None` KV cache)
    - `forward(tokens: Tensor) -> Tensor` (shape `(B, U+1, pred_dim)`)
    - `step(token_ids: Tensor, state: Optional[List[Any]] = None) -> Tuple[Tensor, List[Any]]` (`token_ids: (B,)` → `(B, pred_dim), new_state`)

- [ ] **Step 1: Write `tests/test_gdn2_decoder.py`**
  - Assert exact parameter counts:
    - `token_embedding`: `327,680`
    - 1× GDN-2 block (`use_attention=False`): **`759,364`**
    - 1× Token Attn block (`use_attention=True`): **`533,952`**
    - Full `GDN2HybridPredictionNetwork` (`embedding + 3 GDN2 + 1 Attn + RMSNorm`): **`3,139,980`**
  - Test strict causality: mutating `tokens[:, t+1:]` yields zero diff on `out[:, :t+1]`.
  - Test `forward` vs token-by-token `step` equivalence across `U=30` in `fp32` (`max_abs_diff < 1e-4`).
  - Test constant/bounded state across `U=1..128`: `S.shape == (B, 4, 64, 64)`, `conv_q.shape == (B, 256, 3)`, `attn_kv[0].shape[2] <= 63`.
  - Test `stable_symmetric_erase=True` produces finite outputs and gradients on `U=128` random inputs.
  - Test `fp16` autocast (CPU bfloat16/fp16 or explicit autocast wrapper): `S` stays `torch.float32`, loss and all gradients are finite.
  - Test `U=1` (BOS-only `[0]`, representing empty target `tgt_len=0`) works cleanly.
- [ ] **Step 2: Run test to verify it fails**
  - Run: `zsh -ic 'conda activate ~/conda-env && pytest tests/test_gdn2_decoder.py -v'`
  - Expected: FAIL.
- [ ] **Step 3: Implement `fastconformer_tdt/models/gdn2.py`**
  - Implement exact GDN-2 equations from Spec Section 5.2 with `with torch.amp.autocast(device_type=x.device.type, enabled=False):` around the `fp32` state scan. Initialize `A_log` (e.g., `log(uniform(1, 16))` style or small positive init) and `dt_bias` (e.g., inverse softplus of `[0.001, 0.1]`) so initial decays $\alpha_t \in (0.5, 0.999)$ avoid instant vanishing/exploding.
- [ ] **Step 4: Run test to verify it passes**
  - Run: `zsh -ic 'conda activate ~/conda-env && pytest tests/test_gdn2_decoder.py -v'`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git add fastconformer_tdt/models/gdn2.py tests/test_gdn2_decoder.py && git commit -m "feat: add 3:1 GDN-2 and causal token attention prediction network"`

---

### Task 5: Pure PyTorch `fp32` TDT Loss

**Files:**
- Create: `fastconformer_tdt/models/tdt_loss.py`
- Test: `tests/test_tdt_loss.py`

**Interfaces:**
- Produces:
  - `tdt_loss_fp32(token_logits: Tensor, duration_logits: Tensor, targets: Tensor, enc_lengths: Tensor, target_lengths: Tensor, durations: Sequence[int] = (0, 1, 2, 3, 4), blank_id: int = 0, fastemit_lambda: float = 0.0, reduction: str = "mean") -> Tensor`
    - Shapes: `token_logits: (B, T, U_max+1, V)`, `duration_logits: (B, T, U_max+1, K)`, `targets: (B, U_max)`, `enc_lengths: (B,)`, `target_lengths: (B,)`.
    - Canonical lattice rules from Spec Section 6.1 (disabled autocast, strictly `fp32` unless input is `float64` for gradcheck):
      - `log_p_tok = F.log_softmax(token_logits, dim=-1)`
      - `log_p_dur = F.log_softmax(duration_logits, dim=-1)`
      - `log_p_dur_blank = F.log_softmax(duration_logits.masked_fill(dur_zero_mask, -inf), dim=-1)` (renormalizes blank durations over `d > 0`, forbidding `d=0` on blank).
      - Label transition `(t, u) -> (t+d, u+1)` for `u < U_b`, all `d in durations`, valid iff `t+d < T_b` (`+ fastemit_bonus` if `fastemit_lambda > 0`).
      - Blank transition `(t, u) -> (t+d, u)` for `d > 0`: valid iff `t+d < T_b` when `u < U_b`; when `u == U_b`, any `d > 0` with `t+d >= T_b` contributes via `logaddexp` to `TERMINAL`.
      - Note: keep out-of-place functional DP updates (no in-place overwrites on autograd-tracked tensors!) so PyTorch autograd + `gradcheck` work cleanly.

- [ ] **Step 1: Write `tests/test_tdt_loss.py`**
  - `test_matches_brute_force_path_sum`: random `(B=2, T=3, U=2, V=4, durations=(0, 1, 2))` logits — enumerate every valid path `(t, u) -> (t+d, u')` matching Spec Section 6.1 and assert `torch.allclose(loss, expected, atol=1e-5)`.
  - `test_gradcheck_float64`: `torch.autograd.gradcheck` on `(B=1, T=3, U=2, V=3, durations=(0, 1, 2))` in `float64`.
  - `test_rnnt_equivalence_at_dur_0_1`: with `durations=(0, 1)`, check exact match against a standard RNN-T forward DP (and `torchaudio.functional.rnnt_loss` if installed).
  - `test_padding_invariance`: mutating `token_logits/duration_logits` beyond `enc_lengths[b]` or `target_lengths[b]+1` gives zero diff in loss and valid gradients.
  - `test_short_audio_overshoot_terminates`: `T_b = 1` and `T_b = 2` with `durations=(0, 1, 2, 3, 4)` and `U_b = 0, 1` yield finite loss (never `inf`/`nan`) matching brute force.
  - `test_empty_target_blank_only_path`: `target_lengths = [0, 2]` computes blank-only terminal log-prob for sample 0 cleanly.
  - `test_extreme_logits_and_fp16_autocast`: logits scaled to `±50` inside `fp16` autocast produce finite loss and finite gradients.
- [ ] **Step 2: Run test to verify it fails**
  - Run: `zsh -ic 'conda activate ~/conda-env && pytest tests/test_tdt_loss.py -v'`
  - Expected: FAIL.
- [ ] **Step 3: Implement `fastconformer_tdt/models/tdt_loss.py`**
  - Compute DP per batch in `float32` (preserving `float64` when inputs are `float64` for `gradcheck`), using `torch.logaddexp` out-of-place across `(t, u)` with careful masking for `t + d < T_b` and terminal `u == U_b, t + d >= T_b`.
- [ ] **Step 4: Run test to verify it passes**
  - Run: `zsh -ic 'conda activate ~/conda-env && pytest tests/test_tdt_loss.py -v'`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git add fastconformer_tdt/models/tdt_loss.py tests/test_tdt_loss.py && git commit -m "feat: add pure PyTorch fp32 TDT forward-backward loss"`

---

### Task 6: `JointNetwork`, `FastConformerTDT` & Greedy TDT Decoder

**Files:**
- Create: `fastconformer_tdt/models/tdt.py`
- Test: `tests/test_model_and_decode.py`

**Interfaces:**
- Consumes: `FastConformerTDTConfig`, `FastConformerEncoder`, `GDN2HybridPredictionNetwork`, `tdt_loss_fp32`.
- Produces:
  - `JointNetwork(enc_dim=256, pred_dim=256, joint_dim=256, vocab_size=1280, num_durations=5, dropout=0.0)`
    - `forward(enc_out: Tensor, pred_out: Tensor) -> Tuple[Tensor, Tensor]` (`(B, T, U+1, V), (B, T, U+1, K)`)
    - `forward_step(enc_step: Tensor, pred_step: Tensor) -> Tuple[Tensor, Tensor]` (`(B, V), (B, K)`)
  - `DecodeResult` dataclass: `token_ids: List[int]`, `frame_indices: List[int]`, `timestamps_sec: List[float]`, `durations_emitted: List[int]`, `blank_count: int`, `emit_count: int`.
  - `FastConformerTDT(cfg: FastConformerTDTConfig)`:
    - `encoder`, `decoder`, `joint`
    - `encode(features: Tensor, feature_lengths: Tensor) -> Tuple[Tensor, Tensor]`
    - `compute_loss(features: Tensor, feature_lengths: Tensor, targets: Tensor, target_lengths: Tensor, tdt_chunk_size: Optional[int] = None, reduction: str = "mean") -> Dict[str, Tensor]`
      - Prepends `blank_id=0` to `targets` for `decoder.forward`.
      - When `tdt_chunk_size` is set and `B > tdt_chunk_size`, slices `(enc_out, enc_lens, pred_out, targets, target_lengths)` into micro-chunks of size `tdt_chunk_size` (running `joint` + `tdt_loss_fp32` per chunk and weighting by chunk valid count so the returned scalar loss equals the unchunked loss exactly!).
      - Returns `{"loss": loss, "tdt_loss": loss.detach()}`.
    - `greedy_decode(features: Tensor, feature_lengths: Tensor, max_symbols_per_step: Optional[int] = None) -> List[DecodeResult]`
      - Enforces `t += max(1, d)` on blank and `max_symbols_per_step` (default `cfg.max_symbols_per_step = 10`) on `d=0` non-blank. Advances `decoder.step` only on non-blank emissions. Frame timestamp = `t * (cfg.hop_length * cfg.frame_stack * cfg.subsampling_factor / cfg.sample_rate)` = `t * 0.08` s.

- [ ] **Step 1: Write `tests/test_model_and_decode.py`**
  - Assert **exact total parameter count** of `FastConformerTDT(FastConformerTDTConfig())` is **`48,423,057`**.
  - Assert `compute_loss` with `tdt_chunk_size=1` and `tdt_chunk_size=2` matches unchunked `tdt_chunk_size=None` (`atol=1e-5`) and gradients match (`atol=1e-4`).
  - Assert end-to-end forward/backward works cleanly inside `fp16` autocast (finite loss & grads on encoder, decoder, joint).
  - Assert `greedy_decode` returns `DecodeResult` with valid `timestamps_sec` (`t * 0.08`), `blank_count`, `emit_count`, `durations_emitted`.
  - Test loop guard: monkeypatch `joint.forward_step` to always return `(blank=0, d=0)` → terminates cleanly in `T_b` steps with `token_ids == []`. Monkeypatch to always return `(tok=5, d=0)` → emits at most `T_b * max_symbols_per_step` tokens and terminates cleanly.
  - Test zero-length audio (`feature_lengths = [0, 40]`) returns `token_ids == []` for sample 0 without error.
- [ ] **Step 2: Run test to verify it fails**
  - Run: `zsh -ic 'conda activate ~/conda-env && pytest tests/test_model_and_decode.py -v'`
  - Expected: FAIL.
- [ ] **Step 3: Implement `fastconformer_tdt/models/tdt.py`**
  - Also export `FastConformerTDT` and `JointNetwork` from `fastconformer_tdt/models/__init__.py`.
- [ ] **Step 4: Run test to verify it passes**
  - Run: `zsh -ic 'conda activate ~/conda-env && pytest tests/test_model_and_decode.py -v'`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git add fastconformer_tdt/models/tdt.py fastconformer_tdt/models/__init__.py tests/test_model_and_decode.py && git commit -m "feat: add JointNetwork, FastConformerTDT, chunked loss, and greedy decoder"`

---

### Task 7: Hybrid `MuonP` + `AdamW` Optimizer & Dual-Mode Metrics

**Files:**
- Create: `fastconformer_tdt/training/__init__.py`
- Create: `fastconformer_tdt/training/optim.py` (adapted from `conformer-CTC-encoder/turboctc/training/optim.py`)
- Create: `fastconformer_tdt/training/metrics.py` (adapted + extended from `conformer-CTC-encoder/turboctc/training/metrics.py`)
- Test: `tests/test_optim_and_metrics.py`

**Interfaces:**
- Consumes: `FastConformerTDT`.
- Produces:
  - `partition_parameters_for_muonp(model: nn.Module, non_muon_module_names=..., muon_decoder: bool = True) -> Dict[str, List[nn.Parameter]]`
    - `_DEFAULT_NON_MUON_MODULE_NAMES = ("input_linear", "enc_proj", "pred_proj", "joint_out", "b_proj", "w_proj", "g_a_proj", "g_b_proj", "o_gate_proj", "q_conv", "k_conv", "v_conv", "depthwise_conv")`
    - Always puts biases, 1D params (incl. `A_log`, `dt_bias`), `LayerNorm`, `RMSNorm`, `BatchNorm1d` into `adamw_no_decay`.
    - Always puts `nn.Embedding` (`token_embedding`, `rel_pos_emb`) into `adamw_decay`.
    - When `muon_decoder=False`, routes ALL `decoder.*` parameters to `adamw_decay`/`adamw_no_decay`.
  - `build_optimizer_and_scheduler(..., optimizer_type="muonp", muon_decoder=True, ...)`
  - `compute_dual_cer_wer(references: Sequence[str], hypotheses: Sequence[str]) -> Dict[str, float]` returning `pnc_wer`, `pnc_wer_sub`, `pnc_wer_del`, `pnc_wer_ins`, `pnc_cer`, `norm_wer`, `norm_wer_sub`, `norm_wer_del`, `norm_wer_ins`, `norm_cer`.
  - `compute_duration_stats(results: Sequence[DecodeResult], durations: Sequence[int]) -> Dict[str, Any]` returning `blank_ratio`, `mean_duration`, `duration_hist` (dict `{d: fraction}` covering all `d in durations`).

- [ ] **Step 1: Write `tests/test_optim_and_metrics.py`**
  - Verify `partition_parameters_for_muonp(model)` covers **100%** of trainable params with **zero overlap** and **zero missing**.
  - Verify `b_proj`, `w_proj`, `g_a_proj`, `g_b_proj`, `o_gate_proj`, `q_conv/k_conv/v_conv`, `A_log`, `dt_bias`, `token_embedding`, `input_linear`, `enc_proj`, `pred_proj`, `joint_out`, all `RMSNorm`/`LayerNorm`/`BatchNorm1d`, and all biases are NOT in `muon` group.
  - Verify encoder `q_proj/k_proj/v_proj/o_proj/linear1/linear2/pointwise_lin1/pointwise_lin2` ARE in `muon` group.
  - Verify `muon_decoder=False` excludes every `decoder.*` param from `muon` group.
  - Verify `build_optimizer_and_scheduler(..., optimizer_type="adamw")` and `optimizer_type="muonp"` step cleanly after backward on a tiny synthetic model.
  - Verify `compute_dual_cer_wer(["Halo, Rp50.000! Literally okay."], ["halo rp50000 literally okay"])` gives `pnc_wer > 0` and `norm_wer == 0.0` (Wait: note punctuation stripping on `Rp50.000` vs `rp50000` — strip punctuation consistently in `normalize_indonesian_text` so both match or assert exact expected token behavior!).
  - Verify `compute_duration_stats` returns exact `blank_ratio`, `mean_duration`, and `sum(duration_hist.values()) == pytest.approx(1.0)`.
- [ ] **Step 2: Run test to verify it fails**
  - Run: `zsh -ic 'conda activate ~/conda-env && pytest tests/test_optim_and_metrics.py -v'`
  - Expected: FAIL.
- [ ] **Step 3: Implement `fastconformer_tdt/training/{__init__,optim,metrics}.py`**
  - Add `RMSNorm` to `_collect_special_param_ids` alongside `LayerNorm`, `BatchNorm1d`, `GroupNorm`!
- [ ] **Step 4: Run test to verify it passes**
  - Run: `zsh -ic 'conda activate ~/conda-env && pytest tests/test_optim_and_metrics.py -v'`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git add fastconformer_tdt/training/__init__.py fastconformer_tdt/training/optim.py fastconformer_tdt/training/metrics.py tests/test_optim_and_metrics.py && git commit -m "feat: add hybrid MuonP+AdamW optimizer and dual PnC/normalized metrics"`

---

### Task 8: Streaming Lhotse Shar Data Pipeline & Hydra Configs

**Files:**
- Create: `fastconformer_tdt/data/__init__.py`
- Create: `fastconformer_tdt/data/{records,datasets,samplers,streaming}.py` (adapted from `conformer-CTC-encoder/turboctc/data/`)
- Create: `fastconformer_tdt/data/collate.py` (`collate_tdt_batch`)
- Create: `fastconformer_tdt/data/lhotse/` (adapted verbatim from `conformer-CTC-encoder/turboctc/data/lhotse/` with imports renamed and `numbers_to_words=False` default, preserving streaming HF Shar prefetch & cache)
- Create: `fastconformer_tdt/hydra_config.py`
- Create: `configs/config.yaml`, `configs/model/default.yaml`, `configs/train/{default,overfit,mini,full}.yaml`, `configs/data/{default,lhotse_shar,manifest}.yaml`
- Test: `tests/test_data_and_config.py`

**Interfaces:**
- Produces:
  - `collate_tdt_batch(batch: List[Dict[str, object]]) -> Dict[str, object]` returning `waveforms`, `waveform_lengths`, `targets`, `target_lengths`, optional `texts`.
  - `build_lhotse_dataloader(...)` preserving streaming Lhotse Shar + `DynamicBucketingSampler` + `text_mode="pnc"` + `numbers_to_words=False`.
  - Hydra structured configs for `model`, `train`, `data`.

- [ ] **Step 1: Write `tests/test_data_and_config.py`**
  - Test `collate_tdt_batch` on variable-length waveforms and targets (including a zero-length target `[0]` edge case without crashing).
  - Test `SyntheticSmokeDataset` yields valid non-blank target IDs in `1..1279` and integrates with `collate_tdt_batch`.
  - Test Hydra YAML configs (if `hydra-core` installed; otherwise validate `FastConformerTDTConfig` / `TrainConfig` YAML round-trip) specify `vocab_size: 1280`, `numbers_to_words: false`, `text_mode: pnc`, `amp_dtype: fp16`, `optimizer_type: muonp`, `durations: [0, 1, 2, 3, 4]`.
- [ ] **Step 2: Run test to verify it fails**
  - Run: `zsh -ic 'conda activate ~/conda-env && pytest tests/test_data_and_config.py -v'`
  - Expected: FAIL.
- [ ] **Step 3: Copy/adapt `fastconformer_tdt/data/` (incl. `lhotse/`), create `hydra_config.py` and `configs/`**
  - In `lhotse/cuts.py`, keep `filter_cuts_for_tdt` (alias or replace `filter_cuts_for_ctc`) without imposing CTC's strict `U <= T` bound, filtering only by `min_duration_sec`, `max_duration_sec`, and optional `max_target_len`.
- [ ] **Step 4: Run test to verify it passes**
  - Run: `zsh -ic 'conda activate ~/conda-env && pytest tests/test_data_and_config.py -v'`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git add fastconformer_tdt/data fastconformer_tdt/hydra_config.py configs tests/test_data_and_config.py && git commit -m "feat: add streaming Lhotse Shar data pipeline and Hydra configs"`

---

### Task 9: Lightning Fabric Training Loop, Runtime, Checkpointing & Evaluation

**Files:**
- Create: `fastconformer_tdt/training/runtime.py` (adapted from `conformer-CTC-encoder/turboctc/training/runtime.py`)
- Create: `fastconformer_tdt/training/logging.py` (adapted)
- Create: `fastconformer_tdt/training/checkpoint.py` (adapted)
- Create: `fastconformer_tdt/training/evaluation.py` (adapted for `greedy_decode`, `compute_dual_cer_wer`, `compute_duration_stats`, representative `[DEV]` PnC prints)
- Create: `fastconformer_tdt/training/train_tdt.py` (`_run_overfit_gate`, `train_tdt`, `main`)
- Create: `fastconformer_tdt/train.py` (Hydra entrypoint)
- Test: `tests/test_training_loop.py`

**Interfaces:**
- Consumes: `FastConformerTDT`, `AcousticFrontend`, `build_optimizer_and_scheduler`, `build_lhotse_dataloader`, `collate_tdt_batch`, `compute_dual_cer_wer`, `compute_duration_stats`.
- Produces:
  - `evaluate_validation(model, frontend, val_batches, tokenizer, device, durations) -> Dict[str, Any]` returning `tdt_loss`, `pnc_wer`, `pnc_cer`, `norm_wer`, `norm_cer`, `blank_ratio`, `mean_duration`, `duration_hist`, `samples`.
  - `train_tdt(model_cfg: FastConformerTDTConfig, train_cfg: TrainConfig) -> str` supporting `mode="overfit" | "mini" | "full"`, `fp16` (`16-mixed`) + `GradScaler`, Lightning Fabric DDP (`strategy="ddp"` / `"auto"`), `tdt_chunk_size`, atomic `last.pt` + periodic checkpoints, auto-resume.

- [ ] **Step 1: Write `tests/test_training_loop.py`**
  - CPU smoke test using a tiny config (`num_layers=2, hidden_dim=32, num_heads=2, head_dim=16, pred_dim=32, pred_num_heads=2, pred_head_dim=16, gdn_g_rank=8, joint_dim=32, vocab_size=32, attention_block_size=16, pred_attn_window_size=8`) and `SyntheticSmokeDataset`:
    - Run `mode="overfit"` for 30 steps: verify final `tdt_loss < initial_loss`, no NaN/Inf, checkpoint `last.pt` written.
    - Run resume check: load `last.pt` and run 2 more steps verifying `step` increments continuously and optimizer state loads cleanly.
    - Run `evaluate_validation` verifying returned dict contains `tdt_loss`, `pnc_wer`, `pnc_cer`, `norm_wer`, `norm_cer`, `blank_ratio`, `mean_duration`, `duration_hist`.
- [ ] **Step 2: Run test to verify it fails**
  - Run: `zsh -ic 'conda activate ~/conda-env && pytest tests/test_training_loop.py -v'`
  - Expected: FAIL.
- [ ] **Step 3: Implement `runtime.py`, `logging.py`, `checkpoint.py`, `evaluation.py`, `train_tdt.py`, `train.py`**
  - Ensure `fabric.backward(loss)` runs cleanly with `tdt_chunk_size` (for chunked backward, accumulate grad through `enc_out` and `pred_out` properly or run chunked `compute_loss` inside a single autograd graph — verify no graph break!).
  - Log `val/pnc_wer`, `val/norm_wer`, `val/pnc_cer`, `val/norm_cer`, `val/blank_ratio`, `val/mean_duration`, `val/duration_hist`, `val/tdt_loss`.
- [ ] **Step 4: Run test to verify it passes**
  - Run: `zsh -ic 'conda activate ~/conda-env && pytest tests/test_training_loop.py -v'`
  - Expected: PASS.
- [ ] **Step 5: Commit**
  - `git add fastconformer_tdt/training fastconformer_tdt/train.py tests/test_training_loop.py && git commit -m "feat: add Lightning Fabric DDP training loop and dual-metric evaluation"`

---

### Task 10: Export (`convert.py`), Inference CLI (`inference.py`) & Docs

**Files:**
- Create: `convert.py` (`.pt` → `.safetensors` with `fp32`/`fp16`/`bf16` casting)
- Create: `inference.py` (greedy TDT transcription with optional timestamps)
- Create: `README.md` (architecture summary, param table, Gate 1–4 commands, multi-GPU DDP usage)
- Test: `tests/test_export_and_inference.py`

**Interfaces:**
- Produces:
  - `convert.py`: `--ckpt <path> --output <path> --dtype fp32|fp16|bf16`
  - `inference.py`: `transcribe_waveform(model, frontend, tokenizer, wav, sample_rate=16000, with_timestamps=False) -> Dict[str, Any]`

- [ ] **Step 1: Write `tests/test_export_and_inference.py`**
  - Using tiny `FastConformerTDT` saved to `tmp_path/model.pt`:
    - Convert with `convert.py` (skip safetensors assertion only if `safetensors` is missing, else assert exact tensor keys & round-trip load matches `greedy_decode` outputs identically).
    - Run `transcribe_waveform` on a synthetic `(16000,)` waveform and assert returned dict has `"text"` and (when `with_timestamps=True`) `"tokens"`/`"timestamps_sec"`.
- [ ] **Step 2: Run test to verify it fails**
  - Run: `zsh -ic 'conda activate ~/conda-env && pytest tests/test_export_and_inference.py -v'`
  - Expected: FAIL.
- [ ] **Step 3: Implement `convert.py`, `inference.py`, and `README.md`**
- [ ] **Step 4: Run full test suite**
  - Run: `zsh -ic 'conda activate ~/conda-env && pytest tests/ -v'`
  - Expected: ALL PASS.
- [ ] **Step 5: Commit**
  - `git add convert.py inference.py README.md tests/test_export_and_inference.py && git commit -m "feat: add safetensors export, inference CLI, and README"`

---

## Self-Review Check

- **Spec coverage:** Frontend (Task 1), decoupled `6×64` 24L `k=9` 8× FastConformer encoder (Tasks 2–3), 4L 3:1 GDN-2 + causal token attention decoder with `FFN ff_mult=2` and `fp32` scan (Task 4), pure PyTorch `fp32` TDT loss with canonical boundary/overshoot semantics & all 5 required math tests (Task 5), Joint + `tdt_chunk_size` micro-chunking + greedy decode loop guards & timestamps (Task 6), hybrid `MuonP` + `AdamW` with GDN-2/TDT exclusions & `muon_decoder` + dual PnC/normalized WER/CER & `duration_hist` (Task 7), streaming Lhotse Shar + `vocab_size=1280` `byte_fallback=True` `numbers_to_words=False` + Hydra configs (Task 8), `fp16` Lightning Fabric DDP training loop + Gates 2–4 (Task 9), export + inference + README (Task 10). No `aux_ctc` anywhere.
- **Type & name consistency:** `FastConformerTDTConfig`, `TrainConfig`, `FastConformerTDT`, `GDN2HybridPredictionNetwork`, `GatedDeltaNet2`, `CausalSlidingWindowAttention`, `ChunkedBlockSelfAttention`, `JointNetwork`, `DecodeResult`, `tdt_loss_fp32`, `collate_tdt_batch`, `compute_dual_cer_wer`, `compute_duration_stats`, `train_tdt` match across all tasks.
- **Review Focus coverage:** Every one of the 5 items maps directly to explicit tests in Tasks 1, 3, 4, 5, 6, and 7.
