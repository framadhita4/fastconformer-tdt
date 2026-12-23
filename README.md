# FastConformer-TDT (~48.42M)

Pure-PyTorch implementation of a non-causal **FastConformer + Token-and-Duration Transducer (TDT)** ASR model with a strictly causal **3:1 Gated DeltaNet-2 (GDN-2) + Causal Token Attention** Prediction Network (inspired by NVIDIA Parakeet TDT v3 and E-Gaborformer), trained with **Lightning Fabric `fp16` multi-GPU DDP** and **hybrid `MuonP` + `AdamW`**.

## Architecture Summary (~48,423,057 params)

| Component | Spec | Exact Params |
| :--- | :--- | ---: |
| Acoustic Frontend | 80 log-Mel + 80 delta @ 100 Hz → `frame_stack=2` (`320`-dim @ 50 Hz) | 0 |
| Encoder | Non-causal 24L, `D=256`, decoupled `6×64` (`attn_dim=384`), `ff_mult=4`, `k=9`, stride-2 at layers `0, 1` (**8× total → 12.5 Hz / 80 ms**), `ChunkedBlockSelfAttention` (`EFFICIENT_ATTENTION` + Shaw rel_pos) | 44,821,248 |
| Token Embedding | `V=1280` (`<blank>=0`, `<unk>=1`, 256 UTF-8 byte fallback + 1,022 BPE subwords), `D=256` | 327,680 |
| Prediction Network | Strictly causal 4L **3:1** `[GDN-2, GDN-2, GDN-2, CausalTokenAttn]`, `pred_dim=256`, `4×64`, `g_rank=64`, `short_conv=4`, `window=64`, `FFN ff_mult=2`, `fp32` state scan + final `RMSNorm` | 2,812,300 |
| Joint Network | Additive `256 → 256`, `ReLU`, output `1280 + 5 = 1285` (`durations=[0, 1, 2, 3, 4]`) | 461,829 |
| **Total** | Pure TDT (no `aux_ctc` head) | **48,423,057** |

## Key Defaults
- **Text & Tokenizer:** `text_mode="pnc"`, `numbers_to_words=False`, SentencePiece BPE `vocab_size=1280` with `byte_fallback=True` (`<blank>=0`).
- **Precision & DDP:** `amp_dtype="fp16"` (`16-mixed`) + `GradScaler`, Lightning Fabric DDP (`strategy="ddp"` / `"auto"`). TDT forward-backward lattice and GDN-2 recurrent state update strictly run in `fp32`.
- **Memory Safety:** Batch micro-chunking `tdt_chunk_size=4` inside Joint + `tdt_loss_fp32`.
- **Optimizer:** Hybrid `MuonP` (encoder 2D hidden + optional decoder `q/k/v/o_proj`/FFN via `muon_decoder=True`) + `AdamW` (all GDN-2 gates `b/w/g_a/g_b/o_gate`, short convs, `A_log`/`dt_bias`, embeddings, `input_linear`, Joint Network, norms, biases). Switchable via `--optimizer adamw`.
- **Metrics:** Dual **PnC WER/CER** and **normalized WER/CER** (lowercase, punctuation stripped), `blank_ratio`, `mean_duration`, and `duration_hist`.

## Usage (Kaggle / Multi-GPU DDP)

```bash
# Gate 1: Train SentencePiece BPE tokenizer (text-only, supports multiple local & HF Shar repos)
python train_tokenizer.py \
  --shar_dir hf://org/dataset-a/train hf://org/dataset-b/train[0:20] \
  --shar_dir /path/to/local_shar_1,/path/to/local_shar_2 \
  --model_prefix tokenizer/spm_id_bpe1280

# Gate 2: Single-batch overfit sanity check
python -m fastconformer_tdt.training.train_tdt --preset overfit \
  --lhotse_shar_dir /path/to/shar --tokenizer /path/to/spm_id_bpe1280.model \
  --output_dir checkpoints/gate2_overfit

# Gate 3: 50h validation run on Kaggle T4 (fp16)
python -m fastconformer_tdt.training.train_tdt --preset mini \
  --lhotse_shar_dir /path/to/shar_50h --val_lhotse_shar_dir /path/to/val_shar \
  --tokenizer /path/to/spm_id_bpe1280.model --output_dir checkpoints/gate3_mini

# Gate 4: Full streaming Lhotse Shar training (2x T4 DDP)
torchrun --nproc_per_node=2 -m fastconformer_tdt.training.train_tdt --preset full \
  --lhotse_shar_dir /path/to/shar_full --val_lhotse_shar_dir /path/to/val_shar \
  --tokenizer /path/to/spm_id_bpe1280.model --strategy ddp --amp_dtype fp16 \
  --tdt_chunk_size 4 --output_dir /kaggle/working/checkpoints/tdt_48m

# Hydra entrypoint
python -m fastconformer_tdt.train data.lhotse_shar_dir=/path/to/shar data.tokenizer_path=/path/to/spm.model

# Export to safetensors
python convert.py --ckpt checkpoints/tdt_48m/best.pt --output model_fp16.safetensors --dtype fp16

# Greedy inference with timestamps
python inference.py --ckpt model_fp16.safetensors --tokenizer /path/to/spm.model --audio sample.wav --timestamps
```

## Design & Plan Docs
- Spec: [2026-12-23-fastcomformer-tdt-design.md](docs/superpowers/specs/2026-12-23-fastcomformer-tdt-design.md)
- Plan: [2026-12-23-fastcomformer-tdt.md](docs/superpowers/plans/2026-12-23-fastcomformer-tdt.md)
