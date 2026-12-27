"""Configuration dataclasses for FastConformer-TDT (~48.42M) and Lightning Fabric DDP training."""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class FastConformerTDTConfig:
    """Architecture configuration for non-causal FastConformer-TDT (~48.42M parameters).

    - Acoustic frontend: 80 log-Mels + 80 deltas @ 100 Hz -> frame_stack=2 (320-dim @ 50 Hz)
    - Encoder: 24L, D=256, decoupled 6x64 attention (attn_dim=384), ff_mult=4, k=9,
      stride-2 subsampling at layers (0, 1) -> 8x total (12.5 Hz / 80 ms per frame)
    - Prediction Network: strictly causal 4L 3:1 stack [GDN-2, GDN-2, GDN-2, TokenAttn],
      pred_dim=256, 4x64, g_rank=64, short_conv=4, window=64, FFN ff_mult=2
    - Joint Network: joint_dim=256, ReLU, outputs vocab_size + len(durations) = 1285
    """

    # Acoustic front-end (reused from conformer-CTC-encoder)
    sample_rate: int = 16000
    n_mels: int = 80
    n_fft: int = 512
    win_length: int = 400  # 25 ms at 16 kHz
    hop_length: int = 160  # 10 ms -> 100 Hz
    delta_win_length: int = 3
    logmel_floor_db: Optional[float] = 8.0
    frame_stack: int = 2   # 100 Hz -> 50 Hz; (80 logmels + 80 deltas) * 2 = 320
    input_dim: int = 320

    # Non-causal FastConformer encoder
    num_layers: int = 24
    hidden_dim: int = 256
    num_heads: int = 6
    head_dim: int = 64
    ff_mult: int = 4
    conv_kernel_size: int = 9
    conv_expansion_factor: int = 2
    attention_block_size: int = 128
    max_position_embeddings: int = 127
    subsampling_layers: Tuple[int, ...] = (0, 1)

    # Strictly causal 3:1 GDN-2 + Token Attention prediction network
    pred_dim: int = 256
    pred_num_layers: int = 4
    pred_num_heads: int = 4
    pred_head_dim: int = 64
    pred_ff_mult: int = 2
    gdn_g_rank: int = 64
    gdn_conv_kernel_size: int = 4
    stable_symmetric_erase: bool = False
    pred_attn_window_size: int = 64

    # Joint network & TDT
    vocab_size: int = 1280  # <blank>=0, <unk>=1, 256 byte-fallback bytes, 1022 BPE subwords
    blank_id: int = 0
    joint_dim: int = 256
    joint_dropout: float = 0.0
    durations: Tuple[int, ...] = (0, 1, 2, 3, 4)
    fastemit_lambda: float = 0.0
    max_symbols_per_step: int = 10

    # Dropout rates
    block_dropout: float = 0.1
    ffn_hidden_dropout: float = 0.1
    output_dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.n_fft < self.win_length:
            raise ValueError(f"n_fft ({self.n_fft}) must be >= win_length ({self.win_length})")
        if self.delta_win_length < 3 or self.delta_win_length % 2 == 0:
            raise ValueError(
                f"delta_win_length must be an odd integer >= 3, got {self.delta_win_length}"
            )
        if self.num_heads < 1 or self.head_dim < 1:
            raise ValueError("num_heads and head_dim must be >= 1")
        if self.conv_kernel_size < 1 or self.conv_kernel_size % 2 == 0:
            raise ValueError(f"conv_kernel_size must be a positive odd integer, got {self.conv_kernel_size}")
        if self.max_position_embeddings < 1:
            raise ValueError(f"max_position_embeddings must be >= 1, got {self.max_position_embeddings}")
        if self.pred_dim != self.pred_num_heads * self.pred_head_dim:
            raise ValueError(
                f"pred_dim ({self.pred_dim}) must equal pred_num_heads * pred_head_dim "
                f"({self.pred_num_heads} * {self.pred_head_dim})"
            )
        if self.pred_num_layers < 1:
            raise ValueError(f"pred_num_layers must be >= 1, got {self.pred_num_layers}")
        if self.pred_attn_window_size < 1:
            raise ValueError(f"pred_attn_window_size must be >= 1, got {self.pred_attn_window_size}")
        if self.gdn_conv_kernel_size < 1:
            raise ValueError(f"gdn_conv_kernel_size must be >= 1, got {self.gdn_conv_kernel_size}")
        if self.gdn_g_rank < 1:
            raise ValueError(f"gdn_g_rank must be >= 1, got {self.gdn_g_rank}")
        if len(self.durations) < 2:
            raise ValueError(f"durations must contain at least 2 entries, got {self.durations}")
        if any(d < 0 for d in self.durations):
            raise ValueError(f"durations must be non-negative, got {self.durations}")
        if tuple(sorted(set(self.durations))) != tuple(self.durations):
            raise ValueError(f"durations must be strictly increasing, got {self.durations}")
        if 0 not in self.durations:
            raise ValueError(f"durations must include 0 for non-blank same-frame emission, got {self.durations}")
        if not any(d > 0 for d in self.durations):
            raise ValueError(f"durations must include at least one positive value, got {self.durations}")
        if self.blank_id < 0 or self.blank_id >= self.vocab_size:
            raise ValueError(f"blank_id ({self.blank_id}) must be in [0, {self.vocab_size})")
        if self.max_symbols_per_step < 1:
            raise ValueError(f"max_symbols_per_step must be >= 1, got {self.max_symbols_per_step}")

    @property
    def attn_dim(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def num_durations(self) -> int:
        return len(self.durations)

    @property
    def subsampling_factor(self) -> int:
        return 2 ** len(self.subsampling_layers)

    @property
    def total_subsampling_factor(self) -> int:
        return self.frame_stack * self.subsampling_factor

    @property
    def frame_duration_sec(self) -> float:
        return (self.hop_length * self.total_subsampling_factor) / float(self.sample_rate)

    @classmethod
    def fastconformer_tdt_48m(cls, **overrides) -> "FastConformerTDTConfig":
        """Canonical 48.42M non-causal FastConformer-TDT config."""
        return cls(**overrides)


@dataclass
class TrainConfig:
    """Training configuration for FastConformer-TDT with Lightning Fabric fp16 DDP."""

    # Paths & execution
    manifest_path: Optional[str] = None
    val_manifest_path: Optional[str] = None
    shard_urls: Optional[str] = None
    val_shard_urls: Optional[str] = None
    lhotse_cuts_path: Optional[str] = None
    lhotse_recordings_path: Optional[str] = None
    lhotse_supervisions_path: Optional[str] = None
    lhotse_shar_dir: Optional[str] = None
    val_lhotse_cuts_path: Optional[str] = None
    val_lhotse_shar_dir: Optional[str] = None
    tokenizer_path: Optional[str] = None
    output_dir: str = "checkpoints/tdt"
    total_steps: Optional[int] = None
    use_amp: bool = True
    amp_dtype: str = "fp16"  # "fp16" ("16-mixed"), "bf16" ("bf16-mixed"), "fp32" ("32-true"), or "auto"
    device: Optional[str] = None
    strategy: str = "auto"   # Lightning Fabric strategy ("auto", "ddp", etc.)
    smoke_test: bool = False
    mode: str = "full"       # "overfit", "mini", "full"
    init_from: Optional[str] = None
    resume_from: Optional[str] = None

    # Data & batching (streaming Lhotse Shar)
    max_batch_duration_sec: float = 150.0
    grad_accum_steps: int = 4
    balance_alpha: float = 0.8
    min_duration_sec: float = 0.5
    max_duration_sec: float = 25.0
    max_target_len: Optional[int] = 256
    use_bucketed_sampler: bool = True
    num_workers: int = 2
    pin_memory: bool = True
    lhotse_num_buckets: int = 10
    lhotse_buffer_size: int = 2000
    lhotse_shuffle_shards: bool = True
    corpus_weights: Optional[str] = None
    text_mode: str = "pnc"
    numbers_to_words: bool = False
    val_max_samples: int = 100
    val_batch_duration_sec: float = 120.0
    num_dev_samples_to_print: int = 3

    # TDT loss & memory safety
    tdt_chunk_size: Optional[int] = 4
    tdt_reduction: str = "mean"

    # Optimizer & LR schedule (Hybrid MuonP + AdamW default)
    optimizer_type: str = "muonp"  # "muonp" or "adamw"
    muon_decoder: bool = True
    muon_lr: Optional[float] = None
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_polar_express_steps: int = 5
    muon_adjust_lr: str = "match_rms_adamw"
    muon_weight_decay: Optional[float] = None
    weight_decay: float = 0.01
    adamw_betas: Tuple[float, float] = (0.9, 0.95)
    adamw_eps: float = 1e-8
    initial_lr: float = 3e-5
    max_lr: float = 3e-4
    final_lr: float = 1e-6
    warmup_steps: int = 3_000
    anneal_steps: int = 97_000
    warmup_strategy: str = "linear"
    anneal_strategy: str = "cos"
    grad_clip_norm: float = 1.5

    # SpecAugment & waveform noise
    spec_augment_enabled: bool = True
    spec_augment_warmup_steps: int = 2500
    freq_mask_max: int = 20
    freq_mask_num_choices: Tuple[int, ...] = (1, 2)
    freq_mask_skip_prob: float = 0.10
    time_mask_max: int = 80
    time_mask_width_ratio: float = 0.04
    time_mask_num_range: Tuple[int, int] = (1, 4)
    noise_prob: float = 0.15
    noise_bank_path: Optional[str] = None
    snr_db_range: Tuple[float, float] = (0.0, 20.0)
    # Lhotse-native on-the-fly augmentation (used with Lhotse CutSet/Shar dataloading)
    musan_cuts_path: Optional[str] = None
    rir_recordings_path: Optional[str] = None
    rir_prob: float = 0.0
    rir_early_only: bool = False
    speed_perturb_prob: float = 0.0
    speed_perturb_factors: Tuple[float, ...] = (0.85, 0.9, 1.0, 1.1, 1.15)
    lowpass_prob: float = 0.0
    lowpass_freq_range: Tuple[float, float] = (3500.0, 6000.0)
    volume_perturb_prob: float = 0.0
    volume_scale_range: Tuple[float, float] = (0.5, 1.5)
    aug_stream_buffer_size: int = 256
    aug_stream_refresh_every: int = 4

    # Gate / overfit settings
    overfit_steps: int = 500
    overfit_batch_size: int = 8
    seed: int = 42

    # Logging & checkpointing
    log_every_steps: int = 100
    eval_every_steps: int = 500
    save_every_steps: int = 1000
    max_checkpoints: int = 3
    tensorboard_enabled: bool = True
    comet_enabled: bool = False
    comet_project_name: str = "fastcomformer-tdt"
    comet_workspace: Optional[str] = None
    comet_experiment_key: Optional[str] = None
    early_stop_patience: Optional[int] = None

    @classmethod
    def overfit(cls, **overrides) -> "TrainConfig":
        """Gate 2: Single-batch overfit sanity check (dropout=0, SpecAugment off)."""
        cfg = cls(
            mode="overfit",
            total_steps=500,
            overfit_steps=500,
            overfit_batch_size=8,
            max_batch_duration_sec=120.0,
            grad_accum_steps=1,
            tdt_chunk_size=4,
            initial_lr=5e-5,
            max_lr=5e-4,
            final_lr=1e-6,
            warmup_steps=50,
            anneal_steps=450,
            grad_clip_norm=5.0,
            spec_augment_enabled=False,
            noise_prob=0.0,
            log_every_steps=25,
            eval_every_steps=100,
            save_every_steps=500,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    @classmethod
    def mini_50h(cls, **overrides) -> "TrainConfig":
        """Gate 3: 50h validation run on Kaggle T4 (fp16, DDP-ready)."""
        cfg = cls(
            mode="mini",
            max_batch_duration_sec=120.0,
            grad_accum_steps=4,
            tdt_chunk_size=4,
            initial_lr=2e-5,
            max_lr=2.5e-4,
            final_lr=1e-6,
            warmup_steps=1500,
            anneal_steps=8_500,
            grad_clip_norm=2.0,
            spec_augment_enabled=True,
            spec_augment_warmup_steps=500,
            noise_prob=0.10,
            log_every_steps=100,
            eval_every_steps=250,
            save_every_steps=500,
            comet_enabled=True,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    @classmethod
    def full(cls, **overrides) -> "TrainConfig":
        """Gate 4: Full streaming Lhotse Shar training run (fp16, multi-GPU DDP)."""
        cfg = cls(
            mode="full",
            max_batch_duration_sec=120.0,
            grad_accum_steps=4,
            tdt_chunk_size=4,
            initial_lr=3e-5,
            max_lr=3e-4,
            final_lr=1e-6,
            warmup_steps=3_000,
            anneal_steps=97_000,
            grad_clip_norm=1.5,
            spec_augment_enabled=True,
            spec_augment_warmup_steps=2500,
            noise_prob=0.15,
            log_every_steps=100,
            eval_every_steps=500,
            save_every_steps=1000,
            resume_from="auto",
            comet_enabled=True,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg

    @classmethod
    def finetune(cls, **overrides) -> "TrainConfig":
        """Fine-tuning recipe from averaged checkpoint using Lhotse-native augmentations."""
        cfg = cls(
            mode="finetune",
            optimizer_type="adamw",
            muon_decoder=False,
            max_batch_duration_sec=120.0,
            grad_accum_steps=4,
            tdt_chunk_size=4,
            initial_lr=2e-6,
            max_lr=2e-5,
            final_lr=1e-6,
            warmup_steps=500,
            anneal_steps=14_500,
            grad_clip_norm=1.0,
            spec_augment_enabled=True,
            spec_augment_warmup_steps=0,
            freq_mask_max=15,
            time_mask_max=40,
            time_mask_width_ratio=0.03,
            time_mask_num_range=(1, 2),
            noise_prob=0.40,
            snr_db_range=(0.0, 20.0),
            rir_prob=0.20,
            rir_early_only=False,
            speed_perturb_prob=0.30,
            speed_perturb_factors=(0.85, 0.9, 1.0, 1.1, 1.15),
            lowpass_prob=0.15,
            lowpass_freq_range=(3500.0, 6000.0),
            volume_perturb_prob=0.0,
            log_every_steps=100,
            eval_every_steps=500,
            save_every_steps=1000,
            max_checkpoints=5,
            comet_enabled=True,
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg
