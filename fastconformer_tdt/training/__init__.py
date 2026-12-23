"""Training package exports for FastConformer-TDT."""

from fastconformer_tdt.training.metrics import (
    compute_cer_wer_breakdown,
    compute_dual_cer_wer,
    compute_duration_stats,
)
from fastconformer_tdt.training.optim import (
    MuonP,
    build_optimizer,
    build_optimizer_and_scheduler,
    partition_parameters_for_adamw,
    partition_parameters_for_muonp,
)

__all__ = [
    "MuonP",
    "build_optimizer",
    "build_optimizer_and_scheduler",
    "compute_cer_wer_breakdown",
    "compute_dual_cer_wer",
    "compute_duration_stats",
    "partition_parameters_for_adamw",
    "partition_parameters_for_muonp",
]
