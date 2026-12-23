"""Data record dataclasses and shared utterance text/token encoding helpers."""

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

from fastconformer_tdt.preprocessing.text import normalize_text_for_mode


@dataclass
class UtteranceRecord:
    """Metadata entry for a single Stage 1 training utterance."""

    audio_path: Optional[str]
    duration_sec: float
    dataset_name: str
    token_ids: List[int]
    text: Optional[str] = None
    utt_id: Optional[str] = None


def encode_utterance_text(
    raw_text: Optional[str],
    *,
    precomputed_token_ids: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
    normalize: bool = True,
    text_mode: str = "lowercase",
    numbers_to_words: Optional[bool] = None,
) -> Optional[Tuple[Optional[str], List[int]]]:
    """Normalize and tokenize an utterance transcript, or return precomputed token IDs."""
    if precomputed_token_ids is not None:
        text_val = str(raw_text) if raw_text is not None else None
        return text_val, [int(t) for t in precomputed_token_ids]

    if tokenizer is None or raw_text is None:
        return None

    clean_text = (
        normalize_text_for_mode(
            str(raw_text), text_mode=text_mode, numbers_to_words=numbers_to_words
        )
        if normalize
        else str(raw_text).strip()
    )
    return clean_text, tokenizer.encode(clean_text)
