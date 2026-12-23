"""ASR evaluation metrics for TDT: dual PnC + normalized CER/WER (Sub/Del/Ins) and duration stats."""

import re
from typing import Any, Dict, List, Sequence, Tuple

_STRIP_PUNCT_RE = re.compile(r"[^a-z0-9\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def _normalize_for_eval(text: str) -> str:
    """Lowercase and strip punctuation for normalized WER/CER comparison."""
    lowered = text.lower()
    cleaned = _STRIP_PUNCT_RE.sub("", lowered)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def _edit_ops(ref: Sequence[str], hyp: Sequence[str]) -> Tuple[int, int, int]:
    """Compute (substitutions, deletions, insertions) via Wagner-Fischer DP."""
    n = len(ref)
    m = len(hyp)
    prev: List[Tuple[int, int, int, int]] = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        curr: List[Tuple[int, int, int, int]] = [(i, 0, i, 0)] + [(0, 0, 0, 0)] * m
        r_tok = ref[i - 1]
        for j in range(1, m + 1):
            if r_tok == hyp[j - 1]:
                curr[j] = prev[j - 1]
            else:
                sub_c = prev[j - 1]
                del_c = prev[j]
                ins_c = curr[j - 1]
                cand_sub = (sub_c[0] + 1, sub_c[1] + 1, sub_c[2], sub_c[3])
                cand_del = (del_c[0] + 1, del_c[1], del_c[2] + 1, del_c[3])
                cand_ins = (ins_c[0] + 1, ins_c[1], ins_c[2], ins_c[3] + 1)
                curr[j] = min(cand_sub, cand_del, cand_ins, key=lambda x: x[0])
        prev = curr
    _, sub, deletion, insertion = prev[m]
    return sub, deletion, insertion


def compute_cer_wer_breakdown(
    references: Sequence[str],
    hypotheses: Sequence[str],
) -> Dict[str, float]:
    """Compute CER and WER with Substitutions / Deletions / Insertions breakdown."""
    total_chars = 0
    char_errs = 0
    total_words = 0
    word_sub = 0
    word_del = 0
    word_ins = 0

    for ref, hyp in zip(references, hypotheses):
        ref_chars = list(ref.strip())
        hyp_chars = list(hyp.strip())
        c_sub, c_del, c_ins = _edit_ops(ref_chars, hyp_chars)
        total_chars += len(ref_chars)
        char_errs += c_sub + c_del + c_ins

        ref_words = ref.strip().split()
        hyp_words = hyp.strip().split()
        w_sub, w_del, w_ins = _edit_ops(ref_words, hyp_words)
        total_words += len(ref_words)
        word_sub += w_sub
        word_del += w_del
        word_ins += w_ins

    denom_c = max(1, total_chars)
    denom_w = max(1, total_words)
    return {
        "cer": char_errs / denom_c,
        "wer": (word_sub + word_del + word_ins) / denom_w,
        "wer_sub": word_sub / denom_w,
        "wer_del": word_del / denom_w,
        "wer_ins": word_ins / denom_w,
        "ref_words": float(total_words),
        "ref_chars": float(total_chars),
    }


def compute_dual_cer_wer(
    references: Sequence[str],
    hypotheses: Sequence[str],
) -> Dict[str, float]:
    """Compute both PnC (case & punctuation preserved) and normalized (lowercase, no punct) WER/CER."""
    pnc = compute_cer_wer_breakdown(references, hypotheses)
    norm_refs = [_normalize_for_eval(r) for r in references]
    norm_hyps = [_normalize_for_eval(h) for h in hypotheses]
    norm = compute_cer_wer_breakdown(norm_refs, norm_hyps)
    return {
        "pnc_wer": pnc["wer"],
        "pnc_wer_sub": pnc["wer_sub"],
        "pnc_wer_del": pnc["wer_del"],
        "pnc_wer_ins": pnc["wer_ins"],
        "pnc_cer": pnc["cer"],
        "norm_wer": norm["wer"],
        "norm_wer_sub": norm["wer_sub"],
        "norm_wer_del": norm["wer_del"],
        "norm_wer_ins": norm["wer_ins"],
        "norm_cer": norm["cer"],
    }


def compute_duration_stats(
    results: Sequence[Any],
    durations: Sequence[int] = (0, 1, 2, 3, 4),
) -> Dict[str, Any]:
    """Aggregate blank_ratio, mean_duration, and duration_hist across greedy DecodeResult objects."""
    total_blanks = 0
    total_emits = 0
    dur_counts: Dict[int, int] = {int(d): 0 for d in durations}
    dur_total = 0
    dur_sum = 0

    for res in results:
        total_blanks += int(getattr(res, "blank_count", 0))
        total_emits += int(getattr(res, "emit_count", 0))
        for d in getattr(res, "durations_emitted", []):
            di = int(d)
            dur_counts[di] = dur_counts.get(di, 0) + 1
            dur_total += 1
            dur_sum += di

    total_steps = total_blanks + total_emits
    blank_ratio = (total_blanks / float(total_steps)) if total_steps > 0 else 1.0
    mean_duration = (dur_sum / float(dur_total)) if dur_total > 0 else 0.0
    if dur_total > 0:
        duration_hist = {d: dur_counts[d] / float(dur_total) for d in sorted(dur_counts.keys())}
    else:
        duration_hist = {d: 0.0 for d in sorted(dur_counts.keys())}

    return {
        "blank_ratio": blank_ratio,
        "mean_duration": mean_duration,
        "duration_hist": duration_hist,
    }
