"""Train a SentencePiece BPE tokenizer from multiple local/HF text sources using project configs.

Supports combining:
- Multiple local Lhotse Shar directories (reads only `cuts.*.jsonl*`, ignores audio `recording.*.tar`)
- Multiple Hugging Face Lhotse Shar URIs `hf://owner/repo[@rev][/subdir][start:end]`
  (downloads only `cuts.*.jsonl*` metadata via `download_hf_shar_cuts_only`, never audio `.tar`s)
- Multiple local Lhotse `cuts*.jsonl*` / `supervisions*.jsonl*` files
- Multiple JSONL manifests (`text`, `transcript`, or `supervisions`)
- Multiple plain text `.txt` / `.txt.gz` files

Defaults are taken directly from `FastConformerTDTConfig` and `TrainConfig`
(`vocab_size=1280`, `blank_id=0`, `text_mode="pnc"`, `numbers_to_words=False`,
`byte_fallback=True`).

Examples:
    # Multiple HF Shar repos + local Shar folders (text-only, no audio download)
    python train_tokenizer.py \
      --shar_dir hf://org/dataset-a/train hf://org/dataset-b/train[0:20] \
      --shar_dir /path/to/local_shar_1,/path/to/local_shar_2 \
      --model_prefix tokenizer/spm_id_bpe1280

    # Cap per-source sentences so large corpora do not dominate smaller domains
    python train_tokenizer.py \
      --shar_dir hf://org/big-corpus/train hf://org/slang-corpus/train \
      --max_lines_per_source 500000 \
      --model_prefix tokenizer/spm_id_bpe1280

    # Extract normalized corpus only (skip SentencePiece training)
    python train_tokenizer.py \
      --shar_dir /path/to/shar \
      --corpus_path data/tokenizer_corpus.txt \
      --prepare_only
"""

import argparse
import glob
import gzip
import hashlib
import json
import os
import random
import tempfile
from typing import Any, Callable, Iterable, Iterator, List, Optional, Sequence, Tuple

from fastconformer_tdt.config import FastConformerTDTConfig, TrainConfig
from fastconformer_tdt.data.lhotse.common import (
    _extract_shar_shard_key,
    _resolve_manifest_paths,
    _resolve_shar_dirs,
    is_hf_shar_uri,
)
from fastconformer_tdt.data.lhotse.hf_source import download_hf_shar_cuts_only
from fastconformer_tdt.preprocessing.text import (
    IndonesianBPETokenizer,
    normalize_text_for_mode,
)


def _flatten_specs(raw_specs: Optional[Sequence[Any]]) -> List[str]:
    """Flatten repeated / nested / comma-separated CLI path or URI arguments."""
    if not raw_specs:
        return []
    out: List[str] = []
    for entry in raw_specs:
        items = [entry] if isinstance(entry, str) else list(entry)
        for item in items:
            for part in str(item).split(","):
                part = part.strip()
                if part:
                    out.append(part)
    return out


def _open_text_file(path: str):
    """Open plain UTF-8 or `.gz` text files seamlessly."""
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "rt", encoding="utf-8", errors="replace")


def _find_local_shar_cuts(shar_dir: str) -> List[str]:
    """Return sorted `cuts.*.jsonl*` files in a local Lhotse Shar directory (never audio `.tar`)."""
    candidates = sorted(
        os.path.join(shar_dir, name)
        for name in os.listdir(shar_dir)
        if os.path.isfile(os.path.join(shar_dir, name))
        and _extract_shar_shard_key(name, "cuts") is not None
    )
    if candidates:
        return candidates
    # Fallback for non-standard cut names inside a Shar directory.
    fallback = sorted(
        p
        for pat in ("cuts*.jsonl", "cuts*.jsonl.gz", "supervisions*.jsonl", "supervisions*.jsonl.gz")
        for p in glob.glob(os.path.join(shar_dir, pat))
        if os.path.isfile(p)
    )
    return fallback


def _extract_texts_from_json_obj(obj: Any) -> List[str]:
    """Extract raw transcript strings from a Lhotse Cut, Supervision, or JSONL manifest object."""
    if not isinstance(obj, dict):
        return []
    sups = obj.get("supervisions")
    if isinstance(sups, list):
        texts = [str(s.get("text") or "").strip() for s in sups if isinstance(s, dict)]
        texts = [t for t in texts if t]
        if texts:
            return texts
    for key in ("text", "transcript", "sentence"):
        val = obj.get(key)
        if isinstance(val, str):
            stripped = val.strip()
            if stripped:
                return [stripped]
    return []


def _iter_jsonl_texts(path: str) -> Iterator[str]:
    """Yield raw transcript strings from a `.jsonl` or `.jsonl.gz` file."""
    with _open_text_file(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            for text in _extract_texts_from_json_obj(obj):
                yield text


def _iter_plain_texts(path: str) -> Iterator[str]:
    """Yield non-empty lines from a `.txt` or `.txt.gz` file."""
    with _open_text_file(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield line


def _resolve_source_files(
    *,
    shar_specs: Sequence[str],
    cuts_specs: Sequence[str],
    manifest_specs: Sequence[str],
    text_specs: Sequence[str],
    hf_cache_dir: str,
    hf_max_workers: int,
    download_cuts_fn: Callable[..., Tuple[List[Tuple[str, str]], List[str]]] = download_hf_shar_cuts_only,
) -> List[Tuple[str, str, List[str]]]:
    """Resolve all CLI specs into `(source_label, kind, file_paths)` tuples without touching audio.

    `kind` is `"jsonl"` or `"text"`.
    """
    sources: List[Tuple[str, str, List[str]]] = []

    if shar_specs:
        joined = ",".join(shar_specs)
        resolved_shars = _resolve_shar_dirs(joined)
        if not resolved_shars:
            raise FileNotFoundError(f"No valid local Shar directories or hf:// URIs found for: {shar_specs}")
        for shar in resolved_shars:
            if is_hf_shar_uri(shar):
                digest = hashlib.sha1(shar.encode("utf-8")).hexdigest()[:12]
                dest_dir = os.path.join(hf_cache_dir, digest)
                manifest_pairs, _ = download_cuts_fn(
                    uri=shar,
                    dest_dir=dest_dir,
                    max_workers=hf_max_workers,
                )
                cut_files = [local_cached for local_cached, _ in manifest_pairs]
                if not cut_files:
                    raise FileNotFoundError(f"No `cuts.*.jsonl*` files downloaded from: {shar}")
                sources.append((shar, "jsonl", cut_files))
            else:
                cut_files = _find_local_shar_cuts(shar)
                if not cut_files:
                    raise FileNotFoundError(f"No `cuts.*.jsonl*` files found in local Shar dir: {shar}")
                sources.append((shar, "jsonl", cut_files))

    for spec in cuts_specs:
        paths = _resolve_manifest_paths(spec)
        if not paths:
            raise FileNotFoundError(f"No cuts/supervisions files matched: {spec}")
        sources.append((spec, "jsonl", paths))

    for spec in manifest_specs:
        paths = _resolve_manifest_paths(spec)
        if not paths:
            raise FileNotFoundError(f"No manifest files matched: {spec}")
        sources.append((spec, "jsonl", paths))

    for spec in text_specs:
        paths = _resolve_manifest_paths(spec)
        if not paths:
            raise FileNotFoundError(f"No text files matched: {spec}")
        sources.append((spec, "text", paths))

    if not sources:
        raise ValueError(
            "No input sources provided. Pass at least one of "
            "--shar_dir, --cuts_path, --manifest_path, or --text_path."
        )
    return sources


def _collect_normalized_lines(
    raw_iter: Iterable[str],
    *,
    text_mode: str,
    numbers_to_words: bool,
    words_to_numbers: bool,
    min_chars: int,
    max_lines: Optional[int],
    rng: random.Random,
) -> Tuple[List[str], int, int]:
    """Normalize lines from a single source, applying optional reservoir sampling.

    Returns `(kept_lines, total_valid, total_skipped)`.
    """
    if max_lines is None:
        kept: List[str] = []
        skipped = 0
        for raw in raw_iter:
            norm = normalize_text_for_mode(
                raw,
                text_mode=text_mode,
                numbers_to_words=numbers_to_words,
                words_to_numbers=words_to_numbers,
            )
            if len(norm) < min_chars:
                skipped += 1
                continue
            kept.append(norm)
        return kept, len(kept), skipped

    reservoir: List[str] = []
    valid = 0
    skipped = 0
    for raw in raw_iter:
        norm = normalize_text_for_mode(
            raw,
            text_mode=text_mode,
            numbers_to_words=numbers_to_words,
            words_to_numbers=words_to_numbers,
        )
        if len(norm) < min_chars:
            skipped += 1
            continue
        valid += 1
        if len(reservoir) < max_lines:
            reservoir.append(norm)
        else:
            j = rng.randrange(valid)
            if j < max_lines:
                reservoir[j] = norm
    return reservoir, valid, skipped


def build_tokenizer_corpus(
    sources: Sequence[Tuple[str, str, List[str]]],
    output_txt_path: str,
    *,
    text_mode: str = "pnc",
    numbers_to_words: bool = False,
    words_to_numbers: bool = False,
    min_chars: int = 1,
    max_lines_per_source: Optional[int] = None,
    seed: int = 42,
) -> int:
    """Extract, normalize, and write text from resolved sources to `output_txt_path`."""
    out_dir = os.path.dirname(output_txt_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    rng = random.Random(seed)
    total_written = 0

    with open(output_txt_path, "w", encoding="utf-8") as out_fh:
        for label, kind, paths in sources:
            line_iter_fn = _iter_jsonl_texts if kind == "jsonl" else _iter_plain_texts

            def _stream(file_paths: Sequence[str] = paths, fn=line_iter_fn) -> Iterator[str]:
                for path in file_paths:
                    yield from fn(path)

            kept = 0
            valid = 0
            skipped = 0
            if max_lines_per_source is None:
                # Stream directly to disk to keep memory usage constant on large datasets.
                for raw in _stream():
                    norm = normalize_text_for_mode(
                        raw,
                        text_mode=text_mode,
                        numbers_to_words=numbers_to_words,
                        words_to_numbers=words_to_numbers,
                    )
                    if len(norm) < min_chars:
                        skipped += 1
                        continue
                    out_fh.write(norm + "\n")
                    kept += 1
                    valid += 1
            else:
                lines, valid, skipped = _collect_normalized_lines(
                    _stream(),
                    text_mode=text_mode,
                    numbers_to_words=numbers_to_words,
                    words_to_numbers=words_to_numbers,
                    min_chars=min_chars,
                    max_lines=max_lines_per_source,
                    rng=rng,
                )
                for line in lines:
                    out_fh.write(line + "\n")
                kept = len(lines)

            total_written += kept
            print(
                f"[Tokenizer] Source `{label}` ({len(paths)} file(s)): "
                f"kept={kept:,} / valid={valid:,}, skipped={skipped:,}",
                flush=True,
            )

    if total_written == 0:
        raise ValueError("No valid transcripts were extracted after normalization.")
    print(f"[Tokenizer] Total lines written to `{output_txt_path}`: {total_written:,}", flush=True)
    return total_written


def _verify_trained_tokenizer(model_path: str, blank_id: int) -> None:
    """Run a quick round-trip sanity check on the newly trained SentencePiece model."""
    tok = IndonesianBPETokenizer(model_path, blank_id=blank_id)
    sample = "Halo Rp50.000, literally vibe banget! 2026? ~é"
    ids = tok.encode(sample)
    decoded = tok.decode(ids)
    has_blank = blank_id in ids
    print(
        f"[Tokenizer] Verified `{model_path}` (vocab_size={tok.vocab_size}, "
        f"blank_id={tok.blank_id}, blank_in_ids={has_blank})",
        flush=True,
    )
    print(f"[Tokenizer] Sample encode len={len(ids)} | decoded={decoded!r}", flush=True)
    if has_blank:
        raise RuntimeError(f"Encoded IDs unexpectedly contained blank_id={blank_id}.")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments using `FastConformerTDTConfig` and `TrainConfig` defaults."""
    model_cfg = FastConformerTDTConfig()
    train_cfg = TrainConfig()

    p = argparse.ArgumentParser(
        description=(
            "Train FastConformer-TDT SentencePiece BPE tokenizer from multiple local "
            "folders and/or Hugging Face Shar repos (text-only, no audio download)."
        )
    )
    # Input sources (repeatable, space-separated, comma-separated, and globs supported)
    p.add_argument(
        "--shar_dir",
        action="append",
        nargs="+",
        default=None,
        help=(
            "One or more local Lhotse Shar dirs/globs and/or `hf://owner/repo[@rev][/subdir][start:end]` URIs "
            "(comma-separated or repeated). Only `cuts.*.jsonl*` metadata is read/downloaded."
        ),
    )
    p.add_argument(
        "--cuts_path",
        action="append",
        nargs="+",
        default=None,
        help="One or more local Lhotse `cuts*.jsonl(.gz)` or `supervisions*.jsonl(.gz)` paths/globs.",
    )
    p.add_argument(
        "--manifest_path",
        action="append",
        nargs="+",
        default=None,
        help="One or more local JSONL manifest paths/globs (`text`, `transcript`, or `supervisions`).",
    )
    p.add_argument(
        "--text_path",
        action="append",
        nargs="+",
        default=None,
        help="One or more plain text `.txt` / `.txt.gz` paths/globs.",
    )

    # Project-config text normalization defaults
    p.add_argument(
        "--text_mode",
        choices=("pnc", "lowercase"),
        default=train_cfg.text_mode,
        help=f"Text normalization mode matching training config (default: {train_cfg.text_mode}).",
    )
    p.add_argument(
        "--numbers_to_words",
        action=argparse.BooleanOptionalAction,
        default=train_cfg.numbers_to_words,
        help=f"Expand digits to Indonesian words (default: {train_cfg.numbers_to_words}).",
    )
    p.add_argument(
        "--words_to_numbers",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Convert spoken Indonesian number words to digits (default: False).",
    )
    p.add_argument(
        "--min_chars",
        type=int,
        default=1,
        help="Minimum character length after normalization (default: 1).",
    )
    p.add_argument(
        "--max_lines_per_source",
        type=int,
        default=None,
        help="Optional per-source reservoir sample cap (e.g. 500000) to balance multiple corpora.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=train_cfg.seed,
        help=f"Random seed for per-source reservoir sampling (default: {train_cfg.seed}).",
    )

    # SentencePiece BPE settings aligned with FastConformerTDTConfig
    p.add_argument(
        "--model_prefix",
        default=f"tokenizer/spm_id_bpe{model_cfg.vocab_size}",
        help=f"Output SentencePiece model prefix (default: tokenizer/spm_id_bpe{model_cfg.vocab_size}).",
    )
    p.add_argument(
        "--vocab_size",
        type=int,
        default=model_cfg.vocab_size,
        help=f"Tokenizer vocab size matching model config (default: {model_cfg.vocab_size}).",
    )
    p.add_argument(
        "--blank_id",
        type=int,
        default=model_cfg.blank_id,
        help=f"Reserved blank token ID matching model config (default: {model_cfg.blank_id}).",
    )
    p.add_argument(
        "--character_coverage",
        type=float,
        default=1.0,
        help="SentencePiece character coverage (default: 1.0).",
    )
    p.add_argument(
        "--input_sentence_size",
        type=int,
        default=2_000_000,
        help="Maximum shuffled sentences sampled by SentencePieceTrainer (default: 2000000).",
    )
    p.add_argument(
        "--byte_fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable UTF-8 byte fallback so rare/foreign symbols avoid <unk> (default: True).",
    )
    p.add_argument(
        "--num_threads",
        type=int,
        default=None,
        help="Number of SentencePiece training threads (default: auto CPU count).",
    )

    # HF download & corpus output handling
    p.add_argument(
        "--hf_cache_dir",
        default=os.path.join(tempfile.gettempdir(), "fastconformer_tdt_tok_cuts"),
        help="Temporary directory metadata key for HF Shar cuts-only downloads.",
    )
    p.add_argument(
        "--hf_max_workers",
        type=int,
        default=8,
        help="Parallel worker count when downloading HF Shar `cuts.*.jsonl*` metadata (default: 8).",
    )
    p.add_argument(
        "--corpus_path",
        default=None,
        help="Path to write normalized text corpus. If omitted, a temporary file is used and removed after training.",
    )
    p.add_argument(
        "--keep_corpus",
        action="store_true",
        help="Keep the generated corpus file next to `--model_prefix` when `--corpus_path` is omitted.",
    )
    p.add_argument(
        "--prepare_only",
        action="store_true",
        help="Only extract and normalize the text corpus without running SentencePiece training.",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> str:
    """CLI entrypoint to prepare text corpus and train the SentencePiece BPE tokenizer."""
    args = parse_args(argv)
    if args.blank_id != 0:
        raise ValueError(
            f"IndonesianBPETokenizer.train reserves pad_id=0 for <blank>; got blank_id={args.blank_id}."
        )
    if args.max_lines_per_source is not None and args.max_lines_per_source < 1:
        raise ValueError(f"--max_lines_per_source must be >= 1, got {args.max_lines_per_source}.")

    sources = _resolve_source_files(
        shar_specs=_flatten_specs(args.shar_dir),
        cuts_specs=_flatten_specs(args.cuts_path),
        manifest_specs=_flatten_specs(args.manifest_path),
        text_specs=_flatten_specs(args.text_path),
        hf_cache_dir=args.hf_cache_dir,
        hf_max_workers=args.hf_max_workers,
    )

    cleanup_corpus = False
    if args.corpus_path:
        corpus_path = args.corpus_path
    elif args.prepare_only or args.keep_corpus:
        out_dir = os.path.dirname(args.model_prefix) or "."
        corpus_path = os.path.join(out_dir, "tokenizer_corpus.txt")
    else:
        out_dir = os.path.dirname(args.model_prefix) or "."
        os.makedirs(out_dir, exist_ok=True)
        fd, corpus_path = tempfile.mkstemp(prefix="tokenizer_corpus_", suffix=".txt", dir=out_dir)
        os.close(fd)
        cleanup_corpus = True

    print(
        f"[Tokenizer] Config: vocab_size={args.vocab_size}, blank_id={args.blank_id}, "
        f"text_mode={args.text_mode!r}, numbers_to_words={args.numbers_to_words}, "
        f"words_to_numbers={args.words_to_numbers}, byte_fallback={args.byte_fallback}, "
        f"input_sentence_size={args.input_sentence_size}",
        flush=True,
    )

    try:
        build_tokenizer_corpus(
            sources,
            corpus_path,
            text_mode=args.text_mode,
            numbers_to_words=args.numbers_to_words,
            words_to_numbers=args.words_to_numbers,
            min_chars=args.min_chars,
            max_lines_per_source=args.max_lines_per_source,
            seed=args.seed,
        )
        if args.prepare_only:
            return corpus_path

        model_path = IndonesianBPETokenizer.train(
            input_txt_path=corpus_path,
            model_prefix=args.model_prefix,
            vocab_size=args.vocab_size,
            character_coverage=args.character_coverage,
            input_sentence_size=args.input_sentence_size,
            num_threads=args.num_threads,
            byte_fallback=args.byte_fallback,
        )
        _verify_trained_tokenizer(model_path, blank_id=args.blank_id)
        return model_path
    finally:
        if cleanup_corpus and os.path.exists(corpus_path):
            os.remove(corpus_path)


if __name__ == "__main__":
    main()
