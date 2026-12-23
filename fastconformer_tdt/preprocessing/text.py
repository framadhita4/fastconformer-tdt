"""Indonesian text normalization, number-to-words, CTC length checks, and SentencePiece BPE tokenizer."""

import math
import os
import re
import unicodedata
from typing import List, Optional, Sequence, Tuple

_ANNOTATION_RE = re.compile(r"(\[[^\]]*\]|<[^>]*>|\([^)]*\))")
_NON_WORD_RE = re.compile(r"[^a-z0-9\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")
_PNC_NON_ALLOWED_RE = re.compile(r"[^A-Za-z0-9\s.,?!:;\-]")
_PNC_REPEAT_PUNCT_RE = re.compile(r"([.,?!:;])\1+")
_PNC_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,?!:;])")
_PNC_SPACE_AFTER_PUNCT_RE = re.compile(r"([.,?!:;])([A-Za-z])|(?<!\d)([?!;])(\d)|(?<!\d)([.,:])(\d)")
_PNC_LEADING_PUNCT_RE = re.compile(r"^[\s.,?!:;\-]+")

_ONES = (
    "nol",
    "satu",
    "dua",
    "tiga",
    "empat",
    "lima",
    "enam",
    "tujuh",
    "delapan",
    "sembilan",
)
_SCALE_UNITS = (
    (10**12, "triliun"),
    (10**9, "miliar"),
    (10**6, "juta"),
    (10**3, "ribu"),
)

_ORDINAL_RE = re.compile(r"\b(ke)-(\d+)\b", flags=re.IGNORECASE)
_CURRENCY_RP_RE = re.compile(r"\bRp\.?\s*(\d+(?:[.,]\d+)*)(?:,-)?", flags=re.IGNORECASE)
_PERCENT_RE = re.compile(r"(?<![A-Za-z0-9])(\d+(?:[.,]\d+)*)\s*%")
_GENERAL_NUM_RE = re.compile(r"(?<![A-Za-z0-9])(\d+(?:[.,]\d+)*)(?![A-Za-z0-9])")

_WORD_TO_DIGIT = {
    "nol": 0,
    "satu": 1,
    "dua": 2,
    "tiga": 3,
    "empat": 4,
    "lima": 5,
    "enam": 6,
    "tujuh": 7,
    "delapan": 8,
    "sembilan": 9,
}
_WORD_TO_TEEN_UNIT = {
    "sepuluh": 10,
    "sebelas": 11,
}
_WORD_TO_FIXED_SCALE = {
    "seratus": 100,
    "seribu": 1000,
    "sejuta": 10**6,
    "semiliar": 10**9,
    "semilyar": 10**9,
    "setriliun": 10**12,
}
_WORD_TO_MULT_SCALE = {
    "ribu": 10**3,
    "juta": 10**6,
    "miliar": 10**9,
    "milyar": 10**9,
    "triliun": 10**12,
}
_NUMBER_WORDS_SET = frozenset(
    {
        *_WORD_TO_DIGIT.keys(),
        *_WORD_TO_TEEN_UNIT.keys(),
        *_WORD_TO_FIXED_SCALE.keys(),
        *_WORD_TO_MULT_SCALE.keys(),
        "belas",
        "puluh",
        "ratus",
    }
)
_NUMERIC_PREV_CUES = frozenset(
    {
        "tahun",
        "pukul",
        "jam",
        "tanggal",
        "nomor",
        "no",
        "pasal",
        "ayat",
        "bab",
        "halaman",
        "hal",
        "kelas",
        "lantai",
        "level",
        "kode",
        "usia",
        "umur",
        "poin",
        "skor",
        "rp",
        "rupiah",
    }
)
_NUMERIC_NEXT_UNITS = frozenset(
    {
        "persen",
        "rupiah",
        "km",
        "cm",
        "mm",
        "kg",
        "mg",
        "ml",
        "meter",
        "kilometer",
        "sentimeter",
        "milimeter",
        "kilogram",
        "gram",
        "liter",
        "detik",
        "menit",
        "derajat",
        "ribu",
        "juta",
        "miliar",
        "milyar",
        "triliun",
    }
)
_ITN_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+|\s+|[^\w\s]+")


def _int_to_words(n: int) -> str:
    if n < 0:
        return f"minus {_int_to_words(-n)}"
    if n < 10:
        return _ONES[n]
    if n == 10:
        return "sepuluh"
    if n == 11:
        return "sebelas"
    if n < 20:
        return f"{_ONES[n - 10]} belas"
    if n < 100:
        tens, rem = divmod(n, 10)
        return f"{_ONES[tens]} puluh" + (f" {_ONES[rem]}" if rem else "")
    if n < 200:
        rem = n - 100
        return "seratus" + (f" {_int_to_words(rem)}" if rem else "")
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        return f"{_ONES[hundreds]} ratus" + (f" {_int_to_words(rem)}" if rem else "")
    if n < 2000:
        rem = n - 1000
        return "seribu" + (f" {_int_to_words(rem)}" if rem else "")
    for scale_val, scale_name in _SCALE_UNITS:
        if n >= scale_val:
            major, rem = divmod(n, scale_val)
            head = f"{_int_to_words(major)} {scale_name}"
            return head if rem == 0 else f"{head} {_int_to_words(rem)}"
    return " ".join(_ONES[int(ch)] for ch in str(n))


def _digits_to_words(digits: str) -> str:
    return " ".join(_ONES[int(ch)] for ch in digits if ch.isdigit())


def indonesian_number_to_words(token: str) -> str:
    """Convert an Arabic numeric token (integer, thousand-grouped, or decimal) into Indonesian words."""
    tok = token.strip()
    if not tok:
        return tok

    if re.fullmatch(r"\d+", tok):
        if len(tok) > 1 and tok.startswith("0"):
            return _digits_to_words(tok)
        if len(tok) > 15:
            return _digits_to_words(tok)
        return _int_to_words(int(tok))

    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", tok):
        cleaned = tok.replace(".", "")
        if len(cleaned) > 15:
            return _digits_to_words(cleaned)
        return _int_to_words(int(cleaned))

    if re.fullmatch(r"\d{1,3}(?:,\d{3}){2,}", tok):
        cleaned = tok.replace(",", "")
        if len(cleaned) > 15:
            return _digits_to_words(cleaned)
        return _int_to_words(int(cleaned))

    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+,\d+", tok):
        int_part, frac_part = tok.split(",", 1)
        return f"{indonesian_number_to_words(int_part)} koma {_digits_to_words(frac_part)}"

    if re.fullmatch(r"\d+[.,]\d+", tok):
        sep = "," if "," in tok else "."
        int_part, frac_part = tok.split(sep, 1)
        return f"{indonesian_number_to_words(int_part)} koma {_digits_to_words(frac_part)}"

    parts = [indonesian_number_to_words(p) for p in re.split(r"[.,]+", tok) if p]
    return " ".join(parts)


def normalize_indonesian_numbers(text: str) -> str:
    """Expand Arabic numerals, Rp currencies, percentages, and `ke-N` ordinals into Indonesian words."""
    if not any(ch.isdigit() for ch in text):
        return text

    def _replace_ordinal(match: re.Match) -> str:
        prefix = match.group(1)
        num_str = match.group(2)
        words = indonesian_number_to_words(num_str)
        combined = f"ke{words}"
        if prefix[0].isupper():
            return combined[0].upper() + combined[1:]
        return combined

    def _replace_rp(match: re.Match) -> str:
        return f"{indonesian_number_to_words(match.group(1))} rupiah"

    def _replace_percent(match: re.Match) -> str:
        return f"{indonesian_number_to_words(match.group(1))} persen"

    def _replace_general(match: re.Match) -> str:
        return indonesian_number_to_words(match.group(1))

    out = _ORDINAL_RE.sub(_replace_ordinal, text)
    out = _CURRENCY_RP_RE.sub(_replace_rp, out)
    out = _PERCENT_RE.sub(_replace_percent, out)
    out = _GENERAL_NUM_RE.sub(_replace_general, out)
    return _MULTI_SPACE_RE.sub(" ", out).strip()


def _is_hyphen_adjacent(tokens: Sequence[str], idx: int) -> bool:
    if idx > 0 and tokens[idx - 1] == "-":
        return True
    if idx + 1 < len(tokens) and tokens[idx + 1] == "-":
        return True
    return False


def _prev_word_lower(tokens: Sequence[str], idx: int) -> str:
    j = idx - 1
    while j >= 0:
        if tokens[j].isspace():
            j -= 1
            continue
        return tokens[j].lower().rstrip(".")
    return ""


def _next_word_lower(tokens: Sequence[str], idx: int) -> str:
    j = idx + 1
    while j < len(tokens):
        if tokens[j].isspace():
            j += 1
            continue
        return tokens[j].lower()
    return ""


def _parse_indonesian_cardinal_from(
    tokens: Sequence[str],
    start_idx: int,
) -> Optional[Tuple[str, int, int]]:
    """Parse one cardinal/digit-sequence span starting at `start_idx`.

    Returns `(formatted_number, end_idx_exclusive, word_count)` or `None` if no valid number starts here.
    """
    n = len(tokens)
    i = start_idx
    if i >= n or _is_hyphen_adjacent(tokens, i):
        return None

    first = tokens[i].lower()
    if first not in _NUMBER_WORDS_SET:
        return None
    if first in ("belas", "puluh", "ratus") or first in _WORD_TO_MULT_SCALE:
        return None

    total = 0
    group = 0
    current = 0
    has_current = False
    last_scale: Optional[int] = None
    last_group_rank = 4  # 4=none, 3=hundreds, 2=tens/teens, 1=ones
    digit_seq: List[str] = []
    digit_mode = False
    word_count = 0
    last_word_end = start_idx

    while i < n:
        if word_count > 0:
            if not tokens[i].isspace():
                break
            nxt = i + 1
            if nxt >= n or _is_hyphen_adjacent(tokens, nxt):
                break
            word = tokens[nxt].lower()
            if word not in _NUMBER_WORDS_SET:
                break
            step_idx = nxt
        else:
            word = tokens[i].lower()
            step_idx = i

        if digit_mode:
            if word in _WORD_TO_DIGIT:
                digit_seq.append(str(_WORD_TO_DIGIT[word]))
                word_count += 1
                last_word_end = step_idx + 1
                i = last_word_end
                continue
            break

        if word in _WORD_TO_DIGIT:
            d = _WORD_TO_DIGIT[word]
            if word_count == 1 and has_current and group == 0 and total == 0:
                # e.g. "nol delapan satu dua" -> digit-by-digit sequence
                # Peek ahead: if followed by belas/puluh/ratus/scale, do NOT enter digit mode (split instead).
                look = step_idx + 1
                nxt_word = ""
                if look + 1 < n and tokens[look].isspace() and not _is_hyphen_adjacent(tokens, look + 1):
                    nxt_word = tokens[look + 1].lower()
                if nxt_word in ("belas", "puluh", "ratus") or nxt_word in _WORD_TO_MULT_SCALE:
                    break
                digit_mode = True
                digit_seq = [str(current), str(d)]
                word_count += 1
                last_word_end = step_idx + 1
                i = last_word_end
                continue
            if has_current or last_group_rank == 1:
                break
            current = d
            has_current = True
            last_group_rank = 1
        elif word in _WORD_TO_TEEN_UNIT:
            if word_count > 0 and (has_current or last_group_rank <= 2):
                break
            group += _WORD_TO_TEEN_UNIT[word]
            current = 0
            has_current = False
            last_group_rank = 2
        elif word == "belas":
            if not has_current or not (2 <= current <= 9) or (group % 100) >= 10:
                break
            group += 10 + current
            current = 0
            has_current = False
            last_group_rank = 2
        elif word == "puluh":
            if not has_current or not (2 <= current <= 9) or (group % 100) >= 10:
                break
            group += current * 10
            current = 0
            has_current = False
            last_group_rank = 2
        elif word == "ratus":
            if not has_current or not (1 <= current <= 9) or group >= 100:
                break
            group += current * 100
            current = 0
            has_current = False
            last_group_rank = 3
        elif word in _WORD_TO_FIXED_SCALE:
            scale = _WORD_TO_FIXED_SCALE[word]
            if scale == 100:
                if word_count > 0 and (has_current or group >= 100):
                    break
                group += 100
                current = 0
                has_current = False
                last_group_rank = 3
            else:
                if last_scale is not None and scale >= last_scale:
                    break
                if has_current or group > 0:
                    break
                total += scale
                last_scale = scale
                last_group_rank = 4
        elif word in _WORD_TO_MULT_SCALE:
            scale = _WORD_TO_MULT_SCALE[word]
            if last_scale is not None and scale >= last_scale:
                break
            mult = group + (current if has_current else 0)
            if mult <= 0:
                break
            total += mult * scale
            group = 0
            current = 0
            has_current = False
            last_scale = scale
            last_group_rank = 4
        else:
            break

        word_count += 1
        last_word_end = step_idx + 1
        i = last_word_end

    if word_count == 0:
        return None
    if digit_mode:
        # Avoid merging prose ranges like "satu dua hari" -> "12 hari";
        # keep digit-by-digit conversion for leading "nol" or 3+ consecutive digits.
        if digit_seq[0] == "0" or len(digit_seq) >= 3:
            return "".join(digit_seq), last_word_end, word_count
        # Otherwise return just the first digit so preceding cues (e.g. "pukul lima") still apply.
        return digit_seq[0], start_idx + 1, 1
    value = total + group + (current if has_current else 0)
    return str(value), last_word_end, word_count


def indonesian_words_to_numbers(
    text: str,
    convert_single_digit: bool = False,
) -> str:
    """Convert verbose Indonesian spoken numbers (e.g. `'seribu sembilan ratus sembilan puluh'`) to digits (`'1990'`).

    By default (`convert_single_digit=False`), multi-word numbers, values >= 10, decimals (`koma`),
    digit sequences (`nol delapan satu dua`), and single digits with numeric cues (`tahun`, `pukul`,
    `nomor`, `persen`, etc.) are converted while avoiding prose false positives like `'salah satu'`.
    """
    if not text:
        return text

    tokens = _ITN_TOKEN_RE.findall(text)
    if not tokens:
        return text

    out: List[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        parsed = _parse_indonesian_cardinal_from(tokens, i)
        if parsed is None:
            out.append(tokens[i])
            i += 1
            continue

        num_str, end_idx, word_count = parsed
        total_words = word_count

        # Check optional decimal part: `<int> koma <digit|cardinal...>`
        frac_str: Optional[str] = None
        if (
            end_idx + 3 < n
            and tokens[end_idx].isspace()
            and tokens[end_idx + 1].lower() == "koma"
            and tokens[end_idx + 2].isspace()
            and not _is_hyphen_adjacent(tokens, end_idx + 1)
            and not _is_hyphen_adjacent(tokens, end_idx + 3)
        ):
            frac_pos = end_idx + 3
            frac_first = tokens[frac_pos].lower()
            if frac_first in _WORD_TO_DIGIT:
                frac_digits: List[str] = []
                fp = frac_pos
                while fp < n and tokens[fp].lower() in _WORD_TO_DIGIT and not _is_hyphen_adjacent(tokens, fp):
                    frac_digits.append(str(_WORD_TO_DIGIT[tokens[fp].lower()]))
                    end_idx = fp + 1
                    total_words += 1
                    if fp + 2 < n and tokens[fp + 1].isspace() and tokens[fp + 2].lower() in _WORD_TO_DIGIT:
                        fp += 2
                    else:
                        break
                # Handle e.g. "tiga koma dua puluh lima" if followed immediately by belas/puluh
                if (
                    len(frac_digits) == 1
                    and end_idx + 1 < n
                    and tokens[end_idx].isspace()
                    and tokens[end_idx + 1].lower() in ("belas", "puluh")
                ):
                    frac_parsed = _parse_indonesian_cardinal_from(tokens, frac_pos)
                    if frac_parsed is not None:
                        frac_str, end_idx, frac_wc = frac_parsed
                        total_words = word_count + 1 + frac_wc
                    else:
                        frac_str = "".join(frac_digits)
                        total_words += 1  # count "koma"
                else:
                    frac_str = "".join(frac_digits)
                    total_words += 1  # count "koma"
            else:
                frac_parsed = _parse_indonesian_cardinal_from(tokens, frac_pos)
                if frac_parsed is not None:
                    frac_str, end_idx, frac_wc = frac_parsed
                    total_words += 1 + frac_wc

        if frac_str is not None:
            out.append(f"{num_str},{frac_str}")
            i = end_idx
            continue

        # Decide whether to emit a standalone single-digit conversion
        should_convert = True
        if not convert_single_digit and total_words == 1 and len(num_str) == 1:
            prev_w = _prev_word_lower(tokens, i)
            next_w = _next_word_lower(tokens, end_idx)
            # Keep idiomatic phrases like "salah satu", "satu sama lain"
            if prev_w in _NUMERIC_PREV_CUES or next_w in _NUMERIC_NEXT_UNITS:
                should_convert = True
            else:
                should_convert = False

        if should_convert:
            out.append(num_str)
        else:
            out.append("".join(tokens[i:end_idx]))
        i = end_idx

    return "".join(out)


def _fold_latin_diacritics(text: str) -> str:
    """Fold accented Latin characters (e.g., `é` -> `e`) while preserving ASCII letters/symbols."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_indonesian_text(
    text: str,
    keep_digits: bool = True,
    numbers_to_words: bool = False,
) -> str:
    """Standardize Indonesian transcript for lowercase unpunctuated CTC training and BPE."""
    text = unicodedata.normalize("NFKC", text)
    text = _ANNOTATION_RE.sub(" ", text)
    if numbers_to_words:
        text = normalize_indonesian_numbers(text)
    text = _fold_latin_diacritics(text).lower()
    text = text.replace("-", " ").replace("'", "")
    if keep_digits:
        text = _NON_WORD_RE.sub(" ", text)
    else:
        text = re.sub(r"[^a-z\s]", " ", text)
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def normalize_indonesian_pnc_text(
    text: str,
    numbers_to_words: bool = True,
    capitalize_after_number_expansion: bool = True,
) -> str:
    """Normalize Indonesian transcript while preserving capitalization and standard punctuation."""
    text = unicodedata.normalize("NFKC", text)
    text = _ANNOTATION_RE.sub(" ", text)
    text = (
        text.replace("—", " - ")
        .replace("–", "-")
        .replace("“", " ")
        .replace("”", " ")
        .replace('"', " ")
        .replace("’", "'")
        .replace("‘", "'")
        .replace("…", ".")
    )
    had_leading_digit = bool(re.match(r"^\s*\d", text))
    if numbers_to_words:
        text = normalize_indonesian_numbers(text)
    text = _fold_latin_diacritics(text)
    text = text.replace("'", "")
    text = _PNC_NON_ALLOWED_RE.sub(" ", text)
    text = _PNC_REPEAT_PUNCT_RE.sub(r"\1", text)
    text = _PNC_SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _PNC_SPACE_AFTER_PUNCT_RE.sub(
        lambda m: f"{m.group(1) or m.group(3) or m.group(5)} {m.group(2) or m.group(4) or m.group(6)}",
        text,
    )
    text = re.sub(r"\s*-\s*", lambda m: " - " if " " in m.group(0) else "-", text)
    text = _PNC_LEADING_PUNCT_RE.sub("", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()

    if capitalize_after_number_expansion and numbers_to_words and text:
        if had_leading_digit and text[0].islower():
            text = text[0].upper() + text[1:]
        text = re.sub(
            r"([.?!]\s+)([a-z])",
            lambda m: m.group(1) + m.group(2).upper(),
            text,
        )
    return text


def normalize_text_for_mode(
    text: str,
    text_mode: str = "pnc",
    numbers_to_words: Optional[bool] = False,
    words_to_numbers: bool = False,
) -> str:
    """Dispatch text normalization according to `text_mode` (`'lowercase'` or `'pnc'`).

    When `words_to_numbers=True`, digit expansion (`numbers_to_words`) is suppressed and
    verbose Indonesian number words are converted to Arabic digits (e.g. `'1990'`).
    """
    expand_nums = (
        False
        if words_to_numbers
        else (False if numbers_to_words is None else bool(numbers_to_words))
    )
    if text_mode == "pnc":
        out = normalize_indonesian_pnc_text(text, numbers_to_words=expand_nums)
    elif text_mode == "lowercase":
        out = normalize_indonesian_text(text, numbers_to_words=expand_nums)
    else:
        raise ValueError(f"Unsupported text_mode={text_mode!r}; expected 'lowercase' or 'pnc'.")
    if words_to_numbers and out:
        out = indonesian_words_to_numbers(out)
    return out


def count_adjacent_repeats(token_ids: Sequence[int]) -> int:
    """Count adjacent identical token pairs (CTC requires a blank between repeated symbols)."""
    if len(token_ids) < 2:
        return 0
    return sum(1 for i in range(1, len(token_ids)) if token_ids[i] == token_ids[i - 1])


def is_ctc_length_valid(
    duration_sec: float,
    token_ids: Sequence[int],
    frame_rate_hz: float = 12.5,
    max_length_ratio: float = 1.0,
) -> bool:
    """Return True iff CTC target + mandatory repeat blanks fit safely inside downsampled frames."""
    if not token_ids:
        return False
    max_frames = math.floor(duration_sec * frame_rate_hz)
    if max_frames <= 0:
        return False
    required = len(token_ids) + count_adjacent_repeats(token_ids)
    return required < max_frames and required <= max_length_ratio * max_frames


class IndonesianBPETokenizer:
    """SentencePiece BPE tokenizer reserving ID 0 exclusively for CTC `<blank>`."""

    def __init__(self, model_path: str, blank_id: int = 0) -> None:
        try:
            import sentencepiece as spm
        except ImportError as exc:
            raise ImportError(
                "sentencepiece is required for IndonesianBPETokenizer. "
                "Install it with `pip install sentencepiece`."
            ) from exc

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Tokenizer model not found: {model_path}")

        self.model_path = model_path
        self.blank_id = blank_id
        self.sp = spm.SentencePieceProcessor(model_file=model_path)
        self.vocab_size = int(self.sp.get_piece_size())

    @staticmethod
    def train(
        input_txt_path: str,
        model_prefix: str,
        vocab_size: int = 1280,
        character_coverage: float = 1.0,
        input_sentence_size: int = 2_000_000,
        num_threads: Optional[int] = None,
        byte_fallback: bool = True,
    ) -> str:
        """Train a SentencePiece BPE model with ID 0 reserved for `<blank>`."""
        try:
            import sentencepiece as spm
        except ImportError as exc:
            raise ImportError(
                "sentencepiece is required to train the BPE tokenizer. "
                "Install it with `pip install sentencepiece`."
            ) from exc

        out_dir = os.path.dirname(model_prefix)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        threads = max(1, int(num_threads)) if num_threads is not None else max(1, os.cpu_count() or 1)
        spm.SentencePieceTrainer.train(
            input=input_txt_path,
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=character_coverage,
            pad_id=0,
            pad_piece="<blank>",
            unk_id=1,
            bos_id=-1,
            eos_id=-1,
            input_sentence_size=input_sentence_size,
            shuffle_input_sentence=True,
            byte_fallback=byte_fallback,
            num_threads=threads,
        )
        return f"{model_prefix}.model"

    def encode(self, text: str) -> List[int]:
        ids = self.sp.encode(text, out_type=int)
        return [int(i) for i in ids if i != self.blank_id]

    def decode(self, token_ids: Sequence[int]) -> str:
        clean_ids = [int(i) for i in token_ids if int(i) != self.blank_id and 0 <= int(i) < self.vocab_size]
        return self.sp.decode(clean_ids).strip()
