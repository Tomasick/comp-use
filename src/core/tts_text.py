"""Pure-stdlib streaming sentence chunker and Russian TTS text normalizer (Layer 0)."""

from __future__ import annotations

import re

_MIN_CHUNK_NONSPACE = 18
_CLAUSE_CHUNK_NONSPACE = 120
_MAX_CHUNK_CHARS = 180
_ABBREVIATIONS = frozenset({"т.д.", "т.п.", "г.", "см.", "ул.", "д.", "др.", "стр.", "рис."})
_ALLOWED_TAGS = frozenset({"[laughter]", "[sigh]", "[chuckle]", "[gasp]", "[cough]", "[yawn]"})
_TAG_RE = re.compile(r"\[([a-z]+)\]", re.IGNORECASE)
_CODE_SPAN_RE = re.compile(r"`([^`]+)`")
_MD_EMPH_RE = re.compile(r"\*{1,3}|_{2,}")
_BRACKET_NOISE_RE = re.compile(r"\[[^\]]*\]")
_SPACE_RE = re.compile(r"\s+")
_TIME_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_PERCENT_RE = re.compile(r"(-?\d+(?:[.,]\d+)?)\s*%")
_UNIT_RE = re.compile(r"(-?\d+(?:[.,]\d+)?)\s*(ГБ|МБ|КБ|мс|°C|°С|Гц|кГц)\b")
_DECIMAL_RE = re.compile(r"(-?\d+)[.,](\d+)")
_INT_RE = re.compile(r"(?<![A-Za-zА-Яа-яЁё0-9])(-?\d+)(?![A-Za-zА-Яа-яЁё0-9])")

_UNITS_M = (
    "",
    "один",
    "два",
    "три",
    "четыре",
    "пять",
    "шесть",
    "семь",
    "восемь",
    "девять",
)
_UNITS_F = ("", "одна", "две", *_UNITS_M[3:])
_TEENS = (
    "десять",
    "одиннадцать",
    "двенадцать",
    "тринадцать",
    "четырнадцать",
    "пятнадцать",
    "шестнадцать",
    "семнадцать",
    "восемнадцать",
    "девятнадцать",
)
_TENS = (
    "",
    "",
    "двадцать",
    "тридцать",
    "сорок",
    "пятьдесят",
    "шестьдесят",
    "семьдесят",
    "восемьдесят",
    "девяносто",
)
_HUNDREDS = (
    "",
    "сто",
    "двести",
    "триста",
    "четыреста",
    "пятьсот",
    "шестьсот",
    "семьсот",
    "восемьсот",
    "девятьсот",
)
_UNIT_FORMS: dict[str, tuple[str, str, str]] = {
    "ГБ": ("гигабайт", "гигабайта", "гигабайт"),
    "МБ": ("мегабайт", "мегабайта", "мегабайт"),
    "КБ": ("килобайт", "килобайта", "килобайт"),
    "мс": ("миллисекунда", "миллисекунды", "миллисекунд"),
    "°C": ("градус", "градуса", "градусов"),
    "°С": ("градус", "градуса", "градусов"),
    "Гц": ("герц", "герца", "герц"),
    "кГц": ("килогерц", "килогерца", "килогерц"),
}


def _plural_ru(n: int, forms: tuple[str, str, str]) -> str:
    n_abs = abs(n) % 100
    last = n_abs % 10
    if 11 <= n_abs <= 19:
        return forms[2]
    if last == 1:
        return forms[0]
    if 2 <= last <= 4:
        return forms[1]
    return forms[2]


def _triad_to_ru(n: int, *, feminine: bool = False) -> str:
    parts: list[str] = []
    if n >= 100:
        parts.append(_HUNDREDS[n // 100])
        n %= 100
    if 10 <= n <= 19:
        parts.append(_TEENS[n - 10])
        return " ".join(parts)
    if n >= 20:
        parts.append(_TENS[n // 10])
        n %= 10
    if n > 0:
        parts.append(_UNITS_F[n] if feminine else _UNITS_M[n])
    return " ".join(parts)


def int_to_ru(value: int, *, feminine: bool = False) -> str:
    """Convert an integer in `-999_999..999_999` to Russian cardinal words."""
    if value == 0:
        return "ноль"
    if abs(value) >= 1_000_000:
        return str(value)
    prefix = "минус " if value < 0 else ""
    num = abs(value)
    thousands, rest = divmod(num, 1000)
    parts: list[str] = []
    if thousands:
        th_word = _plural_ru(thousands, ("тысяча", "тысячи", "тысяч"))
        parts.append(f"{_triad_to_ru(thousands, feminine=True)} {th_word}")
    if rest:
        parts.append(_triad_to_ru(rest, feminine=feminine))
    return prefix + " ".join(parts)


def _decimal_to_ru(int_raw: str, frac_raw: str) -> str:
    int_val = int(int_raw)
    neg = int_raw.startswith("-") and int_val == 0
    zero_f = int_to_ru(0, feminine=True)
    whole_word = f"минус {zero_f}" if neg else int_to_ru(int_val, feminine=True)
    whole_form = _plural_ru(int_val, ("целая", "целых", "целых"))
    frac_trimmed = frac_raw[:2]
    frac_val = int(frac_trimmed)
    if len(frac_trimmed) == 1:
        frac_form = _plural_ru(frac_val, ("десятая", "десятых", "десятых"))
    else:
        frac_form = _plural_ru(frac_val, ("сотая", "сотых", "сотых"))
    frac_word = int_to_ru(frac_val, feminine=True)
    return f"{whole_word} {whole_form} {frac_word} {frac_form}"


def _replace_number_str(raw: str) -> str:
    if "." in raw or "," in raw:
        sep = "." if "." in raw else ","
        left, right = raw.split(sep, 1)
        return _decimal_to_ru(left, right)
    return int_to_ru(int(raw))


def _replace_time(match: re.Match[str]) -> str:
    hour = int_to_ru(int(match.group(1)))
    minute_val = int(match.group(2))
    minute = "ноль " + int_to_ru(minute_val) if 0 < minute_val < 10 else int_to_ru(minute_val)
    return f"{hour} {minute}"


def _replace_percent(match: re.Match[str]) -> str:
    raw = match.group(1)
    if "." in raw or "," in raw:
        return f"{_replace_number_str(raw)} процента"
    val = int(raw)
    return f"{int_to_ru(val)} {_plural_ru(val, ('процент', 'процента', 'процентов'))}"


def _replace_unit(match: re.Match[str]) -> str:
    raw, unit = match.group(1), match.group(2)
    forms = _UNIT_FORMS[unit]
    if "." in raw or "," in raw:
        return f"{_replace_number_str(raw)} {forms[1]}"
    val = int(raw)
    feminine = unit == "мс"
    return f"{int_to_ru(val, feminine=feminine)} {_plural_ru(val, forms)}"


def _normalize_ru_numbers(text: str) -> str:
    text = _TIME_RE.sub(_replace_time, text)
    text = _PERCENT_RE.sub(_replace_percent, text)
    text = _UNIT_RE.sub(_replace_unit, text)
    text = _DECIMAL_RE.sub(lambda m: _decimal_to_ru(m.group(1), m.group(2)), text)
    return _INT_RE.sub(lambda m: int_to_ru(int(m.group(1))), text)


def normalize_for_tts(text: str, *, lang: str = "ru", allow_tags: bool = True) -> str:
    """Clean markdown/noise and optionally expand Russian numbers for natural TTS."""
    saved: list[str] = []

    def _stash_tag(match: re.Match[str]) -> str:
        tag = f"[{match.group(1).lower()}]"
        if not allow_tags or tag not in _ALLOWED_TAGS:
            return " "
        idx = len(saved)
        saved.append(tag)
        return f" \x00OV{idx}\x00 "

    cleaned = _TAG_RE.sub(_stash_tag, text)
    cleaned = _BRACKET_NOISE_RE.sub(" ", cleaned)
    cleaned = _CODE_SPAN_RE.sub(r"\1", cleaned)
    cleaned = _MD_EMPH_RE.sub("", cleaned)
    if lang.lower().startswith("ru"):
        cleaned = _normalize_ru_numbers(cleaned)
    for idx, tag in enumerate(saved):
        cleaned = cleaned.replace(f"\x00OV{idx}\x00", tag)
    return _SPACE_RE.sub(" ", cleaned).strip()


def _is_boundary(buf: str, idx: int) -> bool:
    ch = buf[idx]
    if ch == "\n":
        return True
    if ch not in ".!?…":
        return False
    if idx + 1 < len(buf) and not buf[idx + 1].isspace():
        return False
    if ch == ".":
        left = buf[: idx + 1].rsplit(None, 1)[-1].lower()
        if left in _ABBREVIATIONS:
            return False
    return True


def _nonspace_len(text: str) -> int:
    return sum(1 for ch in text if not ch.isspace())


def _is_soft_boundary(buf: str, idx: int) -> bool:
    ch = buf[idx]
    if ch not in ":;—–,":
        return False
    return idx + 1 >= len(buf) or buf[idx + 1].isspace()


class TtsChunker:
    """Incremental sentence/clause splitter with deduplication against final task text."""

    def __init__(
        self,
        *,
        min_chars: int = _MIN_CHUNK_NONSPACE,
        clause_chars: int = _CLAUSE_CHUNK_NONSPACE,
        max_chars: int = _MAX_CHUNK_CHARS,
    ) -> None:
        self._min_chars = min_chars
        self._clause_chars = clause_chars
        self._max_chars = max_chars
        self._seen_raw = ""
        self._pending = ""

    def reset(self) -> None:
        """Clear all buffered text and seen prefix state."""
        self._seen_raw = ""
        self._pending = ""

    def _pop_at(self, cut: int) -> str:
        candidate = self._pending[: cut + 1].strip()
        self._pending = self._pending[cut + 1 :].lstrip()
        return candidate

    def _find_soft_or_hard_cut(self) -> int | None:
        buf = self._pending
        last_soft: int | None = None
        last_space: int | None = None
        limit = min(len(buf), self._max_chars)
        for idx in range(limit):
            if buf[idx].isspace():
                last_space = idx
            if _is_soft_boundary(buf, idx) and _nonspace_len(buf[: idx + 1]) >= self._clause_chars:
                last_soft = idx
        if last_soft is not None:
            return last_soft
        if len(buf) > self._max_chars and last_space is not None:
            return last_space
        return None

    def _drain_sentences(self, *, force_end: bool) -> list[str]:
        chunks: list[str] = []
        scan_from = 0
        while self._pending:
            cut = self._find_next_cut(scan_from)
            if cut is not None:
                has_more = bool(self._pending[cut + 1 :].strip())
                too_short = _nonspace_len(self._pending[: cut + 1]) < self._min_chars
                if too_short and (has_more or not force_end):
                    scan_from = cut + 1
                    continue
                if cut >= self._max_chars and (soft := self._find_soft_or_hard_cut()) is not None:
                    cut = soft
                if chunk := self._pop_at(cut):
                    chunks.append(chunk)
                scan_from = 0
                continue
            if (
                len(self._pending) > self._max_chars
                and (soft := self._find_soft_or_hard_cut()) is not None
            ):
                if chunk := self._pop_at(soft):
                    chunks.append(chunk)
                scan_from = 0
                continue
            break
        return chunks

    def _find_next_cut(self, start: int) -> int | None:
        buf = self._pending
        for idx in range(start, len(buf)):
            if _is_boundary(buf, idx):
                return idx
        return None

    def feed_delta(self, delta: str, *, reset: bool = False) -> list[str]:
        """Append a streamed answer delta and emit any completed sentences."""
        if reset:
            self.reset()
        if not delta:
            return []
        self._seen_raw += delta
        self._pending += delta
        return self._drain_sentences(force_end=False)

    def finish(self, final_text: str) -> list[str]:
        """Flush remaining text, avoiding duplicates with previously streamed deltas."""
        tail = ""
        if not self._seen_raw:
            tail = final_text
        elif final_text.startswith(self._seen_raw):
            tail = final_text[len(self._seen_raw) :]
        if tail:
            self._pending += tail
        chunks = self._drain_sentences(force_end=True)
        rest = self._pending.strip()
        if rest:
            chunks.append(rest)
        self.reset()
        return chunks
