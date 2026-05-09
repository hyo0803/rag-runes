from __future__ import annotations

import hashlib
import re
import unicodedata

WORD_RE = re.compile(r"[\w-]+", flags=re.UNICODE)
WHITESPACE_RE = re.compile(r"\s+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
RUNE_QUERY_RE = re.compile(
    r"\b(руна|руны|рун|rune|runes|futhark|орхон|старотюрк|runic)\b",
    flags=re.IGNORECASE,
)

# Protect these from being treated as sentence boundaries
_PROTECT_ABBREV_RE = re.compile(
    r"\b(т\.е|т\.д|т\.п|т\.о|т\.к|стр|рис|табл|проф|доц|акад|гл|вып|изд|ред|им|ср|см|напр|пр|др)\.",
    re.IGNORECASE | re.UNICODE,
)
_PROTECT_INITIAL_RE = re.compile(r"\b([А-ЯЁA-Z])\.", re.UNICODE)
_PLACEHOLDER = "\x00"


def normalize_whitespace(value: str) -> str:
    return WHITESPACE_RE.sub(" ", value).strip()


def slugify(value: str) -> str:
    original = value
    value = unicodedata.normalize("NFKD", value)
    value = value.encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    if len(value) < 3:
        # Non-ASCII filename (e.g. all-Cyrillic): use hash to guarantee uniqueness.
        suffix = hashlib.blake2b(original.encode("utf-8"), digest_size=4).hexdigest()
        value = f"{value}-{suffix}" if value else f"book-{suffix}"
    return value


def tokenize(value: str) -> list[str]:
    return [token.lower() for token in WORD_RE.findall(value)]


def split_sentences(value: str) -> list[str]:
    cleaned = normalize_whitespace(value)
    if not cleaned:
        return []
    # Protect abbreviations and single-letter initials so their dots
    # are not treated as sentence boundaries.
    protected = _PROTECT_ABBREV_RE.sub(
        lambda m: m.group(0).replace(".", _PLACEHOLDER), cleaned
    )
    protected = _PROTECT_INITIAL_RE.sub(
        lambda m: m.group(0).replace(".", _PLACEHOLDER), protected
    )
    parts = SENTENCE_SPLIT_RE.split(protected)
    return [part.replace(_PLACEHOLDER, ".").strip() for part in parts if part.strip()]


def _split_by_words(text: str, max_chars: int) -> list[str]:
    """Hard-split at word boundaries when a sentence alone exceeds max_chars."""
    words = text.split()
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for word in words:
        add_len = len(word) + (1 if current else 0)
        if current and current_len + add_len > max_chars:
            chunks.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += add_len
    if current:
        chunks.append(" ".join(current))
    return chunks


def split_text(value: str, max_chars: int, overlap: int) -> list[str]:
    sentences = split_sentences(value)
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        # A single sentence that exceeds max_chars cannot fit in any chunk;
        # split it at word boundaries and start fresh.
        if len(sentence) > max_chars:
            if current:
                chunk_text = " ".join(current).strip()
                if chunk_text:
                    chunks.append(chunk_text)
                current = []
                current_len = 0
            chunks.extend(_split_by_words(sentence, max_chars))
            continue

        add_len = len(sentence) + (1 if current else 0)
        if current and current_len + add_len > max_chars:
            chunk_text = " ".join(current).strip()
            if chunk_text:
                chunks.append(chunk_text)

            if overlap > 0:
                carry: list[str] = []
                carry_len = 0
                for old_sentence in reversed(current):
                    sentence_len = len(old_sentence) + (1 if carry else 0)
                    if carry_len + sentence_len > overlap:
                        break
                    carry.insert(0, old_sentence)
                    carry_len += sentence_len
                current = carry
                current_len = carry_len
            else:
                current = []
                current_len = 0

        current.append(sentence)
        current_len += add_len

    tail = " ".join(current).strip()
    if tail:
        chunks.append(tail)
    return chunks


def is_runic_char(ch: str) -> bool:
    code = ord(ch)
    return (0x16A0 <= code <= 0x16FF) or (0x10C00 <= code <= 0x10C4F)


def rune_density(value: str) -> float:
    if not value:
        return 0.0
    chars = [ch for ch in value if not ch.isspace()]
    if not chars:
        return 0.0
    runic_chars = sum(1 for ch in chars if is_runic_char(ch))
    return runic_chars / len(chars)


def contains_rune_query(value: str) -> bool:
    return bool(RUNE_QUERY_RE.search(value or ""))
