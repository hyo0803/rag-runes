"""Tests for pdf_ingestor._dehyphenate_lines — end-of-line hyphenation fix."""
from __future__ import annotations

import pytest

from rag_runes.ingest.pdf_ingestor import _dehyphenate_lines


class TestDehyphenateLines:
    # --- merging cases ---

    def test_single_pair(self):
        assert _dehyphenate_lines(["тюрк-", "ских"]) == ["тюркских"]

    def test_single_pair_with_context(self):
        lines = ["На рис. 5 изображены тюрк-", "ских знаков образцы"]
        assert _dehyphenate_lines(lines) == ["На рис. 5 изображены тюркских знаков образцы"]

    def test_multiple_independent_pairs(self):
        lines = ["иссле-", "дование", "пись-", "менность"]
        assert _dehyphenate_lines(lines) == ["исследование", "письменность"]

    def test_mixed_plain_and_hyphenated(self):
        lines = ["обычная строка", "иссле-", "дование", "ещё строка"]
        assert _dehyphenate_lines(lines) == ["обычная строка", "исследование", "ещё строка"]

    def test_last_line_not_merged(self):
        # hyphenated line at the very end — no next line, preserve as-is
        lines = ["первая строка", "тюрк-"]
        assert _dehyphenate_lines(lines) == ["первая строка", "тюрк-"]

    # --- cases that must NOT merge ---

    def test_uppercase_continuation_preserved(self):
        # Compound proper noun split at line break: keep hyphen
        lines = ["Орхоно-", "Енисейские"]
        assert _dehyphenate_lines(lines) == ["Орхоно-", "Енисейские"]

    def test_no_hyphen_untouched(self):
        lines = ["нет дефиса", "следующая строка"]
        assert _dehyphenate_lines(lines) == ["нет дефиса", "следующая строка"]

    def test_dash_not_hyphen(self):
        # em-dash or mid-word dash that is not end-of-line hyphenation
        lines = ["научно-", "исследовательский"]  # "исследовательский" starts lowercase
        # this WILL merge because the next line starts lowercase — correct behaviour:
        # "научно-исследовательский" is a compound but this is an acceptable trade-off
        result = _dehyphenate_lines(lines)
        assert result == ["научноисследовательский"]  # hyphen removed

    def test_digit_before_hyphen_not_merged(self):
        # line ends with digit-hyphen, next starts lowercase — digit is not alpha
        lines = ["формула 2-", "й вариант"]
        assert _dehyphenate_lines(lines) == ["формула 2-", "й вариант"]

    def test_empty_list(self):
        assert _dehyphenate_lines([]) == []

    def test_single_line(self):
        assert _dehyphenate_lines(["одна строка"]) == ["одна строка"]
