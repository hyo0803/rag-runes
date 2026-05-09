"""Tests for text_utils — sentence splitting and chunking fixes."""
from __future__ import annotations

import pytest

from rag_runes.text_utils import _split_by_words, split_sentences, split_text


class TestSplitSentences:
    # --- abbreviations must NOT cause splits ---

    def test_abbrev_str_mid_sentence(self):
        text = "Результаты показаны на стр. 45 в данной работе."
        assert split_sentences(text) == [text]

    def test_abbrev_ris_tabl_mid_sentence(self):
        text = "Как показано на рис. 3 и табл. 2, символы совпадают."
        assert split_sentences(text) == [text]

    def test_abbrev_tie_mid_sentence(self):
        text = "Данный знак, т.е. основной символ, встречается повсеместно."
        assert split_sentences(text) == [text]

    def test_abbrev_td_mid_sentence(self):
        text = "Символы и т.д. встречаются в памятниках."
        assert split_sentences(text) == [text]

    def test_abbrev_sm_mid_sentence(self):
        text = "Подробнее см. раздел 3 настоящей работы."
        assert split_sentences(text) == [text]

    def test_initial_before_surname(self):
        text = "Опубликовано А. Ивановым в этом году."
        assert split_sentences(text) == [text]

    def test_two_initials(self):
        text = "Работа Д. Д. Васильева посвящена тюркским рунам."
        assert split_sentences(text) == [text]

    # --- real sentence boundaries must still split ---

    def test_three_sentences(self):
        text = "Это первое предложение. Это второе предложение. А это третье!"
        parts = split_sentences(text)
        assert len(parts) == 3

    def test_split_on_exclamation(self):
        text = "Символ найден! Результат подтверждён."
        parts = split_sentences(text)
        assert len(parts) == 2

    def test_split_on_question(self):
        text = "Что означает этот знак? Исследователи расходятся во мнениях."
        parts = split_sentences(text)
        assert len(parts) == 2

    def test_empty_string(self):
        assert split_sentences("") == []

    def test_single_sentence_no_punct(self):
        text = "Текст без конечного знака препинания"
        assert split_sentences(text) == [text]


class TestSplitByWords:
    def test_basic_split(self):
        text = "слово " * 100
        chunks = _split_by_words(text.strip(), max_chars=50)
        assert all(len(c) <= 50 for c in chunks)
        assert len(chunks) > 1

    def test_single_word_longer_than_max(self):
        # A single very long token cannot be split further — emitted as-is
        text = "а" * 600
        chunks = _split_by_words(text, max_chars=500)
        assert chunks == [text]

    def test_reconstructs_text(self):
        text = "один два три четыре пять шесть семь восемь девять десять"
        chunks = _split_by_words(text, max_chars=20)
        assert " ".join(chunks) == text

    def test_empty_string(self):
        assert _split_by_words("", max_chars=100) == []


class TestSplitText:
    def test_oversized_sentence_is_split(self):
        # 400 × "слово " ≈ 2400 chars, no sentence boundary
        text = "слово " * 400
        chunks = split_text(text.strip(), max_chars=500, overlap=0)
        assert all(len(c) <= 500 for c in chunks)
        assert len(chunks) > 1

    def test_normal_chunking_with_overlap(self):
        sentences = ["Предложение номер один."] * 20
        text = " ".join(sentences)
        chunks = split_text(text, max_chars=200, overlap=50)
        assert len(chunks) > 1
        # overlap means adjacent chunks share content
        assert any(
            chunks[i][-30:] in chunks[i + 1] for i in range(len(chunks) - 1)
        )

    def test_short_text_returned_as_single_chunk(self):
        text = "Короткий текст."
        assert split_text(text, max_chars=500, overlap=0) == [text]

    def test_empty_string(self):
        assert split_text("", max_chars=500, overlap=0) == []

    def test_abbrev_not_split_across_chunks(self):
        # "стр. 45" should never end up split between two chunks
        text = "Смотри стр. 45 для подробностей. " * 10
        chunks = split_text(text.strip(), max_chars=100, overlap=0)
        for chunk in chunks:
            assert "стр." not in chunk or "стр. " in chunk
