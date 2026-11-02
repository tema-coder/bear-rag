"""Тесты нормализации и проверки вхождения span (ТЗ §«Определения метрик»)."""

from __future__ import annotations

import pytest

from eval.text.normalize import contains_normalized, normalize


def test_normalize_ac_examples() -> None:
    """AC задачи: пунктуация/табуляция/регистр схлопываются, ё → е."""
    assert normalize("Ёлка\t—  TEST  ") == "елка test"
    assert normalize("ＡＢＣ") == "abc"
    assert normalize("") == ""


def test_normalize_casefold_and_yo() -> None:
    assert normalize("ЁЖИК") == "ежик"
    assert normalize("подъезд Ёж") == "подъезд еж"
    # casefold, а не lower: ß → ss.
    assert normalize("Straße") == "strasse"


def test_normalize_non_alnum_to_single_space() -> None:
    assert normalize("a--b__c\t\n d") == "a b c d"
    assert normalize("!!!") == ""
    assert normalize("  a  ") == "a"
    assert normalize("$5") == "5"
    # NFKC раскладывает № в «No» — это часть нормализации, а не потеря текста.
    assert normalize("№5") == "no5"


def test_normalize_nfkc_ligature_and_fullwidth() -> None:
    assert normalize("ﬁle") == "file"
    assert normalize("１２３") == "123"


def test_normalize_is_pure_and_idempotent() -> None:
    source = "Ёлка\t—  TEST  "
    first = normalize(source)
    second = normalize(source)
    assert source == "Ёлка\t—  TEST  "  # вход не изменён
    assert first == second
    assert normalize(first) == first  # нормализация идемпотентна


def test_normalize_rejects_non_str() -> None:
    with pytest.raises(TypeError):
        normalize(None)  # type: ignore[arg-type]


def test_contains_normalized() -> None:
    assert contains_normalized("Ёлка зелёная", "елка") is True
    assert contains_normalized("Ёлка зелёная", "ЁЛКА") is True
    assert contains_normalized("выставка — 2026", "2026") is True
    assert contains_normalized("ель", "елка") is False


def test_contains_normalized_empty_needle_is_false() -> None:
    assert contains_normalized("Ёлка", "") is False
    assert contains_normalized("Ёлка", "   ") is False
    assert contains_normalized("Ёлка", "—") is False
    assert contains_normalized("", "") is False


def test_contains_normalized_rejects_non_str() -> None:
    with pytest.raises(TypeError):
        contains_normalized(None, "a")  # type: ignore[arg-type]
