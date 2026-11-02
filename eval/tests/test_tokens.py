"""Тесты токенизации (REQ-3, G-5): офлайн, детерминированно, по нормализации.

``tokenize``/``token_count`` — BPE (сверяются с прод-``count_tokens``);
``unique_tokens`` для покрытия текста — нормализованные whitespace-токены.
"""

from __future__ import annotations

import pytest

from eval.text.normalize import normalize
from eval.text.tokens import token_count, tokenize, unique_tokens


def test_tokenize_returns_tuple_of_ints() -> None:
    tokens = tokenize("Ёлка зелёная")
    assert isinstance(tokens, tuple)
    assert tokens
    assert all(isinstance(token, int) for token in tokens)


def test_empty_text_has_no_tokens() -> None:
    assert tokenize("") == ()
    assert token_count("") == 0
    assert unique_tokens("") == frozenset()


def test_tokenize_is_deterministic() -> None:
    text = "Табличный текст: 42 значения, ёж."
    assert tokenize(text) == tokenize(text)


def test_tokenize_uses_normalization() -> None:
    """Регистр, ё и пунктуация не меняют токены (G-5)."""
    assert tokenize("Ёлка") == tokenize("елка") == tokenize("  ЕЛКА!!!  ")


def test_token_count_matches_rag_parser_count_tokens() -> None:
    """Переиспользование прод-токенизатора: счётчик совпадает с count_tokens."""
    from rag_parser.chunkers.base import count_tokens

    text = "Ёлка\t—  TEST  , 42"
    assert token_count(text) == count_tokens(normalize(text))


def test_unique_tokens_are_normalized_whitespace_tokens() -> None:
    """Покрытие считается словами (G-5), а не BPE-токенами."""
    text = "Мама, мыла  раму\tмама!"
    unique = unique_tokens(text)
    assert isinstance(unique, frozenset)
    assert unique == frozenset({"мама", "мыла", "раму"})
    assert unique == frozenset(normalize(text).split())
    assert unique == frozenset({"мама", "мыла", "раму"})
    assert unique != frozenset(tokenize(text))


def test_unique_tokens_are_position_independent() -> None:
    """Первое слово чанка не теряется: пробел/позиция не влияют на множество."""
    assert unique_tokens("gamma delta") == unique_tokens("alpha gamma delta") - {
        "alpha"
    }


def test_unique_tokens_validation() -> None:
    with pytest.raises(TypeError):
        unique_tokens(None)  # type: ignore[arg-type]


def test_special_token_like_text_does_not_raise() -> None:
    tokens = tokenize("<|endoftext|>")
    assert isinstance(tokens, tuple)


def test_tokenize_does_not_mutate_input() -> None:
    text = "Ёлка\t—  TEST  "
    tokenize(text)
    assert text == "Ёлка\t—  TEST  "


def test_tokenize_rejects_non_str() -> None:
    with pytest.raises(TypeError):
        tokenize(None)  # type: ignore[arg-type]
