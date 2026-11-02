"""Детерминированная токенизация для метрик (REQ-3, G-5, REQ-14).

Токенизация переиспользует **существующий** офлайн-путь прод-кода:

* ``tiktoken.get_encoding("cl100k_base")`` загружается через
  :func:`rag_parser.chunkers.base.get_encoding`, который делегирует в
  ``rag_parser.core.tokenization.ensure_encoding`` — вендоренный BPE-файл с
  проверкой ``sha256`` и **без** сетевого доступа (``HF_HUB_OFFLINE=1``);
* текст перед кодированием нормализуется (:func:`eval.text.normalize.normalize`),
  поэтому токены совпадают с определением метрик ТЗ, а не с raw-токенами
  чанкера (G-5).

Импорт ``tiktoken`` ленивый — внутри функции: ``import eval.text.tokens`` сам
по себе не поднимает BPE-стек и не требует кэша кодировки.

Покрытие текста (REQ-3 п.1, G-5) считается **не** по BPE-токенам:
``unique_tokens`` возвращает нормализованные whitespace-токены
(``normalize(text).split()``). Причина — BPE-границы чанков не совпадают с
границами Markdown: первый токен вырезанного фрагмента кодируется без
ведущего пробела и не совпадает с тем же словом в середине документа, из-за
чего исправный чанкер давал ``text_coverage ≈ 0.973`` вместо ``1.0``.
Whitespace-токены позиционно-независимы и устойчивы к overlap. ``tokenize``,
``token_count`` и перцентили/overflow остаются на BPE: их значения сверяются
с прод-``count_tokens`` и лимитом эмбеддера.
"""

from __future__ import annotations

from eval.text.normalize import normalize

__all__ = ["ENCODING_NAME", "token_count", "tokenize", "unique_tokens"]

#: Кодировка прод-кода (``rag_parser.chunkers.base.ENCODING_NAME``).
ENCODING_NAME: str = "cl100k_base"


def _encode(normalized_text: str) -> tuple[int, ...]:
    """Кодирует уже нормализованный текст через вендоренный BPE.

    Args:
        normalized_text: результат :func:`eval.text.normalize.normalize`.

    Returns:
        Кортеж id токенов; для пустой строки — пустой кортеж.

    Raises:
        rag_parser.core.errors.ModelUnavailableError: локальный BPE-файл
            отсутствует или повреждён (сеть при этом не используется).
    """
    if not normalized_text:
        return ()
    # Ленивый импорт: без tiktoken/BPE на импорте модуля.
    from rag_parser.chunkers.base import get_encoding

    encoding = get_encoding(ENCODING_NAME)
    # ``disallowed_special=()`` — как в ``count_tokens``: спец-строки не
    # считаются спецтокенами и не бросают исключение.
    tokens = encoding.encode(normalized_text, disallowed_special=())
    return tuple(int(token) for token in tokens)


def tokenize(text: str) -> tuple[int, ...]:
    """Нормализует ``text`` и возвращает кортеж id BPE-токенов.

    Детерминированность: одинаковый вход в разных процессах даёт одинаковый
    кортеж (решение — только BPE и нормализация, без рандома).

    Raises:
        TypeError: ``text`` не строка.
    """
    if not isinstance(text, str):
        raise TypeError(f"tokenize() expects str; got {type(text).__name__}")
    return _encode(normalize(text))


def unique_tokens(text: str) -> frozenset[str]:
    """Множество уникальных нормализованных слов ``text`` (REQ-3 п.1, G-5).

    Токен покрытия — слово после :func:`eval.text.normalize.normalize`
    (``normalize(text).split()``), а не BPE-токен: множество слов не зависит
    от позиции фрагмента в документе и от overlap, поэтому ``text_coverage``
    не занижается на границах чанков. ``frozenset`` — иммутабельный
    результат, безопасен для set-операций покрытия.

    Raises:
        TypeError: ``text`` не строка.
    """
    if not isinstance(text, str):
        raise TypeError(f"unique_tokens() expects str; got {type(text).__name__}")
    normalized = normalize(text)
    if not normalized:
        return frozenset()
    return frozenset(normalized.split())


def token_count(text: str) -> int:
    """Число BPE-токенов нормализованного ``text`` (для p50/p95, REQ-3 п.6)."""
    return len(tokenize(text))
