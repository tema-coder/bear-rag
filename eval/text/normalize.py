"""Нормализация текста для метрик (ТЗ §«Определения метрик», ADR-008).

Канонический порядок операций — часть контракта метрик: любое расхождение
меняет ``AnswerContainment`` и покрытие токенов.

1. Unicode **NFKC** — совместимая нормализация (полноширинные формы и
   лигатуры → обычные символы);
2. ``str.casefold()`` — регистронезависимое сравнение;
3. ``ё → е`` — русская типографика не должна влиять на совпадение;
4. все не-алфавитно-цифровые символы (по ``str.isalnum()``) → пробел;
5. схлопывание пробелов и ``strip()``.

Функции чистые: вход не мутируется (строки неизменяемы), результат не
зависит от состояния процесса.
"""

from __future__ import annotations

import unicodedata

__all__ = ["contains_normalized", "normalize"]


def normalize(text: str) -> str:
    """Возвращает нормализованную форму ``text``.

    Args:
        text: исходный текст.

    Returns:
        Строка из алфавитно-цифровых символов и одиночных пробелов; для
        непустой строки без букв/цифр — ``""``.

    Raises:
        TypeError: ``text`` не строка.
    """
    if not isinstance(text, str):
        raise TypeError(f"normalize() expects str; got {type(text).__name__}")
    folded = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    separated = "".join(
        character if character.isalnum() else " " for character in folded
    )
    return " ".join(separated.split())


def contains_normalized(haystack: str, needle: str) -> bool:
    """Проверяет вхождение ``needle`` в ``haystack`` после нормализации.

    Обе стороны нормализуются одним и тем же :func:`normalize`, поэтому
    регистр, ``ё``, полноширинные формы и пунктуация не влияют на результат
    (ADR-008: проверка нормализованной подстрокой).

    Args:
        haystack: текст, в котором ищем (родительская секция).
        needle: эталонный фрагмент (``answer_span``).

    Returns:
        ``True``, если нормализованный ``needle`` непуст и входит в
        нормализованный ``haystack``; иначе ``False``.
    """
    if not isinstance(haystack, str) or not isinstance(needle, str):
        raise TypeError("contains_normalized() expects two str arguments")
    normalized_needle = normalize(needle)
    if not normalized_needle:
        # Пустой span не подтверждает ничего: иначе метрика всегда была бы 1.
        return False
    return normalized_needle in normalize(haystack)
