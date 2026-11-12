"""Офлайн-доступ к BPE-кодировкам ``tiktoken`` (M-01/M-02, REQ-24, TECH-9).

``tiktoken.get_encoding("cl100k_base")`` при холодном кэше делает HTTPS GET
в ``openaipublic``-хранилище Azure **без таймаута**. Для закрытого контура
это недекларированный egress на production request-path (semantic-чанкинг и
``SPARSE_PROVIDER=lexical``), поэтому здесь:

* BPE-файл вендорен рядом с пакетом
  (``chunkers/data/tiktoken/<sha1(url)>``, см. ``NOTICE.md``);
* :func:`ensure_encoding` по умолчанию **никогда** не ходит в сеть: если
  файла кэша нет ни в ``TIKTOKEN_CACHE_DIR``, ни в ``DATA_GYM_CACHE_DIR``,
  ни в вендоренном каталоге, поднимается
  :class:`~rag_parser.core.errors.ModelUnavailableError` с фиксированным
  текстом (без URL и без сетевой трассировки);
* найденный файл сверяется по ``sha256`` (**до** делегирования в ``tiktoken``):
  повреждённая копия не удаляется и не приводит к скачиванию — вместо этого
  поднимается ``ModelUnavailableError`` (L-06);
* скачивание разрешается только явным opt-in ``TIKTOKEN_ALLOW_DOWNLOAD=1``
  (шаг прогрева в ``deploy/scripts/setup-embeddings.sh``).

Модуль архитектурно нейтрален и импортируется без ``tiktoken``: тяжёлый
``import tiktoken`` выполняется **лениво** внутри :func:`ensure_encoding`,
поэтому ``core``/``infrastructure.sparse`` не тянут BPE-стек на импорте.
Тяжёлых зависимостей (``torch``/``transformers``/``chonkie``/``qdrant_client``)
здесь нет.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Tuple

from rag_parser.core.errors import ConfigurationError, ModelUnavailableError

if TYPE_CHECKING:  # pragma: no cover - только для аннотаций
    import tiktoken

__all__ = [
    "ENCODING_URLS",
    "VENDORED_CACHE_DIR",
    "VENDORED_SHA256",
    "encoding_cache_dir",
    "encoding_cache_path",
    "ensure_encoding",
    "find_cached_encoding",
]

#: Канонические URL BPE-файлов. Имя файла кэша ``tiktoken`` — ``sha1(url)``,
#: поэтому добавлять сюда кодировку можно только вместе с вендорингом файла.
ENCODING_URLS: Dict[str, str] = {
    "cl100k_base": (
        "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
    ),
}

#: Каталог с закоммиченным BPE-файлом (``rag_parser/chunkers/data/tiktoken``).
VENDORED_CACHE_DIR = (
    Path(__file__).resolve().parents[1] / "chunkers" / "data" / "tiktoken"
)

#: Ожидаемый ``sha256`` содержимого вендоренного BPE-файла (L-06).
#: Совпадает с ``expected_hash`` в ``tiktoken_ext.openai_public.cl100k_base``;
#: при обновлении кодировки константа меняется вместе с файлом.
VENDORED_SHA256: Dict[str, str] = {
    "cl100k_base": (
        "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
    ),
}

#: Переменные, которые читает сам ``tiktoken.load.read_file_cached``
#: (в этом же порядке приоритета).
_CACHE_ENV_VARS: Tuple[str, ...] = ("TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR")

#: Явный opt-in на скачивание: ``TIKTOKEN_ALLOW_DOWNLOAD=1``.
_DOWNLOAD_OPT_IN = "TIKTOKEN_ALLOW_DOWNLOAD"

#: Фиксированный текст ошибки повреждённой локальной копии BPE (L-06).
_CORRUPTED_MESSAGE = "vendored tiktoken BPE is corrupted"


def _cache_key(name: str) -> str:
    """Возвращает имя файла кэша ``tiktoken`` (``sha1(url)``) для кодировки.

    ``usedforsecurity=False``: sha1 здесь — формат имени файла в ``tiktoken``
    (вход — константа URL), а не примитив безопасности; целостность данных
    обеспечивает ``sha256`` (``VENDORED_SHA256``).
    """
    digest = hashlib.sha1(  # noqa: S324 - не security-примитив, см. докстринг
        ENCODING_URLS[name].encode("utf-8"), usedforsecurity=False
    )
    return digest.hexdigest()


def _require_known(name: str) -> None:
    """Отклоняет кодировки, для которых нет ни URL, ни вендоренного файла.

    Raises:
        ConfigurationError: кодировка не поддерживается этим модулем.
    """
    if name not in ENCODING_URLS:
        raise ConfigurationError(f"unsupported tiktoken encoding: {name}")


def encoding_cache_dir() -> Path:
    """Каталог кэша ``tiktoken`` по приоритету окружения.

    Порядок: ``TIKTOKEN_CACHE_DIR`` → ``DATA_GYM_CACHE_DIR`` → вендоренный
    каталог пакета. Пустые значения переменных игнорируются (``tiktoken``
    трактует пустой ``TIKTOKEN_CACHE_DIR`` как «кэш выключен», что включило
    бы сеть).
    """
    for variable in _CACHE_ENV_VARS:
        value = os.environ.get(variable)
        if value:
            return Path(value)
    return VENDORED_CACHE_DIR


def encoding_cache_path(name: str = "cl100k_base") -> Path:
    """Путь, по которому ``tiktoken`` искал бы файл кодировки ``name``.

    Это **первый** кандидат из :func:`encoding_cache_dir`; фактически
    найденный файл (возможно, вендоренный) возвращает
    :func:`find_cached_encoding`.
    """
    _require_known(name)
    return encoding_cache_dir() / _cache_key(name)


def _candidate_cache_dirs() -> Tuple[Path, ...]:
    """Каталоги-кандидаты: выбранный окружением, затем вендоренный."""
    preferred = encoding_cache_dir()
    if preferred == VENDORED_CACHE_DIR:
        return (VENDORED_CACHE_DIR,)
    return (preferred, VENDORED_CACHE_DIR)


def find_cached_encoding(name: str = "cl100k_base") -> Optional[Path]:
    """Возвращает существующий файл кэша кодировки или ``None``.

    Проверяются только локальные каталоги; сеть не используется.
    """
    _require_known(name)
    file_name = _cache_key(name)
    for directory in _candidate_cache_dirs():
        candidate = directory / file_name
        if candidate.is_file():
            return candidate
    return None


def _sha256(path: Path) -> str:
    """Потоковый ``sha256`` файла (память O(1), без сети)."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_cached_file(name: str, path: Path) -> None:
    """Сверяет ``sha256`` найденного BPE-файла с ожидаемым (L-06).

    Raises:
        ModelUnavailableError: содержимое не совпало (повреждённый checkout,
            CRLF-конверсия). Файл **не** удаляется, сеть не вызывается.
    """
    expected = VENDORED_SHA256[name]
    try:
        actual = _sha256(path)
    except OSError as exc:
        raise ModelUnavailableError(_CORRUPTED_MESSAGE) from exc
    if actual != expected:
        raise ModelUnavailableError(_CORRUPTED_MESSAGE)


def _tiktoken_effective_cache_dir() -> Optional[str]:
    """Каталог, который увидит ``tiktoken.load.read_file_cached``."""
    if "TIKTOKEN_CACHE_DIR" in os.environ:
        return os.environ["TIKTOKEN_CACHE_DIR"] or None
    return os.environ.get("DATA_GYM_CACHE_DIR") or None


def _point_tiktoken_at(directory: Path) -> None:
    """Направляет ``tiktoken`` на каталог с найденным файлом кэша.

    ``tiktoken`` читает переменные окружения в момент загрузки кодировки,
    поэтому вендоренный каталог «включается» через ``TIKTOKEN_CACHE_DIR``.
    Переменная выставляется только при расхождении, чтобы не перетирать
    явную конфигурацию оператора.
    """
    target = str(directory)
    if _tiktoken_effective_cache_dir() == target:
        return
    os.environ["TIKTOKEN_CACHE_DIR"] = target


def ensure_encoding(name: str = "cl100k_base") -> "tiktoken.Encoding":
    """Возвращает кодировку, **не обращаясь к сети** без явного opt-in.

    Args:
        name: Имя кодировки; поддерживаются только внесённые в
            :data:`ENCODING_URLS` (сейчас ``cl100k_base``).

    Returns:
        Загруженная кодировка ``tiktoken``.

    Raises:
        ConfigurationError: кодировка не входит в :data:`ENCODING_URLS`.
        ModelUnavailableError: локальный файл повреждён (``sha256`` не
            совпал) либо файла нет ни в одном каталоге-кандидате, а
            скачивание не разрешено (``TIKTOKEN_ALLOW_DOWNLOAD != 1``).
            Текст фиксированный: без URL, ``str(exc)`` и traceback сети.
    """
    _require_known(name)
    cached = find_cached_encoding(name)
    if cached is not None:
        _verify_cached_file(name, cached)
        _point_tiktoken_at(cached.parent)
        import tiktoken

        return tiktoken.get_encoding(name)
    if os.environ.get(_DOWNLOAD_OPT_IN) == "1":
        import tiktoken

        return tiktoken.get_encoding(name)
    raise ModelUnavailableError(
        f"tiktoken encoding {name} is not cached; "
        "set TIKTOKEN_CACHE_DIR or TIKTOKEN_ALLOW_DOWNLOAD=1"
    )
