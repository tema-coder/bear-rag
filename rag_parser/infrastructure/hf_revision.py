"""Единая политика HF-revision для реальных провайдеров (M-01, I2-T7b).

До I2-T7b пин ``*_REVISION`` существовал, но включался только если оператор
вспомнил про ENV: пустая строка молча превращалась в ``revision=None``, то
есть в мутабельную ветку ``main``. Здесь политика собрана в двух функциях,
чтобы не дублировать её в четырёх точках загрузки:

* :func:`resolve_hf_revision` — нормализует значение и, если задан
  ``HF_REQUIRE_PINNED_REVISION=1`` (prod-профиль), **отказывает старту**
  при пустом ENV: :class:`ConfigurationError` бросается в конструкторе
  провайдера, до любых обращений к HF Hub;
* :func:`warn_mutable_ref` — при выключенном флаге оставляет в логе один
  ``WARNING`` на загрузку (не на батч), чтобы незапиненная ветка была
  видна в наблюдаемости.

Модуль зависит только от ``core`` (config/errors) и stdlib: импортируется
без ``torch``/``transformers``. Для ``stub``/``lexical`` политика не
применяется — у них нет HF-загрузки.
"""

from __future__ import annotations

import logging
from typing import Optional

from rag_parser.core.config import Settings
from rag_parser.core.errors import ConfigurationError

__all__ = ["resolve_hf_revision", "warn_mutable_ref"]

logger = logging.getLogger(__name__)


def resolve_hf_revision(
    settings: Settings,
    revision: str,
    field_name: str,
    *,
    role: str,
    model_name: str,
) -> Optional[str]:
    """Возвращает нормализованный revision или ``None`` (ветка по умолчанию).

    :param settings: настройки, из которых читается ``HF_REQUIRE_PINNED_REVISION``;
    :param revision: сырое значение соответствующего ``*_REVISION``;
    :param field_name: имя ENV-поля для текста ошибки/предупреждения;
    :param role: роль модели (``dense`` / ``sparse`` / ``rerank``);
    :param model_name: чекпоинт — попадает только в сообщение об ошибке;
    :raises ConfigurationError: флаг ``HF_REQUIRE_PINNED_REVISION=1``, а
        ``revision`` пуст. Бросается при создании провайдера, то есть до
        загрузки весов.
    """
    value = str(revision or "").strip()
    if value:
        return value
    if bool(settings.HF_REQUIRE_PINNED_REVISION):
        raise ConfigurationError(
            f"HF_REQUIRE_PINNED_REVISION=1 requires {field_name} to be set to "
            f"a commit SHA (role={role}, model={model_name}); refusing to "
            "load weights from a mutable ref"
        )
    return None


def warn_mutable_ref(field_name: str, *, model_name: str) -> None:
    """Пишет ``WARNING`` о загрузке с мутабельной ссылки (``main``)."""
    logger.warning(
        "weights loaded from a mutable ref %s; set %s to a commit SHA",
        model_name,
        field_name,
    )
