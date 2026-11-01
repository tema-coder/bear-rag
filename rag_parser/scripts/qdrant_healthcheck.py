"""Health-check Qdrant на stdlib — без ``qdrant_client`` (REQ-18, RISK-7).

Проверка нужна инфраструктуре и ops-скрипту ``deploy/scripts/qdrant.sh``:
сервер может быть жив, а коллекция — отсутствовать или иметь чужую схему.
Поэтому проверяется не только HTTP, но и **наличие обоих named-векторов**
``dense``/``sparse`` (RISK-7: «health-check проверяет наличие обоих named
vectors»), иначе поиск деградирует молча.

Порядок проверок (спека I3-T3 §2):

1. ``GET /healthz`` → 200, иначе ``qdrant_unavailable``;
2. ``GET /collections/{collection}`` → 200, 404 → ``collection_not_found``;
3. в ``result.config.params`` есть ``vectors.dense`` и ``sparse_vectors.sparse``,
   иначе ``collection_schema_mismatch`` (с перечнем отсутствующих);
4. ``points_count`` попадает в отчёт (диагностика пустой коллекции);
   версия сервера — best-effort из ``GET /`` (не влияет на статус).

Коды возврата: ``0`` ok, ``2`` qdrant_unavailable, ``3`` collection_not_found,
``4`` schema_mismatch, ``5`` bad_response (невалидный JSON/неожиданная
структура). Сетевые ошибки и таймауты не печатают traceback (REQ-17): CLI
всегда завершается кодом, а не исключением.

``QDRANT_API_KEY`` читается только через ``SecretStr.get_secret_value()`` и
передаётся заголовком ``api-key``; в stdout/stderr/JSON значение не попадает.

Границы доверия (security-I3-T3, L-02…L-05):

* редиректы **запрещены**: ``api-key`` не должен уезжать на другой origin
  (3xx → ``bad_response``, exit 5);
* ``QDRANT_URL`` с userinfo не печатается: в отчёт попадают только схема, host,
  port и path (query/fragment/userinfo срезаются);
* схема допускается только ``http``/``https``, иначе ``unsupported_scheme``
  (exit 5) — это же обоснование снимает bandit B310;
* невалидный ENV не даёт traceback: ``Settings()`` ленивый, ошибка
  конфигурации → одна строка ``error=invalid_configuration field=...`` (exit 5).

Запуск::

    python -m rag_parser.scripts.qdrant_healthcheck [--json] [--quiet]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Optional
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

from rag_parser.infrastructure.vector_store.schema import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
)

if TYPE_CHECKING:  # pragma: no cover - только для аннотаций
    # Импорт ``Settings`` ленивый: ``core.config`` создаёт ``Settings()`` на
    # уровне модуля и падает на невалидном ENV ещё до входа в CLI (L-05).
    from rag_parser.core.config import Settings

__all__ = [
    "ALLOWED_SCHEMES",
    "DENSE_VECTOR_NAME",
    "SPARSE_VECTOR_NAME",
    "EXIT_BAD_RESPONSE",
    "EXIT_COLLECTION_NOT_FOUND",
    "EXIT_OK",
    "EXIT_QDRANT_UNAVAILABLE",
    "EXIT_SCHEMA_MISMATCH",
    "INVALID_CONFIGURATION",
    "STATUS_BAD_RESPONSE",
    "STATUS_COLLECTION_NOT_FOUND",
    "STATUS_OK",
    "STATUS_QDRANT_UNAVAILABLE",
    "STATUS_SCHEMA_MISMATCH",
    "HealthReport",
    "check",
    "healthz_reachable",
    "main",
    "sanitize_url",
]

# --- Коды возврата (спека I3-T3 §2) -----------------------------------------
EXIT_OK = 0
EXIT_QDRANT_UNAVAILABLE = 2
EXIT_COLLECTION_NOT_FOUND = 3
EXIT_SCHEMA_MISMATCH = 4
EXIT_BAD_RESPONSE = 5

# --- Статусы отчёта: они же ``error=``-токены в человекочитаемом выводе ------
STATUS_OK = "ok"
STATUS_QDRANT_UNAVAILABLE = "qdrant_unavailable"
STATUS_COLLECTION_NOT_FOUND = "collection_not_found"
STATUS_SCHEMA_MISMATCH = "collection_schema_mismatch"
STATUS_BAD_RESPONSE = "bad_response"

#: Токен ошибки конфигурации (L-05): невалидный ENV, а не ответ сервера.
INVALID_CONFIGURATION = "invalid_configuration"

#: Allowlist схем (L-04): ``file://``, ``ftp://`` и прочее не поддерживаются.
ALLOWED_SCHEMES = frozenset({"http", "https"})

#: Неизменяемая таблица «статус → код возврата».
EXIT_CODES: Mapping[str, int] = MappingProxyType(
    {
        STATUS_OK: EXIT_OK,
        STATUS_QDRANT_UNAVAILABLE: EXIT_QDRANT_UNAVAILABLE,
        STATUS_COLLECTION_NOT_FOUND: EXIT_COLLECTION_NOT_FOUND,
        STATUS_SCHEMA_MISMATCH: EXIT_SCHEMA_MISMATCH,
        STATUS_BAD_RESPONSE: EXIT_BAD_RESPONSE,
    }
)


@dataclass(frozen=True)
class HealthReport:
    """Иммутабельный результат проверки.

    ``missing`` — имена отсутствующих named-векторов (только для
    ``collection_schema_mismatch``); ``detail`` — техническая причина
    (HTTP-код, класс ошибки) без секретов.
    """

    status: str
    url: str
    collection: str
    dense: bool = False
    sparse: bool = False
    points_count: Optional[int] = None
    version: Optional[str] = None
    missing: tuple[str, ...] = ()
    detail: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK

    @property
    def exit_code(self) -> int:
        # Неизвестный статус трактуем как bad_response: молчаливый exit 0
        # скрыл бы поломку самого health-check.
        return EXIT_CODES.get(self.status, EXIT_BAD_RESPONSE)

    def to_dict(self) -> dict[str, Any]:
        """JSON-представление (``version``/``missing``/``detail`` — по наличию)."""
        payload: dict[str, Any] = {
            "status": self.status,
            "url": self.url,
            "collection": self.collection,
            "dense": self.dense,
            "sparse": self.sparse,
            "points_count": self.points_count,
        }
        if self.version is not None:
            payload["version"] = self.version
        if self.missing:
            payload["missing"] = list(self.missing)
        if self.detail is not None:
            payload["detail"] = self.detail
        return payload


@dataclass(frozen=True)
class _Response:
    """Ответ HTTP: код и тело (для не-2xx тело не читается)."""

    status: int
    body: bytes


def _base_url(url: str) -> str:
    return url.strip().rstrip("/")


def _url_scheme(url: str) -> str:
    """Схема URL в нижнем регистре; пустая строка для невалидного значения."""
    try:
        return urllib_parse.urlsplit(str(url or "").strip()).scheme.lower()
    except ValueError:  # pragma: no cover - urlsplit редко бросает ValueError
        return ""


def sanitize_url(url: str) -> str:
    """URL для отчёта: только схема, host, port и path (L-03).

    Срезаются userinfo (``user:pass@``), query и fragment: пароль из
    ``QDRANT_URL`` не должен попасть в stdout/JSON/CI-лог. Невалидное значение
    (нет host, не разбирается) → пустая строка: печатать «как есть» нельзя.
    """
    try:
        parts = urllib_parse.urlsplit(str(url or "").strip())
    except ValueError:  # pragma: no cover - urlsplit редко бросает ValueError
        return ""
    host = parts.hostname or ""
    if not host:
        return ""
    try:
        port = parts.port
    except ValueError:
        # Кривой порт: не печатаем его вовсе (в исходной строке может быть
        # userinfo, поэтому исходник не возвращаем).
        port = None
    netloc = f"[{host}]" if ":" in host else host  # IPv6 — в скобках
    if port is not None:
        netloc = f"{netloc}:{port}"
    return urllib_parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _require_allowed_scheme(url: str) -> None:
    """Allowlist схем (L-04): всё, кроме ``http``/``https``, — ``ValueError``."""
    scheme = _url_scheme(url)
    if scheme not in ALLOWED_SCHEMES:
        raise ValueError(f"unsupported URL scheme: {scheme or '<none>'}")


class _NoRedirectHandler(urllib_request.HTTPRedirectHandler):
    """Запрет автоматических редиректов (L-02).

    ``urllib`` по умолчанию на 3xx создаёт **новый** запрос с теми же
    заголовками, т.е. пересылает ``api-key`` на чужой origin. Отказ
    (``redirect_request`` → ``None``) означает, что цепочка обработчиков
    доходит до ``HTTPDefaultErrorHandler`` и отдаёт ``HTTPError`` с кодом 3xx:
    вызывающий видит код ответа, а повторного запроса не происходит.
    """

    def redirect_request(
        self,
        req: urllib_request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        return None


#: Открыватель без редиректов; один на модуль (состояния/куки в нём нет).
#: ``_require_allowed_scheme`` вызывается до ``open`` (см. :func:`_get`), что и
#: закрывает bandit B310: URL не пользовательский, схема проверена allowlist'ом.
_OPENER = urllib_request.build_opener(_NoRedirectHandler)


def _auth_headers(api_key: Any) -> dict[str, str]:
    """Заголовок ``api-key`` только для непустого ключа.

    Принимает ``SecretStr`` (или строку в тестах); значение целиком попадает
    только в заголовок запроса и наружу не выводится.
    """
    if hasattr(api_key, "get_secret_value"):
        value = api_key.get_secret_value()
    else:  # pragma: no cover - защита от вызова с сырой строкой
        value = str(api_key or "")
    return {"api-key": value} if value else {}


def _get(url: str, headers: Mapping[str, str], timeout: float) -> _Response:
    """GET без исключений на HTTP-кодах; сетевые ошибки — ``OSError``.

    ``urllib`` бросает ``HTTPError`` на 4xx/5xx — это валидный ответ сервера,
    поэтому он превращается в :class:`_Response`, а не в исключение. Редиректы
    запрещены (:class:`_NoRedirectHandler`), 3xx приходит сюда как код ответа.
    """
    _require_allowed_scheme(url)
    request = urllib_request.Request(url, headers=dict(headers), method="GET")
    try:
        with _OPENER.open(request, timeout=timeout) as response:  # nosec B310
            return _Response(int(response.status), response.read())
    except urllib_error.HTTPError as exc:
        return _Response(int(exc.code), b"")


def _collection_url(base: str, collection: str) -> str:
    # ``safe=""`` — имя коллекции не должно «расширять» путь запроса.
    return f"{base}/collections/{urllib_parse.quote(collection, safe='')}"


def _has_named_vector(vectors: Any, name: str) -> bool:
    """Есть ли named-вектор ``name``.

    У коллекции без named-векторов ``vectors`` — объект с ``size``/``distance``,
    и ``name`` там отсутствует: это тоже schema mismatch.
    """
    return isinstance(vectors, Mapping) and name in vectors


def _points_count(result: Mapping[str, Any]) -> Optional[int]:
    value = result.get("points_count")
    # bool — подкласс int; счётчик точек булевым быть не может.
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _probe_version(base: str, headers: Mapping[str, str], timeout: float) -> Optional[str]:
    """Best-effort версия сервера из ``GET /``; любые сбои → ``None``."""
    try:
        response = _get(f"{base}/", headers, timeout)
        payload = json.loads(response.body) if response.status == 200 else None
    except (OSError, ValueError):
        return None
    version = payload.get("version") if isinstance(payload, Mapping) else None
    return version if isinstance(version, str) and version else None


def healthz_reachable(settings: Settings) -> bool:
    """Пинг ``/healthz`` без вывода — ожидание старта контейнера в ``up``."""
    raw_base = _base_url(settings.QDRANT_URL)
    if _url_scheme(raw_base) not in ALLOWED_SCHEMES:
        return False
    base = sanitize_url(raw_base)
    if not base:
        return False
    headers = _auth_headers(settings.QDRANT_API_KEY)
    try:
        response = _get(
            f"{base}/healthz",
            headers,
            float(settings.QDRANT_TIMEOUT_S),
        )
    except (OSError, ValueError):
        # ValueError — кривой URL/схема (I-06): ожидание не должно падать
        # traceback'ом, ``up`` просто сообщит, что сервер не ответил.
        return False
    return response.status == 200


def check(settings: Settings) -> HealthReport:
    """Выполняет проверки §2 и возвращает отчёт (исключений не бросает).

    ``settings`` не мутируется: отчёт — новый объект. В отчёт попадает только
    санитизированный URL (:func:`sanitize_url`) — без userinfo/query.
    """
    raw_base = _base_url(settings.QDRANT_URL)
    base = sanitize_url(raw_base)
    collection = settings.QDRANT_COLLECTION
    timeout = float(settings.QDRANT_TIMEOUT_S)
    headers = _auth_headers(settings.QDRANT_API_KEY)

    def report(status: str, **kwargs: Any) -> HealthReport:
        return HealthReport(
            status=status, url=base, collection=collection, **kwargs
        )

    if _url_scheme(raw_base) not in ALLOWED_SCHEMES:
        # L-04: file://, ftp:// и прочее не открываем вовсе.
        return report(STATUS_BAD_RESPONSE, detail="unsupported_scheme")
    if not base:
        return report(STATUS_BAD_RESPONSE, detail="invalid_url")

    try:
        health = _get(f"{base}/healthz", headers, timeout)
        if 300 <= health.status < 400:
            # L-02: редирект не считается успехом — ключ никуда не ушёл,
            # но доверять ответу нельзя.
            return report(
                STATUS_BAD_RESPONSE, detail=f"redirect_http_{health.status}"
            )
        if health.status != 200:
            return report(
                STATUS_QDRANT_UNAVAILABLE, detail=f"healthz_http_{health.status}"
            )
        response = _get(_collection_url(base, collection), headers, timeout)
    except (urllib_error.URLError, TimeoutError, OSError, ValueError) as exc:
        # Только класс ошибки: сообщение urllib содержит URL и не нужно в отчёте.
        return report(STATUS_QDRANT_UNAVAILABLE, detail=type(exc).__name__)

    if 300 <= response.status < 400:
        return report(STATUS_BAD_RESPONSE, detail=f"redirect_http_{response.status}")
    if response.status == 404:
        return report(STATUS_COLLECTION_NOT_FOUND, detail="collection_http_404")
    if response.status == 401 or response.status == 403:
        # Ключ не принят: сервер жив, диагностировать нужно конфигурацию.
        return report(STATUS_BAD_RESPONSE, detail=f"collection_http_{response.status}")
    if response.status != 200:
        return report(
            STATUS_QDRANT_UNAVAILABLE, detail=f"collection_http_{response.status}"
        )

    try:
        payload = json.loads(response.body)
    except ValueError:
        return report(STATUS_BAD_RESPONSE, detail="invalid_json")
    if not isinstance(payload, Mapping):
        return report(STATUS_BAD_RESPONSE, detail="unexpected_json_root")
    result = payload.get("result")
    if not isinstance(result, Mapping):
        return report(STATUS_BAD_RESPONSE, detail="missing_result")
    config = result.get("config")
    params = config.get("params") if isinstance(config, Mapping) else None
    if not isinstance(params, Mapping):
        return report(STATUS_BAD_RESPONSE, detail="missing_config_params")

    dense_present = _has_named_vector(params.get("vectors"), DENSE_VECTOR_NAME)
    sparse_present = _has_named_vector(
        params.get("sparse_vectors"), SPARSE_VECTOR_NAME
    )
    missing = tuple(
        name
        for name, present in (
            (DENSE_VECTOR_NAME, dense_present),
            (SPARSE_VECTOR_NAME, sparse_present),
        )
        if not present
    )

    points_count = _points_count(result)
    version = _probe_version(base, headers, timeout)

    if missing:
        return report(
            STATUS_SCHEMA_MISMATCH,
            dense=dense_present,
            sparse=sparse_present,
            points_count=points_count,
            version=version,
            missing=missing,
        )
    return report(
        STATUS_OK,
        dense=True,
        sparse=True,
        points_count=points_count,
        version=version,
    )


def _format_human(report: HealthReport) -> str:
    """Человекочитаемый вывод: по строке на факт, без секретов."""
    lines = [f"status: {report.status}"]
    if report.url:
        lines.append(f"url: {report.url}")
    lines.extend(
        [
            f"collection: {report.collection}",
            f"dense: {'yes' if report.dense else 'no'}",
            f"sparse: {'yes' if report.sparse else 'no'}",
        ]
    )
    if report.points_count is not None:
        lines.append(f"points_count: {report.points_count}")
    if report.version is not None:
        lines.append(f"version: {report.version}")
    if report.missing:
        lines.append(f"missing: {', '.join(report.missing)}")
    if report.detail is not None:
        lines.append(f"detail: {report.detail}")
    if not report.ok:
        lines.append(f"error: {report.status}")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qdrant_healthcheck",
        description=(
            "Проверка доступности Qdrant и схемы коллекции (dense+sparse) "
            "без qdrant_client. Параметры — из ENV (Settings)."
        ),
    )
    parser.add_argument(
        "--json", action="store_true", help="одна строка JSON вместо текста"
    )
    parser.add_argument(
        "--quiet", action="store_true", help="ничего не печатать, только exit-код"
    )
    return parser


def _config_error_fields(exc: BaseException) -> tuple[str, ...]:
    """Имена полей невалидной конфигурации — **без значений** (L-05).

    ``pydantic.ValidationError.errors()`` содержит ``input_value``; его нельзя
    печатать (оператор мог положить ключ не в ту переменную). Берём только
    ``loc``.
    """
    errors = getattr(exc, "errors", None)
    if not callable(errors):
        return ()
    try:
        raw = errors()
    except Exception:  # noqa: BLE001 - отчёт не должен падать на отчёте  # pragma: no cover
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return ()
    names: list[str] = []
    for item in raw:
        loc = item.get("loc") if isinstance(item, Mapping) else None
        if not isinstance(loc, Sequence) or isinstance(loc, (str, bytes)):
            continue
        name = ".".join(str(part) for part in loc)
        if name and name not in names:
            names.append(name)
    return tuple(names)


def _emit_config_error(
    exc: BaseException, *, quiet: bool, as_json: bool
) -> int:
    """Одна диагностическая строка вместо traceback (REQ-17, L-05)."""
    fields = _config_error_fields(exc)
    if not quiet:
        if as_json:
            payload = {
                "status": STATUS_BAD_RESPONSE,
                "error": INVALID_CONFIGURATION,
                "invalid_fields": list(fields),
            }
            print(json.dumps(payload, ensure_ascii=False))
        else:
            suffix = f" field={','.join(fields)}" if fields else ""
            print(f"error={INVALID_CONFIGURATION}{suffix}")
    return EXIT_BAD_RESPONSE


def main(
    argv: Optional[Sequence[str]] = None, settings: Optional[Settings] = None
) -> int:
    """CLI-точка входа: всегда возвращает код, никогда не печатает traceback."""
    args = _build_parser().parse_args(argv)
    if settings is None:
        # Ленивый импорт и ленивое создание Settings: ``core.config``
        # инстанцирует ``Settings()`` на уровне модуля и на невалидном ENV
        # бросает ValidationError ещё до входа в CLI (L-05).
        try:
            from rag_parser.core.config import Settings as SettingsClass

            resolved = SettingsClass()
        except Exception as exc:  # noqa: BLE001 - REQ-17: без traceback в выводе
            return _emit_config_error(exc, quiet=args.quiet, as_json=args.json)
    else:
        resolved = settings

    try:
        report = check(resolved)
    except Exception as exc:  # noqa: BLE001 - REQ-17: без traceback в выводе
        # Сюда попадают только баги самого health-check. Печатаем класс
        # ошибки (не сообщение: в нём может быть URL/детали среды) и
        # санитизированный URL (без userinfo/query).
        report = HealthReport(
            status=STATUS_BAD_RESPONSE,
            url=sanitize_url(_base_url(resolved.QDRANT_URL)),
            collection=resolved.QDRANT_COLLECTION,
            detail=type(exc).__name__,
        )

    if not args.quiet:
        if args.json:
            print(json.dumps(report.to_dict(), ensure_ascii=False))
        else:
            print(_format_human(report))
    return report.exit_code


if __name__ == "__main__":  # pragma: no cover - вход через `python -m`
    sys.exit(main())
