"""Preflight MILCO: структура снапшота, загрузка, sanity, латентность (E7-T1).

Отчёт содержит **фактические** числа для решения «какой MILCO брать в E7»:
``sha256`` весов, время загрузки, устройство, пик RAM/VRAM, детерминизм,
латентность 100 пассажей (p50/p95) и среднее число ненулевых термов.

Тяжёлый стек (``torch``/``sentence_transformers``) импортируется только внутри
:func:`run_preflight`; вызов ``python -m eval milco preflight`` остаётся
единственным местом, где он поднимается. Тексты пассажей не логируются: в
отчёт попадают только длины/хеши и агрегаты.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from eval.harness.milco_offline_check import check_offline_remote_code
from eval.harness.retrieval import _percentile  # noqa: PLC2701 - тот же перцентиль
from eval.runtime import peak_rss_mb, versions
from eval.sparse_milco import (
    MilcoSparseEncoder,
    canonical_milco_alias,
    resolve_milco_model,
)
from rag_parser.core.errors import ModelUnavailableError

__all__ = [
    "DEFAULT_MAX_LENGTH",
    "DEFAULT_PASSAGES",
    "SANITY_TEXTS",
    "load_passages",
    "merge_preflight",
    "run_preflight",
]

#: Три русских текста sanity (фиксированные, не из корпуса).
SANITY_TEXTS: Final[tuple[str, ...]] = (
    "Москва — столица России и крупнейший город страны.",
    "Фотосинтез превращает световую энергию в химическую в хлоропластах.",
    "Теорема Пифагора связывает катеты и гипотенузу прямоугольного треугольника.",
)

#: Предел токенов для замеров: реальные чанки eval-корпуса (~200 слов).
DEFAULT_MAX_LENGTH: Final[int] = 512

#: Сколько пассажей кодировать для p50/p95.
DEFAULT_PASSAGES: Final[int] = 100

#: Размер блока при потоковом sha256.
_CHUNK_SIZE: Final[int] = 1024 * 1024


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def _structure(model_dir: Path) -> list[dict[str, Any]]:
    """Файлы верхнего уровня снапшота: имя, размер, sha256."""
    result: list[dict[str, Any]] = []
    for path in sorted(model_dir.iterdir()):
        if not path.is_file():
            continue
        result.append(
            {
                "name": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    return result


def load_passages(
    datasets_dir: Path, *, limit: int = DEFAULT_PASSAGES
) -> tuple[str, ...]:
    """Первые ``limit`` непустых чанков ``recursive`` из корпуса E2.

    Файлы читаются в отсортированном порядке (детерминизм). Если корпуса нет,
    возвращается пустой кортеж: preflight использует synthetic fallback.
    """
    texts: list[str] = []
    for path in sorted(Path(datasets_dir).glob("*.recursive.json")):
        try:
            artifact = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        records = artifact.get("chunks") if isinstance(artifact, Mapping) else None
        if not isinstance(records, list):
            continue
        for record in records:
            if not isinstance(record, Mapping):
                continue
            text = record.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text)
            if len(texts) >= limit:
                return tuple(texts)
    return tuple(texts)


def _synthetic_passages(limit: int) -> tuple[str, ...]:
    """Fallback без корпуса: 100 коротких русских пассажей."""
    base = (
        "Пассаж номер {index}. В нём описаны физические явления, "
        "математические закономерности и исторические события."
    )
    return tuple(base.format(index=index) for index in range(limit))


def _vram_peak_mb() -> float:
    try:
        import torch
    except Exception:  # pragma: no cover - torch не установлен
        return 0.0
    if not torch.cuda.is_available():
        return 0.0
    return round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 1)


def _sanity(encoder: MilcoSparseEncoder) -> dict[str, Any]:
    vectors = encoder.encode_batch(list(SANITY_TEXTS))
    output_dim = encoder.output_dim
    rows: list[dict[str, Any]] = []
    ok = True
    for text, vector in zip(SANITY_TEXTS, vectors):
        indices = vector.indices
        values = vector.values
        finite = all(
            isinstance(value, float) and value == value and abs(value) != float("inf")
            for value in values
        )
        non_negative = all(value >= 0.0 for value in values)
        in_range = bool(indices) and (
            output_dim is None
            or all(0 <= index < output_dim for index in indices)
        )
        row_ok = bool(indices) and finite and non_negative and in_range
        ok = ok and row_ok
        rows.append(
            {
                "text_chars": len(text),
                "nnz": len(indices),
                "min_index": min(indices) if indices else None,
                "max_index": max(indices) if indices else None,
                "output_dim": output_dim,
                "min_value": round(min(values), 6) if values else None,
                "max_value": round(max(values), 6) if values else None,
                "finite": finite,
                "non_negative": non_negative,
                "indices_in_vocab": in_range,
                "ok": row_ok,
            }
        )
    return {"ok": ok, "vectors": rows}


def _determinism(encoder: MilcoSparseEncoder) -> dict[str, Any]:
    first = encoder.encode_batch(list(SANITY_TEXTS))
    second = encoder.encode_batch(list(SANITY_TEXTS))
    identical = [
        left.indices == right.indices and left.values == right.values
        for left, right in zip(first, second)
    ]
    return {"identical": all(identical), "per_text": identical}


def _latency(
    encoder: MilcoSparseEncoder, passages: Sequence[str]
) -> tuple[dict[str, Any], dict[str, float]]:
    for text in passages[:3]:
        encoder.encode(text)  # прогрев CUDA/аллокаторов
    latencies: list[float] = []
    terms: list[int] = []
    for text in passages:
        started = time.perf_counter()
        vector = encoder.encode(text)
        latencies.append((time.perf_counter() - started) * 1000.0)
        terms.append(len(vector.indices))
    payload = {
        "samples": len(latencies),
        "p50_ms": round(_percentile(latencies, 50), 3),
        "p95_ms": round(_percentile(latencies, 95), 3),
        "mean_ms": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
    }
    term_payload = {
        "mean_nonzero_terms": round(sum(terms) / len(terms), 2) if terms else 0.0,
        "min_nonzero_terms": min(terms) if terms else 0,
        "max_nonzero_terms": max(terms) if terms else 0,
    }
    return payload, term_payload


def _write_report(payload: Mapping[str, Any], *, out_dir: Path, alias: str) -> None:
    """Пишет отчёт одной модели в ``out_dir`` (атомарность не требуется)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"milco_preflight_{alias}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def merge_preflight(
    models: Sequence[Mapping[str, Any]], *, out_path: Path
) -> dict[str, Any]:
    """Пишет сводный ``milco_preflight.json`` из отчётов по моделям."""
    payload = {
        "schema": 1,
        "stage": "milco_preflight",
        "models": {str(model.get("model_alias")): dict(model) for model in models},
        "versions": versions(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


def run_preflight(
    model: str,
    *,
    out_dir: Path,
    device: str = "auto",
    max_length: int | None = DEFAULT_MAX_LENGTH,
    passages: int = DEFAULT_PASSAGES,
    datasets_dir: Path | None = None,
) -> dict[str, Any]:
    """Preflight одной модели; результат пишется в ``out_dir`` и возвращается.

    Ошибка загрузки не пробрасывается: отчёт получает ``status=unavailable``
    и безопасное описание причины. Так ``--model all`` собирает сводку даже
    если один снапшот не поднимается offline.
    """
    if isinstance(passages, bool) or not isinstance(passages, int) or passages <= 0:
        raise ValueError(f"passages must be a positive int; got {passages!r}")
    alias = canonical_milco_alias(model) or str(model)
    resolved = resolve_milco_model(model)
    model_dir = Path(resolved)
    payload: dict[str, Any] = {
        "schema": 1,
        "model_alias": alias,
        "model_name": str(model),
        "model_path": resolved,
        "stage": "milco_preflight",
        "requested_device": device,
        "max_length": max_length,
        "passages_requested": passages,
        "versions": versions(),
    }

    remote_code = check_offline_remote_code(alias)
    payload["offline_remote_code"] = remote_code
    if remote_code["required"] and not remote_code["ok"]:
        payload.update(
            {
                "status": "unavailable",
                "reason": "missing_offline_remote_code",
                "error_type": "MissingOfflineRemoteCode",
                "error": (
                    "MILCO remote code/resolved config is missing from the HF "
                    "cache: "
                    + "; ".join(remote_code["problems"])
                    + ". Восстановление — разовая ручная операция владельца "
                    "(см. eval/RUNBOOK.md, «MILCO offline remote-code»); "
                    "сеть в eval-прогоне запрещена."
                ),
                "load_seconds": 0.0,
                "peak_rss_mb": peak_rss_mb(),
            }
        )
        _write_report(payload, out_dir=out_dir, alias=alias)
        return payload

    if model_dir.is_dir():
        payload["structure"] = _structure(model_dir)

    encoder = MilcoSparseEncoder(
        resolved,
        device=device,
        max_length=max_length,
        batch_size=1,
    )
    load_started = time.perf_counter()
    try:
        encoder.load()
    except ModelUnavailableError as exc:
        payload.update(
            {
                "status": "unavailable",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "load_seconds": round(time.perf_counter() - load_started, 3),
                "peak_rss_mb": peak_rss_mb(),
            }
        )
        _write_report(payload, out_dir=out_dir, alias=alias)
        return payload

    load_seconds = time.perf_counter() - load_started
    info = encoder.info()
    payload["status"] = "ok"
    payload["load_seconds"] = round(load_seconds, 3)
    payload["device"] = info.device
    payload["loaded_max_length"] = info.max_tokens
    payload["weights"] = encoder.weights
    payload["weights_sha256"] = encoder.weights_sha256

    sanity = _sanity(encoder)
    determinism = _determinism(encoder)
    payload["sanity"] = sanity
    payload["determinism"] = determinism

    corpus_passages = load_passages(
        datasets_dir
        if datasets_dir is not None
        else Path(__file__).resolve().parents[1] / "datasets" / "local" / "chunks",
        limit=passages,
    )
    used_synthetic = not corpus_passages
    if used_synthetic:
        corpus_passages = _synthetic_passages(passages)
    latency, terms = _latency(encoder, corpus_passages)
    payload["passages_source"] = "synthetic" if used_synthetic else "corpus:recursive"
    payload["latency"] = latency
    payload["terms"] = terms
    payload["peak_rss_mb"] = peak_rss_mb()
    payload["peak_vram_mb"] = _vram_peak_mb()
    payload["sanity"]["ok"] = bool(sanity["ok"] and determinism["identical"])

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"milco_preflight_{alias}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload
