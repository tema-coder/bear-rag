"""CLI харнесса: ``smoke``, ``manifest``, ``extract``, ``chunk``,
``validate-labels``, ``sample-audit``, ``collection`` и ``index`` (REQ-1…REQ-6,
REQ-11, REQ-15, REQ-24, REQ-26).

Модуль лёгкий: тяжёлый smoke-контур, обход корпуса, парсеры и чанкер
импортируются только в обработчике команды, поэтому
``python -m eval.cli --help`` не поднимает провайдеров и не читает ``input/``.
Коды возврата: ``0`` — прогон завершён (даже с ошибками документов, REQ-16),
``2`` — ошибка прогона/аргументов/конфигурации, ``3`` — Qdrant недоступен.

Примеры::

    python -m eval.cli manifest --input input --out eval/datasets/local/manifest.json
    python -m eval.cli extract --manifest eval/datasets/local/manifest.json \\
        --out eval/datasets/local [--force] [--only <document_id>]
    python -m eval.cli chunk --manifest eval/datasets/local/manifest.json \\
        --out eval/datasets/local [--force] [--chunkers recursive,token]
    python -m eval.cli validate-labels --labels eval/datasets/local/labels.jsonl \\
        --manifest eval/datasets/local/manifest.json \\
        --extracted eval/datasets/local/extracted \\
        --chunks eval/datasets/local/chunks \\
        --out eval/datasets/local [--permissive] [--audit labels_audit.jsonl] \\
        [--profile labels_profile.json]
    python -m eval.cli sample-audit --labels eval/datasets/local/labels.jsonl \\
        --out eval/datasets/local/labels_audit.jsonl --seed 42
    python -m eval.cli collection create --chunker recursive
    python -m eval.cli collection verify --chunker recursive
    python -m eval.cli collection delete --chunker recursive | --all
    python -m eval.cli index --chunker recursive [--rebuild-index] [--cleanup]
    python -m eval.cli run --chunker recursive [--modes hybrid,dense_only] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

__all__ = ["main"]

EXIT_OK = 0
EXIT_FAILURE = 2
EXIT_UNAVAILABLE = 3


def _default_manifest_path() -> Path:
    """Путь манифеста по умолчанию: ``eval/datasets/local/manifest.json``."""
    from eval.config import EVAL_ROOT

    return EVAL_ROOT / "datasets" / "local" / "manifest.json"


def _default_datasets_dir() -> Path:
    """Каталог артефактов корпуса по умолчанию: ``eval/datasets/local``."""
    from eval.config import EVAL_ROOT

    return EVAL_ROOT / "datasets" / "local"


def _parser() -> argparse.ArgumentParser:
    from eval.config import CHUNKERS

    parser = argparse.ArgumentParser(prog="python -m eval.cli")
    subparsers = parser.add_subparsers(dest="command", required=True)

    smoke = subparsers.add_parser(
        "smoke", help="offline smoke-прогон на stub-провайдерах"
    )
    smoke.add_argument(
        "--out",
        required=True,
        type=Path,
        help="каталог артефактов (run.json, metrics.csv, per_query.jsonl, report.md)",
    )

    manifest = subparsers.add_parser(
        "manifest",
        help="манифест корпуса: sha256, форматы, degraded-покрытие",
    )
    manifest.add_argument(
        "--input",
        type=Path,
        default=Path("input"),
        help="корень корпуса (default: input)",
    )
    manifest.add_argument(
        "--out",
        type=Path,
        default=None,
        help="куда писать manifest.json (default: eval/datasets/local/manifest.json)",
    )

    extract = subparsers.add_parser(
        "extract",
        help="извлечение Markdown/дерева корпуса (dedoc + PDF subprocess)",
    )
    extract.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="manifest.json (default: eval/datasets/local/manifest.json)",
    )
    extract.add_argument(
        "--out",
        type=Path,
        default=None,
        help="каталог артефактов extracted/ и failures.jsonl (default: eval/datasets/local)",
    )
    extract.add_argument(
        "--force",
        action="store_true",
        help="перепарсить документы, даже если meta.status == ok",
    )
    extract.add_argument(
        "--only",
        action="append",
        default=None,
        metavar="DOCUMENT_ID",
        help="только указанные document_id (можно повторять или через запятую)",
    )
    extract.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="корень корпуса (default: manifest.corpus_root относительно корня репозитория)",
    )
    extract.add_argument(
        "--pdf-python",
        type=Path,
        default=None,
        help="интерпретатор PDF-воркера (default: EVAL_PDF_PYTHON или rag_parser/.venv/bin/python)",
    )

    chunk = subparsers.add_parser(
        "chunk",
        help="чанкинг корпуса (recursive/token) и отчёт целостности",
    )
    chunk.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="manifest.json (default: eval/datasets/local/manifest.json)",
    )
    chunk.add_argument(
        "--out",
        type=Path,
        default=None,
        help="каталог артефактов chunks/ + integrity (default: eval/datasets/local)",
    )
    chunk.add_argument(
        "--force",
        action="store_true",
        help="пересчитать чанки, даже если sha256 и параметры совпадают",
    )
    chunk.add_argument(
        "--chunkers",
        default="recursive,token",
        metavar="LIST",
        help="конфиги чанкинга через запятую (default: recursive,token)",
    )
    chunk.add_argument(
        "--embedding-max-tokens",
        type=int,
        default=8192,
        help="лимит эмбеддера для overflow_share (default: 8192)",
    )

    validate_labels = subparsers.add_parser(
        "validate-labels",
        help="валидация эталонов против манифеста, выгрузки и чанков",
    )
    validate_labels.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="labels.jsonl (default: eval/datasets/local/labels.jsonl)",
    )
    validate_labels.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="manifest.json (default: eval/datasets/local/manifest.json)",
    )
    validate_labels.add_argument(
        "--extracted",
        type=Path,
        default=None,
        help="каталог extracted/ (default: eval/datasets/local/extracted)",
    )
    validate_labels.add_argument(
        "--chunks",
        type=Path,
        default=None,
        help="каталог chunks/ (default: eval/datasets/local/chunks)",
    )
    validate_labels.add_argument(
        "--out",
        type=Path,
        default=None,
        help="куда писать labels.jsonl и labels_rejected.jsonl "
        "(default: eval/datasets/local)",
    )
    validate_labels.add_argument(
        "--permissive",
        action="store_true",
        help="без требования ровно 5 × ok-документов; недобор только в отчёте",
    )
    validate_labels.add_argument(
        "--audit",
        type=Path,
        default=None,
        help="labels_audit.jsonl для audit_agreement и флага labels_unreliable",
    )
    validate_labels.add_argument(
        "--profile",
        type=Path,
        default=None,
        help="labels_profile.json с явными профилями распределения типов "
        "(default: без профиля)",
    )

    sample_audit = subparsers.add_parser(
        "sample-audit",
        help="детерминированная выборка 10%% эталонов для ручного аудита",
    )
    sample_audit.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="labels.jsonl (default: eval/datasets/local/labels.jsonl)",
    )
    sample_audit.add_argument(
        "--out",
        type=Path,
        default=None,
        help="labels_audit.jsonl (default: eval/datasets/local/labels_audit.jsonl)",
    )
    sample_audit.add_argument(
        "--seed",
        type=int,
        default=42,
        help="seed выборки (default: 42)",
    )
    sample_audit.add_argument(
        "--fraction",
        type=float,
        default=0.10,
        help="доля выборки (default: 0.10)",
    )

    collection = subparsers.add_parser(
        "collection",
        help="жизненный цикл изолированной коллекции rag_eval_<config_hash>",
    )
    collection_sub = collection.add_subparsers(
        dest="collection_command", required=True
    )

    collection_create = collection_sub.add_parser(
        "create",
        help="создать коллекцию (или идемпотентно верифицировать) и напечатать факты",
    )
    collection_create.add_argument(
        "--chunker",
        required=True,
        choices=CHUNKERS,
        help="конфиг чанкинга, входящий в config_hash",
    )
    collection_create.add_argument(
        "--dim",
        type=int,
        default=None,
        help="размерность dense-вектора (default: EMBEDDING_DIM)",
    )

    collection_verify = collection_sub.add_parser(
        "verify",
        help="JSON фактических параметров коллекции; exit 2 при расхождении",
    )
    collection_verify.add_argument(
        "--chunker",
        required=True,
        choices=CHUNKERS,
        help="конфиг чанкинга, входящий в config_hash",
    )

    collection_delete = collection_sub.add_parser(
        "delete",
        help="удалить только каноничные rag_eval_<64 hex> (rag_dev не трогается)",
    )
    delete_target = collection_delete.add_mutually_exclusive_group(required=True)
    delete_target.add_argument(
        "--chunker",
        choices=CHUNKERS,
        help="удалить коллекцию конкретного чанкера",
    )
    delete_target.add_argument(
        "--all",
        action="store_true",
        dest="delete_all",
        help="удалить все каноничные eval-коллекции",
    )

    index = subparsers.add_parser(
        "index",
        help="cold/warm индексация корпуса E2 в rag_eval_<config_hash>",
    )
    index.add_argument(
        "--chunker",
        required=True,
        choices=CHUNKERS,
        help="конфиг чанкинга (источник — chunks/<id>.<chunker>.json)",
    )
    index.add_argument(
        "--rebuild-index",
        action="store_true",
        help="удалить каноничную коллекцию и проиндексировать заново",
    )
    index.add_argument(
        "--cleanup",
        action="store_true",
        help="удалить коллекцию после успешной записи run.json",
    )
    index.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="manifest.json (default: eval/datasets/local/manifest.json)",
    )
    index.add_argument(
        "--datasets",
        type=Path,
        default=None,
        help="каталог extracted/, chunks/, failures.jsonl (default: eval/datasets/local)",
    )
    index.add_argument(
        "--out",
        type=Path,
        default=None,
        help="каталог результатов eval/results (default: eval/results)",
    )

    run = subparsers.add_parser(
        "run",
        help="retrieval-прогон по labels: hybrid и dense-only (REQ-7/8/19/25)",
    )
    run.add_argument(
        "--chunker",
        required=True,
        choices=CHUNKERS,
        help="конфиг чанкинга проиндексированной коллекции",
    )
    run.add_argument(
        "--modes",
        default="hybrid,dense_only",
        metavar="LIST",
        help="режимы через запятую (default: hybrid,dense_only)",
    )
    run.add_argument(
        "--limit",
        type=int,
        default=None,
        help="взять первые N вопросов (smoke/отладка, помечается в run.json)",
    )
    run.add_argument(
        "--index-run",
        type=Path,
        default=None,
        help="каталог (или run.json) прогона индексации "
        "(default: последний для чанкера)",
    )
    run.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="labels.jsonl (default: eval/datasets/local/labels.jsonl)",
    )
    run.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="manifest.json (default: eval/datasets/local/manifest.json)",
    )
    run.add_argument(
        "--datasets",
        type=Path,
        default=None,
        help="каталог chunks/ (default: eval/datasets/local)",
    )
    run.add_argument(
        "--out",
        type=Path,
        default=None,
        help="каталог результатов eval/results (default: eval/results)",
    )
    return parser


def _run_smoke(out: Path) -> int:
    from eval.harness.smoke import run_smoke

    result = run_smoke(out)
    print(f"eval smoke ok: {result.run_id} → {result.out_dir}")
    return EXIT_OK


def _run_manifest(input_root: Path, out: Path | None) -> int:
    """Строит манифест и пишет его атомарно (``write_json`` → ``os.replace``)."""
    from eval.datasets.manifest import build_manifest
    from eval.io.jsonl import write_json

    target = Path(out) if out is not None else _default_manifest_path()
    manifest = build_manifest(input_root)
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, manifest)
    print(
        "eval manifest ok: "
        f"files={manifest['files_total']} "
        f"formats={manifest['formats_covered']} "
        f"coverage={manifest['coverage']} → {target}"
    )
    return EXIT_OK


def _parse_only(values: list[str] | None) -> set[str] | None:
    """Собирает ``--only`` (повторы и значения через запятую) в множество."""
    if not values:
        return None
    selected: set[str] = set()
    for value in values:
        for part in value.split(","):
            item = part.strip()
            if item:
                selected.add(item)
    return selected or None


def _run_extract(
    manifest_path: Path | None,
    out: Path | None,
    *,
    force: bool,
    only: list[str] | None,
    corpus: Path | None,
    pdf_python: Path | None,
) -> int:
    """Извлекает корпус; код 0 даже при ошибках отдельных документов (REQ-16)."""
    from eval.datasets.extract import extract_corpus
    from eval.io.jsonl import read_json

    manifest_target = (
        Path(manifest_path) if manifest_path is not None else _default_manifest_path()
    )
    target = Path(out) if out is not None else _default_datasets_dir()
    manifest = read_json(manifest_target)
    summary = extract_corpus(
        manifest,
        target,
        force=force,
        only=_parse_only(only),
        corpus_root=corpus,
        pdf_python=pdf_python,
    )
    print(
        "eval extract ok: "
        f"ok={summary['ok']} failed={summary['failed']} "
        f"skipped={summary['skipped']} warm={summary['warm_skipped']} "
        f"duration_ms={summary['duration_ms']} → {target}"
    )
    return EXIT_OK


def _run_chunk(
    manifest_path: Path | None,
    out: Path | None,
    *,
    force: bool,
    chunkers: str,
    embedding_max_tokens: int,
) -> int:
    """Чанкует корпус и собирает отчёт целостности; код 0 при ошибках документов."""
    from eval.datasets.chunk import chunk_corpus
    from eval.datasets.integrity import build_integrity_report
    from eval.io.jsonl import read_json

    manifest_target = (
        Path(manifest_path) if manifest_path is not None else _default_manifest_path()
    )
    target = Path(out) if out is not None else _default_datasets_dir()
    manifest = read_json(manifest_target)
    names = tuple(part.strip() for part in chunkers.split(",") if part.strip())
    summary = chunk_corpus(
        target / "extracted",
        manifest,
        target,
        chunkers=names,
        force=force,
    )
    integrity = build_integrity_report(
        target / "extracted",
        target,
        manifest,
        chunkers=names,
        embedding_max_tokens=embedding_max_tokens,
    )
    totals = ", ".join(
        f"{name}={count}" for name, count in summary["chunks_total"].items()
    )
    print(
        "eval chunk ok: "
        f"ok={summary['ok']} failed={summary['failed']} "
        f"skipped={summary['skipped']} warm={summary['warm_skipped']} "
        f"chunks[{totals}] rows={integrity['rows_total']} "
        f"duration_ms={summary['duration_ms']} → {target}"
    )
    return EXIT_OK


def _run_validate_labels(
    labels_path: Path | None,
    manifest_path: Path | None,
    extracted: Path | None,
    chunks: Path | None,
    out: Path | None,
    *,
    permissive: bool,
    audit: Path | None,
    profile: Path | None = None,
) -> int:
    """Валидирует эталоны и пишет ``labels.jsonl``/``labels_rejected.jsonl``.

    Пустой/нечитаемый файл эталонов — понятное сообщение и код 2 без
    traceback (REQ-5). Strict-режим требует ровно 5 × ok-документов; в
    permissive недобор только фиксируется в отчёте. ``--profile`` добавляет
    явные профили распределения типов (файл аудируемый, см.
    :func:`eval.datasets.validate.load_profile`).
    """
    from eval.datasets.audit import audit_agreement, audited_count, load_audit
    from eval.datasets.labels import LABELS_FILE
    from eval.datasets.validate import (
        load_profile,
        validate_labels,
        write_validation_outputs,
    )
    from eval.io.jsonl import read_json, read_jsonl

    target = Path(out) if out is not None else _default_datasets_dir()
    labels_target = (
        Path(labels_path) if labels_path is not None else target / LABELS_FILE
    )
    manifest_target = (
        Path(manifest_path) if manifest_path is not None else _default_manifest_path()
    )
    extracted_dir = (
        Path(extracted) if extracted is not None else target / "extracted"
    )
    chunks_dir = Path(chunks) if chunks is not None else target / "chunks"

    try:
        rows = read_jsonl(labels_target)
    except Exception as exc:  # граница команды: битый/отсутствующий файл
        print(
            f"eval validate-labels: cannot read labels "
            f"({type(exc).__name__}: {exc})",
            file=sys.stderr,
        )
        return EXIT_FAILURE
    if not rows:
        print(
            "eval validate-labels: labels are empty — generate labels first "
            f"({labels_target.name})",
            file=sys.stderr,
        )
        return EXIT_FAILURE

    manifest = read_json(manifest_target)
    profile_map = None
    if profile is not None:
        manifest_documents = manifest.get("documents")
        document_ids = (
            [
                record["document_id"]
                for record in manifest_documents
                if isinstance(record, Mapping)
                and isinstance(record.get("document_id"), str)
            ]
            if isinstance(manifest_documents, Sequence)
            and not isinstance(manifest_documents, str)
            else None
        )
        profile_map = load_profile(profile, document_ids=document_ids)
    report = validate_labels(
        rows,
        manifest,
        extracted_dir,
        chunks_dir,
        strict=not permissive,
        profile=profile_map,
    )

    if audit is not None:
        audit_rows = load_audit(audit)
        if audited_count(audit_rows):
            report = report.with_audit_agreement(audit_agreement(audit_rows))

    accepted_path, rejected_path = write_validation_outputs(target, report)
    for rejection in report.rejected[:10]:
        print(
            f"eval validate-labels: rejected {rejection.question_id}: "
            f"{rejection.reason}: {rejection.details}",
            file=sys.stderr,
        )
    if len(report.rejected) > 10:
        print(
            f"eval validate-labels: ... and {len(report.rejected) - 10} more "
            f"rejections → {rejected_path.name}",
            file=sys.stderr,
        )
    agreement = (
        "n/a" if report.audit_agreement is None else f"{report.audit_agreement:.3f}"
    )
    print(
        "eval validate-labels: "
        f"accepted={report.rows} rejected={len(report.rejected)} "
        f"ok_documents={report.ok_documents} expected={report.expected_total} "
        f"strict={report.strict} strict_ok={report.strict_ok} "
        f"distribution_ok={report.distribution_ok} "
        f"audit_agreement={agreement} "
        f"labels_unreliable={report.labels_unreliable} "
        f"degraded={len(report.degraded_reasons)} → {target} "
        f"({accepted_path.name}, {rejected_path.name})"
    )

    if permissive:
        return EXIT_OK if report.rows else EXIT_FAILURE
    return EXIT_OK if report.strict_ok else EXIT_FAILURE


def _run_sample_audit(
    labels_path: Path | None,
    out: Path | None,
    *,
    seed: int,
    fraction: float,
) -> int:
    """Детерминированная выборка 10% и шаблон ``labels_audit.jsonl`` (REQ-26)."""
    from eval.datasets.audit import sample_audit, write_audit_template
    from eval.datasets.labels import LABELS_FILE, load_labels

    target_dir = _default_datasets_dir()
    labels_target = (
        Path(labels_path) if labels_path is not None else target_dir / LABELS_FILE
    )
    audit_target = (
        Path(out) if out is not None else target_dir / "labels_audit.jsonl"
    )
    labels = load_labels(labels_target)
    if not labels:
        print(
            "eval sample-audit: labels are empty — nothing to audit "
            f"({labels_target.name})",
            file=sys.stderr,
        )
        return EXIT_FAILURE
    sample = sample_audit(labels, fraction=fraction, seed=seed)
    written = write_audit_template(audit_target, sample)
    print(
        "eval sample-audit ok: "
        f"sampled={len(sample)} of {len(labels)} seed={seed} "
        f"rows={written} → {audit_target}"
    )
    return EXIT_OK


def _settings():
    """``Settings`` из ENV/``.env``: Qdrant-адрес, таймаут, ``EMBEDDING_DIM``."""
    from rag_parser.core.config import Settings

    return Settings()


def _collection_name(chunker: str) -> tuple[object, str]:
    """``EvalConfig`` и имя ``rag_eval_<config_hash>`` для чанкера."""
    from eval.config import EvalConfig
    from eval.store import eval_collection_name

    config = EvalConfig()
    return config, eval_collection_name(config, chunker=chunker)


def _print_actuals(actual) -> None:
    """Печатает фактические параметры коллекции JSON-ом (без секретов)."""
    print(
        json.dumps(
            actual.to_dict(),
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
    )


def _run_collection_create(chunker: str, dim: int | None) -> int:
    """Создаёт/идемпотентно верифицирует eval-коллекцию и печатает факты."""
    from eval.store import EVAL_PREFIX, build_eval_client, ensure_eval_collection

    settings = _settings()
    client = build_eval_client(settings)
    _, name = _collection_name(chunker)
    dimension = int(dim) if dim is not None else int(settings.EMBEDDING_DIM)
    actual = ensure_eval_collection(
        client,
        name,
        dim=dimension,
        config_hash=name[len(EVAL_PREFIX):],
    )
    print(f"eval collection create ok: {name}")
    _print_actuals(actual)
    return EXIT_OK


def _run_collection_verify(chunker: str) -> int:
    """Печатает JSON фактических параметров; расхождение → ``EXIT_FAILURE``."""
    from eval.store import EVAL_PREFIX, build_eval_client, verify_eval_collection

    settings = _settings()
    client = build_eval_client(settings)
    _, name = _collection_name(chunker)
    actual = verify_eval_collection(
        client,
        name,
        dim=int(settings.EMBEDDING_DIM),
        config_hash=name[len(EVAL_PREFIX):],
    )
    _print_actuals(actual)
    return EXIT_OK


def _run_collection_delete(chunker: str | None, delete_all: bool) -> int:
    """Удаляет одну каноничную коллекцию или все; ``rag_dev`` не трогается."""
    from eval.store import build_eval_client, delete_eval_collections

    client = build_eval_client(_settings())
    name = None
    if not delete_all:
        _, name = _collection_name(chunker or "")
    deleted = delete_eval_collections(client, name=name)
    if deleted:
        print("eval collection delete ok: " + ", ".join(deleted))
    else:
        print("eval collection delete: nothing to delete")
    return EXIT_OK


def _index_config(
    manifest: Path | None, datasets: Path | None, out: Path | None
):
    """``EvalConfig`` с переопределёнными путями артефактов (не мутирует дефолт)."""
    from eval.config import EvalConfig, EvalPaths

    base = EvalConfig()
    if manifest is None and datasets is None and out is None:
        return base
    paths = EvalPaths(
        root=base.paths.root,
        datasets=Path(datasets) if datasets is not None else base.paths.datasets,
        results=Path(out) if out is not None else base.paths.results,
    )
    kwargs = {"paths": paths}
    if manifest is not None:
        kwargs["manifest_path"] = Path(manifest)
    return EvalConfig(**kwargs)


def _run_index(
    chunker: str,
    *,
    rebuild: bool,
    cleanup: bool,
    manifest: Path | None,
    datasets: Path | None,
    out: Path | None,
) -> int:
    """Cold/warm индексация корпуса в изолированную eval-коллекцию (E3-T2)."""
    from eval.config import config_hash
    from eval.io.jsonl import read_json
    from eval.runtime import set_offline_env
    from eval.store import build_eval_client
    from eval.store.index import index_corpus
    from eval.store.stack import build_eval_stack

    set_offline_env()
    settings = _settings()
    config = _index_config(manifest, datasets, out)
    digest = config_hash(config, chunker=chunker)
    collection = "rag_eval_" + digest
    client = build_eval_client(settings)
    stack = build_eval_stack(
        settings, client=client, collection=collection, chunker=chunker
    )
    result = index_corpus(
        config,
        chunker=chunker,
        stack=stack,
        client=client,
        collection=collection,
        config_digest=digest,
        manifest=read_json(config.manifest_path),
        extracted_dir=config.paths.datasets / "extracted",
        chunks_dir=config.paths.datasets / "chunks",
        failures_path=config.paths.datasets / "failures.jsonl",
        results_dir=config.paths.results,
        rebuild=rebuild,
        cleanup=cleanup,
    )
    print(
        "eval index ok: "
        f"cold={str(result.cold).lower()} indexed={result.indexed} "
        f"chunks={result.run['chunks_total']} "
        f"documents={result.run['documents_indexed']} "
        f"duration_s={result.run['cold_duration_s']} "
        f"collection={result.run['collection_name']} → {result.out_dir}"
    )
    return EXIT_OK


def _find_index_run(
    results_dir: Path, chunker: str
) -> tuple[str, Path, Mapping]:
    """Последний ``run.json`` индексации для чанкера (E3-T2).

    Кандидат — каталог с ``run.json``, где совпадают ``chunker`` и каноничное
    имя ``rag_eval_*``. Сортировка по ``run_id`` (timestamp-префикс) даёт
    последний прогон без чтения mtime.

    Raises:
        EvalConfigError: подходящего прогона нет.
        EvalDataError: ``run.json`` не объект.
    """
    from eval.errors import EvalConfigError, EvalDataError
    from eval.io.jsonl import read_json

    candidates: list[tuple[str, Path, Mapping]] = []
    for path in sorted(Path(results_dir).glob("*/run.json")):
        try:
            run = read_json(path)
        except Exception:  # битый чужой артефакт не мешает поиску
            continue
        if not isinstance(run, Mapping):
            raise EvalDataError(f"run.json {path.name!r} is not an object")
        if run.get("chunker") != chunker:
            continue
        if not str(run.get("collection_name") or "").startswith("rag_eval_"):
            continue
        if "session_id" not in run:
            continue
        candidates.append((str(run.get("run_id") or path.parent.name), path, run))
    if not candidates:
        raise EvalConfigError(
            f"no index run for chunker {chunker!r} in {results_dir}; "
            "run `python -m eval index --chunker ...` first"
        )
    candidates.sort(key=lambda item: item[0])
    return candidates[-1]


def _run_retrieval(
    chunker: str,
    *,
    modes: str,
    limit: int | None,
    index_run: Path | None,
    labels: Path | None,
    manifest: Path | None,
    datasets: Path | None,
    out: Path | None,
) -> int:
    """Retrieval-прогон hybrid/dense-only по эталонам (E3-T3)."""
    from dataclasses import replace as dataclass_replace

    from eval.config import config_hash
    from eval.errors import EvalConfigError, EvalDataError
    from eval.harness.retrieval import (
        load_corpus_index,
        load_queries,
        run_retrieval,
    )
    from eval.io.jsonl import read_json
    from eval.runtime import set_offline_env
    from eval.store import build_eval_client
    from eval.store.stack import build_eval_stack
    from rag_parser.core.ports import RetrievalFilters

    set_offline_env()
    config = _index_config(manifest, datasets, out)
    if labels is not None:
        config = dataclass_replace(config, labels_path=Path(labels))
    mode_names = tuple(part.strip() for part in modes.split(",") if part.strip())
    digest = config_hash(config, chunker=chunker)

    if index_run is None:
        _, index_run_path, index_run_data = _find_index_run(
            config.paths.results, chunker
        )
    else:
        index_run_path = Path(index_run)
        if index_run_path.is_dir():
            index_run_path = index_run_path / "run.json"
        index_run_data = read_json(index_run_path)
        if not isinstance(index_run_data, Mapping):
            raise EvalDataError("index run.json must be an object")

    stored_digest = str(index_run_data.get("config_hash") or "")
    if stored_digest != digest:
        raise EvalConfigError(
            "index run config_hash does not match current ENV; "
            f"expected {digest}, run.json has {stored_digest!r}"
        )
    collection = str(index_run_data.get("collection_name") or "")
    if not collection:
        raise EvalDataError("index run.json is missing 'collection_name'")

    settings = _settings().model_copy(update={"RRF_K": int(config.rrf_k)})
    client = build_eval_client(settings)
    stack = build_eval_stack(
        settings, client=client, collection=collection, chunker=chunker
    )
    filters = RetrievalFilters.scoped(
        str(index_run_data["session_id"]),
        str(index_run_data["tenant_id"]),
        str(index_run_data["space_id"]),
    )
    queries = load_queries(config, limit=limit)
    corpus_index = load_corpus_index(config.paths.datasets / "chunks", chunker)
    result = run_retrieval(
        config,
        chunker=chunker,
        stack=stack,
        queries=queries,
        modes=mode_names,
        corpus_index=corpus_index,
        index_run=index_run_data,
        filters=filters,
        results_dir=config.paths.results,
        collection=collection,
        limit=limit,
    )

    parts: list[str] = []
    for mode in mode_names:
        overall = result.run["metrics"]["retrieval"][mode]["overall"]
        latency = result.run["latency"][mode]
        parts.append(
            f"{mode} recall@10={overall['recall@10']:.3f} "
            f"ndcg@10={overall['ndcg@10']:.3f} "
            f"mrr@10={overall['mrr@10']:.3f} "
            f"precision@10={overall['precision@10']:.3f} "
            f"p50={latency['total_p50_ms']:.1f}ms "
            f"p95={latency['total_p95_ms']:.1f}ms"
        )
    print(
        "eval run ok: "
        f"run_id={result.run_id} rows={result.run['per_query_rows']} "
        f"queries={result.run['queries_total']} "
        f"failed={result.run['queries_failed']} "
        + " | ".join(parts)
        + f" → {result.out_dir}"
    )
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI; возвращает код процесса (0/2/3)."""
    from rag_parser.core.errors import (
        ConfigurationError,
        VectorStoreUnavailableError,
    )

    args = _parser().parse_args(argv)
    command = args.command
    if command == "collection":
        command = f"collection {args.collection_command}"
    try:
        if args.command == "smoke":
            return _run_smoke(args.out)
        if args.command == "manifest":
            return _run_manifest(args.input, args.out)
        if args.command == "extract":
            return _run_extract(
                args.manifest,
                args.out,
                force=args.force,
                only=args.only,
                corpus=args.corpus,
                pdf_python=args.pdf_python,
            )
        if args.command == "chunk":
            return _run_chunk(
                args.manifest,
                args.out,
                force=args.force,
                chunkers=args.chunkers,
                embedding_max_tokens=args.embedding_max_tokens,
            )
        if args.command == "validate-labels":
            return _run_validate_labels(
                args.labels,
                args.manifest,
                args.extracted,
                args.chunks,
                args.out,
                permissive=args.permissive,
                audit=args.audit,
                profile=args.profile,
            )
        if args.command == "sample-audit":
            return _run_sample_audit(
                args.labels,
                args.out,
                seed=args.seed,
                fraction=args.fraction,
            )
        if args.command == "collection":
            if args.collection_command == "create":
                return _run_collection_create(args.chunker, args.dim)
            if args.collection_command == "verify":
                return _run_collection_verify(args.chunker)
            if args.collection_command == "delete":
                return _run_collection_delete(args.chunker, args.delete_all)
        if args.command == "index":
            return _run_index(
                args.chunker,
                rebuild=args.rebuild_index,
                cleanup=args.cleanup,
                manifest=args.manifest,
                datasets=args.datasets,
                out=args.out,
            )
        if args.command == "run":
            return _run_retrieval(
                args.chunker,
                modes=args.modes,
                limit=args.limit,
                index_run=args.index_run,
                labels=args.labels,
                manifest=args.manifest,
                datasets=args.datasets,
                out=args.out,
            )
    except VectorStoreUnavailableError as exc:
        print(f"eval {command} unavailable: {exc}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    except ConfigurationError as exc:
        print(f"eval {command} config error: {exc}", file=sys.stderr)
        return EXIT_FAILURE
    except Exception as exc:  # граница CLI: любой сбой прогона → код 2
        print(
            f"eval {command} failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return EXIT_FAILURE
    return EXIT_FAILURE  # pragma: no cover - argparse гарантирует команду


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
