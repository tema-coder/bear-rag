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
    python -m eval.cli audit-report --run-id <run_id> [--write-audit] [--publish]
    python -m eval.cli collection create --chunker recursive
    python -m eval.cli collection verify --chunker recursive
    python -m eval.cli collection delete --chunker recursive | --all
    python -m eval.cli index --chunker recursive [--rebuild-index] [--cleanup]
    python -m eval.cli run --chunker recursive [--modes hybrid,dense_only] [--limit N] \\
        [--compare-run <run_id>] [--cleanup]
    python -m eval.cli parent-eval --run-id <run_id>
    python -m eval.cli cutoff-metrics --run-id <run_id>[,<run_id>] [--top-k 20]
    python -m eval.cli rerank-metrics --run-id <run_id> [--top-k 10,5,3]
    python -m eval.cli report --run-id <run_id>
    python -m eval.cli report --milco [--publish]
    python -m eval.cli rubq subset [--raw DIR] [--out DIR] [--seed 42] \\
        [--queries 200] [--passages 5000] [--split dev|test]
    python -m eval.cli rubq check [--dir DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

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


def _default_results_dir() -> Path:
    """Каталог результатов по умолчанию: ``eval/results``."""
    from eval.config import EVAL_ROOT

    return EVAL_ROOT / "results"


def _default_rubq_raw_dir() -> Path:
    """Raw-файлы RuBQ 2.0 по умолчанию: ``eval/datasets/rubq2/raw``."""
    from eval.config import EVAL_ROOT

    return EVAL_ROOT / "datasets" / "rubq2" / "raw"


def _default_rubq_dir() -> Path:
    """Артефакты подвыборки RuBQ 2.0: ``eval/datasets/rubq2``."""
    from eval.config import EVAL_ROOT

    return EVAL_ROOT / "datasets" / "rubq2"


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

    audit_report = subparsers.add_parser(
        "audit-report",
        help="сводка аудита эталонов REQ-26: agreement, reliable, labels.audit",
    )
    audit_report.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="labels.jsonl (default: eval/datasets/local/labels.jsonl)",
    )
    audit_report.add_argument(
        "--audit",
        type=Path,
        default=None,
        help="labels_audit.jsonl (default: eval/datasets/local/labels_audit.jsonl)",
    )
    audit_report.add_argument(
        "--run-id",
        default=None,
        help="run_id, в run.json которого записать labels.audit.* "
        "и перерендерить report.md",
    )
    audit_report.add_argument(
        "--results",
        type=Path,
        default=None,
        help="каталог результатов (default: eval/results)",
    )
    audit_report.add_argument(
        "--datasets",
        type=Path,
        default=None,
        help="каталог артефактов (default: eval/datasets/local)",
    )
    audit_report.add_argument(
        "--seed",
        type=int,
        default=42,
        help="seed выборки аудита (default: 42)",
    )
    audit_report.add_argument(
        "--write-audit",
        action="store_true",
        help="дописать поля версионирования в labels_audit.jsonl "
        "(вердикты не меняются)",
    )
    audit_report.add_argument(
        "--publish",
        action="store_true",
        help="опубликовать перерендеренный отчёт в docs/eval/",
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
    run.add_argument(
        "--compare-run",
        default=None,
        metavar="RUN_ID_OR_PATH",
        help="run_id/путь run.json предыдущего прогона для reproducibility "
        "(AC-10); без флага поле не пишется",
    )
    run.add_argument(
        "--cleanup",
        action="store_true",
        help="удалить только каноничную rag_eval_<64 hex> после записи run.json "
        "(rag_dev и неканоничные имена не трогаются)",
    )

    hnsw_ef = subparsers.add_parser(
        "hnsw-ef",
        help="абляция hnsw_ef 64/128 + baseline прямыми query_points "
        "(не прод-путь, REQ-22)",
    )
    hnsw_ef.add_argument(
        "--ef",
        default="64,128",
        metavar="LIST",
        help="значения hnsw_ef через запятую; baseline (server default) "
        "добавляется всегда (default: 64,128)",
    )
    hnsw_ef.add_argument(
        "--limit",
        type=int,
        default=None,
        help="взять первые N вопросов (smoke/отладка)",
    )
    hnsw_ef.add_argument(
        "--chunker",
        default="recursive",
        choices=CHUNKERS,
        help="конфиг чанкинга проиндексированной коллекции (default: recursive)",
    )
    hnsw_ef.add_argument(
        "--index-run",
        type=Path,
        default=None,
        help="каталог (или run.json) прогона индексации "
        "(default: последний для чанкера)",
    )
    hnsw_ef.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="labels.jsonl (default: eval/datasets/local/labels.jsonl)",
    )
    hnsw_ef.add_argument(
        "--datasets",
        type=Path,
        default=None,
        help="каталог chunks/ (default: eval/datasets/local)",
    )
    hnsw_ef.add_argument(
        "--out",
        type=Path,
        default=None,
        help="каталог результатов eval/results (default: eval/results)",
    )

    semantic = subparsers.add_parser(
        "semantic",
        help="semantic-абляция на 5 документах: чанкинг + индексация + метрики "
        "(REQ-20, не прод-путь)",
    )
    semantic.add_argument(
        "--limit",
        type=int,
        default=5,
        help="сколько документов взять в абляцию (default: 5)",
    )
    semantic.add_argument(
        "--seed",
        type=int,
        default=42,
        help="seed детерминированного выбора документов (default: 42)",
    )
    semantic.add_argument(
        "--modes",
        default="hybrid,dense_only",
        metavar="LIST",
        help="режимы retrieval через запятую (default: hybrid,dense_only)",
    )
    semantic.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="manifest.json (default: eval/datasets/local/manifest.json)",
    )
    semantic.add_argument(
        "--datasets",
        type=Path,
        default=None,
        help="каталог extracted/, chunks/ (default: eval/datasets/local)",
    )
    semantic.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="labels.jsonl (default: <datasets>/labels.jsonl)",
    )
    semantic.add_argument(
        "--out",
        type=Path,
        default=None,
        help="каталог результатов eval/results (default: eval/results)",
    )
    semantic.add_argument(
        "--rebuild",
        action="store_true",
        help="удалить semantic-коллекцию и проиндексировать заново",
    )
    semantic.add_argument(
        "--force-chunk",
        action="store_true",
        help="пересчитать semantic-артефакты, даже если параметры совпадают",
    )

    rerank = subparsers.add_parser(
        "rerank",
        help="реранк 20/30/50: 9 точек, бюджет-гард, p50/p95 (REQ-10, AC-6)",
    )
    rerank.add_argument(
        "--candidates",
        default="20,30,50",
        metavar="LIST",
        help="кандидаты реранка через запятую (default: 20,30,50)",
    )
    rerank.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="повторов на точку (default: 3)",
    )
    rerank.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="прогревочных запросов вне статистики (default: 3)",
    )
    rerank.add_argument(
        "--limit-questions",
        type=int,
        default=20,
        help="сколько стратифицированных вопросов взять (default: 20)",
    )
    rerank.add_argument(
        "--seed",
        type=int,
        default=None,
        help="seed стратификации (default: EvalConfig.seed = 42)",
    )
    rerank.add_argument(
        "--chunker",
        default="recursive",
        choices=CHUNKERS,
        help="конфиг чанкинга проиндексированной коллекции (default: recursive)",
    )
    rerank.add_argument(
        "--index-run",
        type=Path,
        default=None,
        help="каталог (или run.json) прогона индексации "
        "(default: последний для чанкера)",
    )
    rerank.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="labels.jsonl (default: eval/datasets/local/labels.jsonl)",
    )
    rerank.add_argument(
        "--datasets",
        type=Path,
        default=None,
        help="каталог chunks/ (default: eval/datasets/local)",
    )
    rerank.add_argument(
        "--out",
        type=Path,
        default=None,
        help="каталог результатов eval/results (default: eval/results)",
    )

    parent_eval = subparsers.add_parser(
        "parent-eval",
        help="parent-метрики слоя 3 из готовых артефактов E3 (без поиска)",
    )
    parent_eval.add_argument(
        "--run-id",
        required=True,
        help="идентификатор прогона в eval/results/<run_id>",
    )
    parent_eval.add_argument(
        "--results",
        type=Path,
        default=None,
        help="каталог результатов (default: eval/results)",
    )
    parent_eval.add_argument(
        "--datasets",
        type=Path,
        default=None,
        help="каталог chunks/ и failures.jsonl (default: eval/datasets/local)",
    )
    parent_eval.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="labels.jsonl (default: <datasets>/labels.jsonl)",
    )

    cutoff_metrics = subparsers.add_parser(
        "cutoff-metrics",
        help="retrieval/parent-метрики @k из готовых артефактов (без поиска)",
    )
    cutoff_metrics.add_argument(
        "--run-id",
        required=True,
        help="идентификатор прогона (или несколько через запятую)",
    )
    cutoff_metrics.add_argument(
        "--top-k",
        default="20",
        metavar="LIST",
        help="срезы retrieval через запятую (default: 20)",
    )
    cutoff_metrics.add_argument(
        "--results",
        type=Path,
        default=None,
        help="каталог результатов (default: eval/results)",
    )
    cutoff_metrics.add_argument(
        "--datasets",
        type=Path,
        default=None,
        help="каталог chunks/ (default: eval/datasets/local)",
    )

    rerank_metrics = subparsers.add_parser(
        "rerank-metrics",
        help="nDCG/Recall/MRR/Precision реранкера при срезах 10/5/3 "
        "(из rerank.json, без перезапуска)",
    )
    rerank_metrics.add_argument(
        "--run-id",
        required=True,
        help="идентификатор прогона с rerank.json в eval/results/<run_id>",
    )
    rerank_metrics.add_argument(
        "--top-k",
        default="10,5,3",
        metavar="LIST",
        help="срезы выдачи через запятую (default: 10,5,3)",
    )
    rerank_metrics.add_argument(
        "--results",
        type=Path,
        default=None,
        help="каталог результатов (default: eval/results)",
    )
    rerank_metrics.add_argument(
        "--datasets",
        type=Path,
        default=None,
        help="каталог chunks/ (default: eval/datasets/local)",
    )

    report = subparsers.add_parser(
        "report",
        help="Markdown-отчёт из готовых артефактов прогона (без поиска)",
    )
    report.add_argument(
        "--run-id",
        default=None,
        help="идентификатор прогона в eval/results/<run_id> "
        "(обязателен без --milco)",
    )
    report.add_argument(
        "--results",
        type=Path,
        default=None,
        help="каталог результатов (default: eval/results)",
    )
    report.add_argument(
        "--datasets",
        type=Path,
        default=None,
        help="каталог артефактов E2 для «Слоя 1» "
        "(default: eval/datasets/local)",
    )
    report.add_argument(
        "--publish",
        action="store_true",
        help="опубликовать полный E4-отчёт в docs/eval/<date>-<run_id>.md",
    )
    report.add_argument(
        "--milco",
        action="store_true",
        help="сводный MILCO-отчёт E7 из артефактов T2–T5 "
        "(публикация: docs/eval/<date>-milco.md)",
    )

    rubq = subparsers.add_parser(
        "rubq",
        help="RuBQ 2.0: детерминированная подвыборка 200/5000 (research-08)",
    )
    rubq_sub = rubq.add_subparsers(dest="rubq_command", required=True)

    rubq_subset = rubq_sub.add_parser(
        "subset",
        help="собрать passages/queries/qrels/subset_meta из локальных raw-файлов",
    )
    rubq_subset.add_argument(
        "--raw",
        type=Path,
        default=None,
        help="каталог raw RuBQ 2.0 (default: eval/datasets/rubq2/raw)",
    )
    rubq_subset.add_argument(
        "--out",
        type=Path,
        default=None,
        help="каталог артефактов (default: eval/datasets/rubq2)",
    )
    rubq_subset.add_argument(
        "--seed", type=int, default=42, help="seed хеш-порядка (default: 42)"
    )
    rubq_subset.add_argument(
        "--queries", type=int, default=200, help="целевое число запросов (default: 200)"
    )
    rubq_subset.add_argument(
        "--passages",
        type=int,
        default=5000,
        help="целевое число параграфов (default: 5000)",
    )
    rubq_subset.add_argument(
        "--split",
        choices=("dev", "test"),
        default="dev",
        help="split вопросов (default: dev; test — held-out)",
    )

    rubq_check = rubq_sub.add_parser(
        "check",
        help="пересчитать files_sha256/subset_sha256 и проверить инварианты",
    )
    rubq_check.add_argument(
        "--dir",
        type=Path,
        default=None,
        help="каталог артефактов (default: eval/datasets/rubq2)",
    )

    rubq_run = rubq_sub.add_parser(
        "run",
        help="cold/warm индексация подвыборки + retrieval + метрики (E4-T2)",
    )
    rubq_run.add_argument(
        "--rebuild",
        action="store_true",
        help="удалить RuBQ-коллекцию и проиндексировать заново",
    )
    rubq_run.add_argument(
        "--cleanup",
        action="store_true",
        help="удалить только эту RuBQ-коллекцию после записи run.json "
        "(rag_eval_<64 hex> E3 и rag_dev не трогаются)",
    )
    rubq_run.add_argument(
        "--dir",
        type=Path,
        default=None,
        help="каталог артефактов подвыборки (default: eval/datasets/rubq2)",
    )
    rubq_run.add_argument(
        "--out",
        type=Path,
        default=None,
        help="каталог результатов eval/results (default: eval/results)",
    )

    rubq_sparse = rubq_sub.add_parser(
        "sparse-only",
        help="sparse-only выдача по RuBQ-коллекции (not_prod_path, E7-T4)",
    )
    rubq_sparse.add_argument(
        "--collection",
        required=True,
        help="RuBQ-коллекция rag_eval_rubq_<c8>_<s8> (read-only)",
    )
    rubq_sparse.add_argument(
        "--dir",
        type=Path,
        default=None,
        help="каталог артефактов подвыборки (default: eval/datasets/rubq2)",
    )
    rubq_sparse.add_argument(
        "--out",
        type=Path,
        default=None,
        help="каталог результатов eval/results (default: eval/results)",
    )
    rubq_sparse.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="глубина выдачи (default: 50, как у hybrid baseline)",
    )

    milco = subparsers.add_parser(
        "milco",
        help="MILCO: offline preflight 300m/650m (E7-T1)",
    )
    milco_sub = milco.add_subparsers(dest="milco_command", required=True)
    milco_preflight = milco_sub.add_parser(
        "preflight",
        help="структура+sha256, загрузка, sanity, детерминизм, latency 100 пассажей",
    )
    milco_preflight.add_argument(
        "--model",
        default="all",
        choices=("300m", "650m", "all"),
        help="какая модель: 300m, 650m или обе (default: all)",
    )
    milco_preflight.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="устройство загрузки (default: auto: cuda, если доступна)",
    )
    milco_preflight.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="предел токенов при замерах (default: 512)",
    )
    milco_preflight.add_argument(
        "--passages",
        type=int,
        default=100,
        help="число пассажей для p50/p95 (default: 100)",
    )
    milco_preflight.add_argument(
        "--datasets",
        type=Path,
        default=None,
        help="каталог chunks/ (default: eval/datasets/local/chunks)",
    )
    milco_preflight.add_argument(
        "--out",
        type=Path,
        default=None,
        help="каталог отчётов (default: eval/results)",
    )

    sparse_only = subparsers.add_parser(
        "sparse-only",
        help="абляция только по sparse-вектору прямыми query_points "
        "(не прод-путь, E7-T1)",
    )
    sparse_only.add_argument(
        "--model",
        required=True,
        help="MILCO: 300m, 650m, milco_650m или omai-research/milco-*",
    )
    sparse_only.add_argument(
        "--chunker",
        default="recursive",
        choices=CHUNKERS,
        help="конфиг чанкинга проиндексированной коллекции (default: recursive)",
    )
    sparse_only.add_argument(
        "--design",
        default=None,
        metavar="COLLECTION",
        help="явное имя rag_eval_* коллекции (default: из index run)",
    )
    sparse_only.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="устройство MILCO-энкодера (default: auto)",
    )
    sparse_only.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="глубина sparse-выдачи (default: 20)",
    )
    sparse_only.add_argument(
        "--limit",
        type=int,
        default=None,
        help="взять первые N вопросов (smoke/отладка)",
    )
    sparse_only.add_argument(
        "--index-run",
        type=Path,
        default=None,
        help="каталог (или run.json) прогона индексации "
        "(default: последний для чанкера)",
    )
    sparse_only.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="labels.jsonl (default: eval/datasets/local/labels.jsonl)",
    )
    sparse_only.add_argument(
        "--datasets",
        type=Path,
        default=None,
        help="каталог chunks/ (default: eval/datasets/local)",
    )
    sparse_only.add_argument(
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
    """Детерминированная выборка 10% и шаблон ``labels_audit.jsonl`` (REQ-26).

    Строки версионируются: ``audit_version``/``sample_seed``/``source_sha256``
    (sha256 ``labels.jsonl``). Вердикты существующих строк сохраняются.
    """
    from eval.datasets.audit import (
        audit_source_sha256,
        sample_audit,
        write_audit_template,
    )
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
    digest = audit_source_sha256(labels_target)
    written = write_audit_template(
        audit_target, sample, seed=seed, source_sha256=digest
    )
    print(
        "eval sample-audit ok: "
        f"sampled={len(sample)} of {len(labels)} seed={seed} "
        f"rows={written} versioned=true → {audit_target}"
    )
    return EXIT_OK


def _run_audit_report(
    labels_path: Path | None,
    audit_path: Path | None,
    *,
    run_id: str | None,
    results: Path | None,
    datasets: Path | None,
    seed: int,
    write_audit: bool,
    publish: bool,
) -> int:
    """Сводка аудита REQ-26 и (опционально) запись ``labels.audit.*`` в run.

    Выборка сверяется с детерминированными 10% (seed=42); неполная/чужая
    выборка — ``EvalDataError`` (код 2). При ``--run-id`` обновляется только
    секция ``labels.audit`` и перерендерится ``report.md``: retrieval-метрики
    не пересчитываются и не меняются.
    """
    from eval.datasets.audit import (
        AUDIT_VERSION,
        audit_source_sha256,
        audit_summary,
        load_audit,
        write_versioned_audit,
    )
    from eval.datasets.labels import LABELS_FILE, load_labels
    from eval.io.jsonl import read_json, write_json

    datasets_dir = (
        Path(datasets) if datasets is not None else _default_datasets_dir()
    )
    results_dir = (
        Path(results) if results is not None else _default_results_dir()
    )
    labels_target = (
        Path(labels_path) if labels_path is not None else datasets_dir / LABELS_FILE
    )
    audit_target = (
        Path(audit_path)
        if audit_path is not None
        else datasets_dir / "labels_audit.jsonl"
    )

    labels = load_labels(labels_target)
    digest = audit_source_sha256(labels_target)
    audit_rows = load_audit(audit_target)
    if write_audit and audit_rows:
        write_versioned_audit(
            audit_target, audit_rows, source_sha256=digest, seed=seed
        )
        audit_rows = load_audit(audit_target)

    summary = audit_summary(labels, audit_rows, seed=seed)
    unreliable = not summary["reliable"]
    print(
        "eval audit-report ok: "
        f"sampled={summary['sampled']} agreed={summary['agreed']} "
        f"disagreed={summary['disagreed']} "
        f"agreement={summary['agreement']:.3f} seed={summary['sample_seed']} "
        f"reliable={summary['reliable']} labels_unreliable={unreliable} "
        f"source_sha256={digest} → {audit_target}"
    )

    if run_id is None:
        return EXIT_OK

    run_dir = results_dir / run_id
    run = read_json(run_dir / "run.json")
    if not isinstance(run, Mapping):
        raise ValueError("run.json must be an object")
    labels_section = run.get("labels")
    updated = {
        **run,
        "labels": {
            **(dict(labels_section) if isinstance(labels_section, Mapping) else {}),
            "audit": {
                **summary,
                "audit_version": AUDIT_VERSION,
                "source_sha256": digest,
                "labels_unreliable": unreliable,
            },
        },
        "labels_unreliable": unreliable,
    }
    write_json(run_dir / "run.json", updated)
    print(f"eval audit-report: labels.audit → {run_dir / 'run.json'}")
    return _run_report(
        run_id,
        results=results_dir,
        datasets=datasets_dir,
        publish=publish,
    )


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
        except EvalDataError:  # битый чужой артефакт не мешает поиску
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
    compare_run: str | None = None,
    cleanup: bool = False,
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

    previous_run: Mapping[str, Any] | None = None
    if compare_run:
        candidate = Path(compare_run)
        if candidate.is_dir():
            candidate = candidate / "run.json"
        if not candidate.is_file():
            candidate = config.paths.results / compare_run / "run.json"
        previous_run = read_json(candidate)
        if not isinstance(previous_run, Mapping):
            raise EvalDataError("compare run.json must be an object")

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
        client=client,
        cleanup=cleanup,
        previous_run=previous_run,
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
    isolation = result.run.get("isolation") or {}
    if isinstance(isolation, Mapping) and isolation:
        print(
            "eval run isolation: "
            f"rag_dev={isolation.get('rag_dev_points_before')}"
            f"→{isolation.get('rag_dev_points_after')} "
            f"collection={isolation.get('collection_points_before')}"
            f"→{isolation.get('collection_points_after')} "
            f"other_unchanged={isolation.get('other_collections_unchanged')}"
        )
    reproducibility = result.run.get("reproducibility") or {}
    if isinstance(reproducibility, Mapping) and reproducibility:
        print(
            "eval run reproducibility: "
            f"drift_pp={reproducibility.get('metric_drift_pp')} "
            f"stub_bitwise_equal={reproducibility.get('stub_bitwise_equal')} "
            f"within_tolerance={reproducibility.get('within_tolerance')}"
        )
    cleanup_post = result.run.get("cleanup_post_check") or {}
    if isinstance(cleanup_post, Mapping) and cleanup_post:
        print(
            "eval run cleanup: "
            f"deleted={cleanup_post.get('deleted')} "
            f"collection_exists_after="
            f"{cleanup_post.get('collection_exists_after')} "
            f"rag_dev_after="
            f"{cleanup_post.get('rag_dev_points_after_cleanup')}"
        )
    return EXIT_OK


def _run_hnsw_ef(
    efs: str,
    *,
    limit: int | None,
    chunker: str,
    index_run: Path | None,
    labels: Path | None,
    datasets: Path | None,
    out: Path | None,
) -> int:
    """Абляция ``hnsw_ef`` 64/128 + baseline вне прод-пути (REQ-22, TECH-8).

    Поиск идёт **прямыми** ``query_points`` с ``SearchParams(hnsw_ef=...)``;
    ``SearchService`` не участвует. Коллекция E3 не меняется: только чтение.
    """
    from dataclasses import replace as dataclass_replace

    from eval.errors import EvalDataError
    from eval.harness.hnsw_ablation import run_hnsw_ablation
    from eval.harness.retrieval import load_corpus_index, load_queries
    from eval.io.jsonl import read_json
    from eval.runtime import set_offline_env
    from eval.store import build_eval_client
    from eval.store.stack import build_eval_stack
    from rag_parser.core.ports import RetrievalFilters

    set_offline_env()
    config = _index_config(None, datasets, out)
    if labels is not None:
        config = dataclass_replace(config, labels_path=Path(labels))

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
    collection = str(index_run_data.get("collection_name") or "")
    if not collection:
        raise EvalDataError("index run.json is missing 'collection_name'")

    values: list[int] = []
    for part in str(efs).split(","):
        item = part.strip()
        if item:
            values.append(int(item))

    settings = _settings()
    client = build_eval_client(settings)
    try:
        stack = build_eval_stack(
            settings, client=client, collection=collection, chunker=chunker
        )
        filters = RetrievalFilters.scoped(
            str(index_run_data["session_id"]),
            str(index_run_data["tenant_id"]),
            str(index_run_data["space_id"]),
        )
        queries = load_queries(config, limit=limit)
        corpus_index = load_corpus_index(
            config.paths.datasets / "chunks", chunker
        )
        result = run_hnsw_ablation(
            config,
            stack=stack,
            client=client,
            queries=queries,
            corpus_index=corpus_index,
            index_run=index_run_data,
            filters=filters,
            results_dir=config.paths.results,
            collection=collection,
            efs=values,
        )
    finally:
        client.close()

    parts: list[str] = []
    for variant in result.variants:
        parts.append(
            f"{variant['label']} recall@10={variant['recall_10']:.3f} "
            f"recall@20={variant['recall_20']:.3f} "
            f"p95={variant['p95_search_ms']:.1f}ms"
        )
    print(
        "eval hnsw-ef ok: "
        f"run_id={result.run_id} not_prod_path=true "
        f"queries={result.run['queries_total']} "
        + " | ".join(parts)
        + f" → {result.out_dir}"
    )
    return EXIT_OK


def _run_milco_preflight(
    model: str,
    *,
    device: str,
    max_length: int,
    passages: int,
    datasets: Path | None,
    out: Path | None,
) -> int:
    """Preflight MILCO: одна модель или обе (каждая — в своём процессе)."""
    from eval.harness.milco_preflight import merge_preflight, run_preflight

    results_dir = Path(out) if out is not None else _default_results_dir()
    aliases = ("300m", "650m") if model == "all" else (model,)
    if model == "all":
        import subprocess

        repo_root = Path(__file__).resolve().parents[1]
        for alias in aliases:
            command = [
                sys.executable,
                "-m",
                "eval",
                "milco",
                "preflight",
                "--model",
                alias,
                "--device",
                device,
                "--max-length",
                str(max_length),
                "--passages",
                str(passages),
                "--out",
                str(results_dir),
            ]
            if datasets is not None:
                command.extend(["--datasets", str(datasets)])
            subprocess.run(
                command, cwd=str(repo_root), check=False, env=dict(os.environ)
            )
        reports: list[Mapping] = []
        for alias in aliases:
            path = results_dir / f"milco_preflight_{alias}.json"
            try:
                reports.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                reports.append(
                    {
                        "model_alias": alias,
                        "status": "unavailable",
                        "error": "preflight report is missing",
                    }
                )
        payload = merge_preflight(reports, out_path=results_dir / "milco_preflight.json")
        for alias, report in payload["models"].items():
            if report.get("status") == "ok":
                print(
                    f"milco preflight {alias}: ok device={report.get('device')} "
                    f"p50={report.get('latency', {}).get('p50_ms')}ms "
                    f"p95={report.get('latency', {}).get('p95_ms')}ms "
                    f"terms={report.get('terms', {}).get('mean_nonzero_terms')} "
                    f"rss={report.get('peak_rss_mb')}MB vram={report.get('peak_vram_mb')}MB"
                )
            else:
                print(
                    f"milco preflight {alias}: {report.get('status')} "
                    f"({report.get('error_type')})"
                )
        print(f"→ {results_dir / 'milco_preflight.json'}")
        return EXIT_OK

    alias = aliases[0]
    report = run_preflight(
        alias,
        out_dir=results_dir,
        device=device,
        max_length=max_length,
        passages=passages,
        datasets_dir=datasets,
    )
    if report.get("status") != "ok":
        print(
            f"milco preflight {alias}: {report.get('status')}: "
            f"{report.get('error')}"
        )
        return EXIT_FAILURE
    print(
        f"milco preflight {alias}: ok device={report.get('device')} "
        f"load={report.get('load_seconds')}s "
        f"p50={report.get('latency', {}).get('p50_ms')}ms "
        f"p95={report.get('latency', {}).get('p95_ms')}ms "
        f"terms={report.get('terms', {}).get('mean_nonzero_terms')} "
        f"rss={report.get('peak_rss_mb')}MB vram={report.get('peak_vram_mb')}MB "
        f"→ {results_dir / ('milco_preflight_' + alias + '.json')}"
    )
    return EXIT_OK


def _run_sparse_only(
    model: str,
    *,
    chunker: str,
    design: str | None,
    device: str,
    top_k: int,
    limit: int | None,
    index_run: Path | None,
    labels: Path | None,
    datasets: Path | None,
    out: Path | None,
) -> int:
    """Sparse-only абляция прямыми ``query_points`` (``not_prod_path=true``)."""
    from dataclasses import replace as dataclass_replace

    from eval.errors import EvalDataError
    from eval.harness.retrieval import load_corpus_index, load_queries
    from eval.harness.sparse_only import run_sparse_only
    from eval.io.jsonl import read_json
    from eval.runtime import set_offline_env
    from eval.sparse_milco import resolve_milco_model
    from eval.store import build_eval_client
    from eval.store.stack import build_eval_stack
    from rag_parser.core.ports import RetrievalFilters

    set_offline_env()
    os.environ["MILCO_DEVICE"] = device
    config = _index_config(None, datasets, out)
    if labels is not None:
        config = dataclass_replace(config, labels_path=Path(labels))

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
    collection = str(
        design or index_run_data.get("collection_name") or ""
    )
    if not collection:
        raise EvalDataError("index run.json is missing 'collection_name'")

    settings = _settings()
    local_settings = settings.model_copy(
        update={"SPARSE_MODEL_NAME": resolve_milco_model(model)}
    )
    client = build_eval_client(settings)
    try:
        stack = build_eval_stack(
            local_settings,
            client=client,
            collection=collection,
            chunker=chunker,
        )
        filters = RetrievalFilters.scoped(
            str(index_run_data["session_id"]),
            str(index_run_data["tenant_id"]),
            str(index_run_data["space_id"]),
        )
        queries = load_queries(config, limit=limit)
        corpus_index = load_corpus_index(
            config.paths.datasets / "chunks", chunker
        )
        result = run_sparse_only(
            config,
            stack=stack,
            client=client,
            queries=queries,
            corpus_index=corpus_index,
            index_run=index_run_data,
            filters=filters,
            results_dir=config.paths.results,
            collection=collection,
            top_k=top_k,
        )
    finally:
        client.close()

    metrics = result.run.get("metrics", {})
    print(
        "eval sparse-only ok: "
        f"run_id={result.run_id} not_prod_path=true "
        f"model={result.run.get('sparse_model')} "
        f"queries={result.run.get('queries_total')} "
        f"R@10={metrics.get('recall@10', 0):.3f} "
        f"R@20={metrics.get('recall@20', 0):.3f} "
        f"nDCG@10={metrics.get('ndcg@10', 0):.3f} "
        f"parent@10={metrics.get('parent_recall@10', 0):.3f} "
        f"p95_total={result.run.get('latency', {}).get('p95_total_ms')}ms "
        f"→ {result.out_dir}"
    )
    return EXIT_OK


def _run_semantic(
    *,
    limit: int,
    seed: int,
    modes: str,
    manifest: Path | None,
    datasets: Path | None,
    labels: Path | None,
    out: Path | None,
    rebuild: bool,
    force_chunk: bool,
) -> int:
    """Semantic-абляция вне прод-пути: 5 документов, отдельная коллекция.

    Коллекция считается по ``config_hash(chunker="semantic")`` и не совпадает
    с recursive/token. Тексты документов не печатаются: в stdout только
    счётчики, метрики Recall@10/nDCG@10/MRR@10 и путь к артефактам.
    """
    from dataclasses import replace as dataclass_replace

    from eval.harness.semantic import run_semantic_ablation
    from eval.runtime import set_offline_env
    from eval.store import build_eval_client
    from rag_parser.infrastructure.embeddings.qwen3.factory import (
        build_embedding_provider,
    )

    set_offline_env()
    config = _index_config(manifest, datasets, out)
    if labels is not None:
        config = dataclass_replace(config, labels_path=Path(labels))
    mode_names = tuple(part.strip() for part in modes.split(",") if part.strip())
    settings = _settings()
    client = build_eval_client(settings)
    try:
        provider = build_embedding_provider()
        result = run_semantic_ablation(
            config,
            settings=settings,
            client=client,
            provider=provider,
            limit=limit,
            seed=seed,
            modes=mode_names,
            rebuild=rebuild,
            force_chunk=force_chunk,
        )
    finally:
        client.close()

    parts: list[str] = []
    retrieval = result.run.get("metrics", {}).get("retrieval", {})
    for mode in mode_names:
        overall = (retrieval.get(mode) or {}).get("overall") or {}
        parts.append(
            f"{mode} recall@10={overall.get('recall@10', 0.0):.3f} "
            f"ndcg@10={overall.get('ndcg@10', 0.0):.3f} "
            f"mrr@10={overall.get('mrr@10', 0.0):.3f}"
        )
    print(
        "eval semantic ok: "
        f"run_id={result.run_id} "
        f"documents={result.run['documents_total']} "
        f"chunks={result.run['chunks_total']} "
        f"chunking_duration_s={result.run['chunking_duration_s']} "
        f"collection={result.run['collection_name']} "
        + " | ".join(parts)
        + f" → {result.out_dir}"
    )
    return EXIT_OK


def _parse_candidates(values: str) -> tuple[int, ...]:
    """``--candidates 20,30,50`` → кортеж положительных int без дублей."""
    result: list[int] = []
    for part in str(values).split(","):
        item = part.strip()
        if not item:
            continue
        value = int(item)
        if value <= 0:
            raise ValueError(f"candidate must be positive; got {value}")
        if value not in result:
            result.append(value)
    if not result:
        raise ValueError("--candidates must contain at least one value")
    return tuple(result)


def _run_rerank(
    *,
    candidates: str,
    repeats: int,
    warmup: int,
    limit_questions: int,
    seed: int | None,
    chunker: str,
    index_run: Path | None,
    labels: Path | None,
    datasets: Path | None,
    out: Path | None,
) -> int:
    """Реранк 20/30/50 через ``SearchService`` (E4-T3, REQ-10, AC-6).

    Своего цикла реранка нет: каждый вызов — ``SearchService.search`` с
    ``use_rerank=True`` и ``rerank_candidates=c``. Коллекция E3 только
    читается; тексты документов не печатаются.
    """
    from dataclasses import replace as dataclass_replace

    from eval.errors import EvalDataError
    from eval.harness.rerank import run_rerank_matrix, select_rerank_questions
    from eval.harness.retrieval import load_corpus_index, load_queries
    from eval.io.jsonl import read_json
    from eval.runtime import set_offline_env
    from eval.store import build_eval_client
    from eval.store.stack import build_eval_reranker, build_eval_stack
    from rag_parser.core.ports import RetrievalFilters

    set_offline_env()
    config = _index_config(None, datasets, out)
    if labels is not None:
        config = dataclass_replace(config, labels_path=Path(labels))
    if seed is not None:
        config = dataclass_replace(config, seed=int(seed))
    candidate_values = _parse_candidates(candidates)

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
    collection = str(index_run_data.get("collection_name") or "")
    if not collection:
        raise EvalDataError("index run.json is missing 'collection_name'")

    settings = _settings()
    client = build_eval_client(settings)
    try:
        reranker = build_eval_reranker(settings)
        stack = build_eval_stack(
            settings,
            client=client,
            collection=collection,
            chunker=chunker,
            reranker=reranker,
        )
        filters = RetrievalFilters.scoped(
            str(index_run_data["session_id"]),
            str(index_run_data["tenant_id"]),
            str(index_run_data["space_id"]),
        )
        queries = load_queries(config)
        selected_ids = set(
            select_rerank_questions(
                queries, n=int(limit_questions), seed=int(config.seed)
            )
        )
        selected = tuple(
            query for query in queries if query.question_id in selected_ids
        )
        corpus_index = load_corpus_index(
            config.paths.datasets / "chunks", chunker
        )
        result = run_rerank_matrix(
            stack,
            selected,
            filters=filters,
            config=config,
            corpus_index=corpus_index,
            index_run=index_run_data,
            results_dir=config.paths.results,
            candidates=candidate_values,
            repeats=int(repeats),
            warmup=int(warmup),
            reranker=reranker,
        )
    finally:
        client.close()

    guard = result.run.get("budget_guard") or {}
    by_candidate = result.run.get("by_candidate") or []
    parts: list[str] = []
    for row in by_candidate:
        parts.append(
            f"c={row['candidate']} ndcg@10={row['ndcg_10']:.3f} "
            f"recall@10={row['recall_10']:.3f} "
            f"rerank_p50={row['rerank_p50_ms']:.0f}ms "
            f"rerank_p95={row['rerank_p95_ms']:.0f}ms"
        )
    print(
        "eval rerank ok: "
        f"run_id={result.run_id} questions={len(selected)} "
        f"repeats={result.run.get('repeats_used')} "
        f"budget_guard={guard.get('triggered')} "
        + " | ".join(parts)
        + f" → {result.out_dir}"
    )
    return EXIT_OK


def _run_parent_eval(
    run_id: str,
    *,
    results: Path | None,
    datasets: Path | None,
    labels: Path | None,
) -> int:
    """Дополняет ``run.json`` parent-метриками из готовых артефактов (E3-T4).

    Поиск не выполняется: читаются ``per_query.jsonl`` прогона E3-T3,
    ``chunks/*.json`` E2 и ``labels.jsonl``. ``per_query.jsonl`` не
    перезаписывается; обновляется только ``run.json``. Пропавший документ
    даёт ``failed=1`` стадии ``report`` и не роняет команду (AC-11, REQ-16).
    """
    from eval.datasets.labels import load_labels
    from eval.harness.failures import (
        append_failures,
        count_by_stage,
        failure_row,
        read_failures,
    )
    from eval.harness.parents import (
        ParentIndex,
        evaluate_parents,
        parent_metrics_payload,
    )
    from eval.io.jsonl import read_json, read_jsonl, write_json

    results_dir = Path(results) if results is not None else _default_results_dir()
    datasets_dir = (
        Path(datasets) if datasets is not None else _default_datasets_dir()
    )
    run_dir = results_dir / run_id
    run = read_json(run_dir / "run.json")
    if not isinstance(run, Mapping):
        raise ValueError("run.json must be an object")
    chunker = run.get("chunker")
    if not isinstance(chunker, str) or not chunker:
        raise ValueError("run.json is missing chunker")

    rows = read_jsonl(run_dir / "per_query.jsonl")
    run_question_ids = {
        str(row.get("question_id"))
        for row in rows
        if isinstance(row.get("question_id"), str)
    }
    labels_path = Path(labels) if labels is not None else datasets_dir / "labels.jsonl"
    accepted = tuple(
        label
        for label in load_labels(labels_path)
        if label.judge_verdict == "accept"
        and label.question_id in run_question_ids
    )
    parent_index = ParentIndex.from_chunks_dir(datasets_dir / "chunks", chunker)

    journal_path = datasets_dir / "failures.jsonl"
    missing_documents = sorted(
        {
            label.document_id
            for label in accepted
            if not parent_index.has_document(label.document_id)
        }
    )
    if missing_documents:
        append_failures(
            journal_path,
            (
                failure_row(
                    "report",
                    document_id=document_id,
                    error_type="missing_document",
                    message=(
                        f"document is absent from chunks/*.{chunker}.json"
                    ),
                    run_id=run_id,
                )
                for document_id in missing_documents
            ),
        )

    modes = [
        str(mode) for mode in (run.get("modes") or []) if isinstance(mode, str)
    ]
    if not modes:
        modes = sorted({str(row.get("mode")) for row in rows if row.get("mode")})
    parent_payload: dict[str, Any] = {}
    for mode in modes:
        mode_records = tuple(
            row for row in rows if row.get("mode") == mode
        )
        metrics = evaluate_parents(mode_records, parent_index, accepted)
        parent_payload[mode] = parent_metrics_payload(metrics, accepted)

    run_failures = read_failures(run_dir / "failures.jsonl")
    journal_rows = read_failures(journal_path)
    failed_by_stage = count_by_stage((*journal_rows, *run_failures))

    metrics = run.get("metrics")
    updated: dict[str, Any] = {
        **run,
        "metrics": {
            **(dict(metrics) if isinstance(metrics, Mapping) else {}),
            "parent": parent_payload,
        },
        "parent_assembly": parent_index.assembly_summary(),
        "parent_diagnostics": parent_index.diagnostics(),
        "failed_by_stage": failed_by_stage,
    }
    # Корпусные счётчики: в run.json T3 их нет, а отчёт REQ-13 их печатает.
    updated.setdefault("chunks_total", parent_index.chunks_total)
    updated.setdefault("questions", run.get("queries_total", len(accepted)))
    # Окружение индексации (device/dtype/cold) переносится в run.json, если
    # прогон T3 его не сохранил: отчёт берёт эти поля из одного файла.
    index_run_id = run.get("index_run_id")
    if isinstance(index_run_id, str) and index_run_id:
        index_run_path = results_dir / index_run_id / "run.json"
        if index_run_path.is_file():
            index_run = read_json(index_run_path)
            if isinstance(index_run, Mapping):
                for name in (
                    "embedding_device",
                    "embedding_dtype",
                    "sparse_device",
                    "sparse_dtype",
                    "cold",
                    "warm_duration_s",
                    "qdrant_server_version",
                    "embedder_model",
                    "sparse_model",
                    "seed",
                ):
                    if name not in updated and name in index_run:
                        updated[name] = index_run[name]
                if "documents" not in updated and "documents_indexed" in index_run:
                    updated["documents"] = index_run["documents_indexed"]
    write_json(run_dir / "run.json", updated)

    parts: list[str] = []
    for mode in modes:
        overall = parent_payload[mode]["overall"]
        parts.append(
            f"{mode} ParentRecall@10={overall['parent_recall@10']:.3f} "
            f"AnswerContainment@10={overall['answer_containment@10']:.3f}"
        )
    print(
        "eval parent-eval ok: "
        f"run_id={run_id} missing_documents={len(missing_documents)} "
        + " | ".join(parts)
        + f" → {run_dir / 'run.json'}"
    )
    return EXIT_OK


def _run_cutoff_metrics(
    run_ids: str,
    *,
    top_k: str,
    results: Path | None,
    datasets: Path | None,
) -> int:
    """Дополняет прогоны метриками ``@k`` из готовых артефактов (E6-T2).

    Поиск не выполняется: читаются ``per_query.jsonl`` (хиты с рангами) и
    ``chunks/*.json`` E2. ``per_query.jsonl`` не изменяется; ``metrics.csv``
    дописывается только недостающими строками ``k``; ``run.json`` получает
    ``metrics.retrieval[mode].overall`` и ``metrics.parent[mode].overall``.
    """
    from eval.harness.cutoffs import (
        apply_retrieval_cutoffs,
        parse_ks,
    )

    results_dir = Path(results) if results is not None else _default_results_dir()
    datasets_dir = (
        Path(datasets) if datasets is not None else _default_datasets_dir()
    )
    ks = parse_ks(top_k)
    identifiers = [part.strip() for part in str(run_ids).split(",") if part.strip()]
    if not identifiers:
        raise ValueError("run-id must not be empty")
    for run_id in identifiers:
        applied = apply_retrieval_cutoffs(
            results_dir / run_id, datasets_dir=datasets_dir, ks=ks
        )
        parts: list[str] = []
        for mode, values in applied["modes"].items():
            retrieval = values["retrieval"]
            parent = values["parent"]
            parts.append(
                f"{mode} ndcg@{ks[0]}={retrieval.get(f'ndcg@{ks[0]}', 0.0):.3f} "
                f"mrr@{ks[0]}={retrieval.get(f'mrr@{ks[0]}', 0.0):.3f} "
                f"parent_recall@{ks[0]}="
                f"{parent.get(f'parent_recall@{ks[0]}', 0.0):.3f} "
                f"answer_containment@{ks[0]}="
                f"{parent.get(f'answer_containment@{ks[0]}', 0.0):.3f}"
            )
        print(
            "eval cutoff-metrics ok: "
            f"run_id={run_id} chunker={applied['chunker']} "
            f"ks={list(ks)} csv_rows_added={applied['metrics_csv_rows_added']} "
            + " | ".join(parts)
            + f" → {results_dir / run_id}"
        )
    return EXIT_OK


def _run_rerank_metrics(
    run_id: str,
    *,
    top_k: str,
    results: Path | None,
    datasets: Path | None,
) -> int:
    """Считает срезы реранкера из ``rerank.json`` без повторного прогона.

    Пишет ``rerank_cutoffs.json``/``.csv`` и ``rerank.by_cutoff`` в
    ``run.json``; ``rerank.json`` не изменяется.
    """
    from eval.harness.cutoffs import apply_rerank_cutoffs, parse_ks

    results_dir = Path(results) if results is not None else _default_results_dir()
    datasets_dir = (
        Path(datasets) if datasets is not None else _default_datasets_dir()
    )
    ks = parse_ks(top_k)
    payload = apply_rerank_cutoffs(
        results_dir / run_id, datasets_dir=datasets_dir, ks=ks
    )
    parts: list[str] = []
    for row in payload["by_candidate_k"]:
        parts.append(
            f"c={row['candidate']} k={row['k']} "
            f"ndcg={row['ndcg']:.4f} recall={row['recall']:.4f} "
            f"mrr={row['mrr']:.4f} precision={row['precision']:.4f}"
        )
    print(
        "eval rerank-metrics ok: "
        f"run_id={run_id} top_k={list(ks)} points={len(payload['points'])} "
        + " | ".join(parts)
        + f" → {Path(payload['artifacts']['json'])}"
    )
    return EXIT_OK


def _latest_semantic_run(results_dir: Path) -> Mapping[str, Any] | None:
    """Последний ``run.json`` semantic-абляции (только чтение, REQ-20)."""
    from eval.io.jsonl import read_json

    for path in reversed(sorted(Path(results_dir).glob("*/run.json"))):
        try:
            loaded = read_json(path)
        except Exception as exc:  # битый артефакт не роняет отчёт
            print(
                f"eval report: skip {path}: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            continue
        if (
            isinstance(loaded, Mapping)
            and loaded.get("stage") == "semantic_ablation"
        ):
            return loaded
    return None


def _latest_artifact(
    results_dir: Path, filename: str
) -> Mapping[str, Any] | None:
    """Последний по ``run_id`` артефакт ``results/*/<filename>`` (только чтение).

    ``run_id`` начинается с UTC-таймстампа, поэтому лексикографическая
    сортировка каталогов даёт хронологический порядок без ``mtime``.
    """
    from eval.io.jsonl import read_json

    for path in reversed(sorted(Path(results_dir).glob(f"*/{filename}"))):
        try:
            loaded = read_json(path)
        except Exception as exc:  # битый артефакт не роняет отчёт
            print(
                f"eval report: skip {path}: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            continue
        if isinstance(loaded, Mapping):
            return loaded
    return None


def _warm_reproducibility(
    results_dir: Path, run: Mapping[str, Any]
) -> dict[str, Any] | None:
    """``reproducibility`` warm-прогона того же ``config_hash`` (AC-10).

    Основной (cold) прогон не хранит drift: поле появляется только у второго
    прогона с ``--compare-run``. Ищем последний по ``run_id`` не-cold
    ``run.json`` с тем же ``config_hash`` и непустой ``reproducibility``.
    Возвращает новую запись с добавленным ``source_run_id``; вход не мутируется.
    """
    from eval.io.jsonl import read_json

    config_hash = run.get("config_hash")
    current_run_id = run.get("run_id")
    if not isinstance(config_hash, str) or not config_hash:
        return None
    for path in reversed(sorted(Path(results_dir).glob("*/run.json"))):
        candidate_run_id = path.parent.name
        if candidate_run_id == current_run_id:
            continue
        try:
            loaded = read_json(path)
        except Exception:  # битый артефакт не роняет отчёт
            continue
        if not isinstance(loaded, Mapping):
            continue
        if loaded.get("config_hash") != config_hash:
            continue
        if loaded.get("cold") is True:
            continue
        reproducibility = loaded.get("reproducibility")
        if not isinstance(reproducibility, Mapping) or not reproducibility:
            continue
        return {
            **reproducibility,
            "source_run_id": str(loaded.get("run_id") or candidate_run_id),
        }
    return None


def _latest_rubq(results_dir: Path) -> Mapping[str, Any] | None:
    """``rubq``-секция последнего RuBQ-прогона (E4-T2).

    Предпочитается cold-прогон (в нём есть стоимость индексации и
    ``indexed``); warm-повтор той же подвыборки — fallback.
    """
    from eval.io.jsonl import read_json

    candidates: list[Mapping[str, Any]] = []
    for path in sorted(Path(results_dir).glob("*/run.json")):
        try:
            loaded = read_json(path)
        except Exception:
            continue
        if isinstance(loaded, Mapping) and isinstance(loaded.get("rubq"), Mapping):
            candidates.append(loaded["rubq"])
    for rubq in reversed(candidates):
        if rubq.get("cold") is True:
            return rubq
    return candidates[-1] if candidates else None


def _read_failures(
    run_dir: Path, datasets_dir: Path
) -> tuple[Mapping[str, Any], ...] | None:
    """Строки журнала ошибок: артефакт прогона + совпавшие строки корпуса E2.

    Строки ``datasets/failures.jsonl`` без ``run_id`` относятся к E2 и в
    отчёт прогона не подмешиваются, чтобы не приписать чужие ошибки.
    """
    from eval.io.jsonl import read_jsonl

    run_id = run_dir.name
    rows: list[Mapping[str, Any]] = []
    run_journal = run_dir / "failures.jsonl"
    if run_journal.is_file():
        try:
            rows.extend(read_jsonl(run_journal))
        except Exception as exc:
            print(
                f"eval report: skip {run_journal}: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
    corpus_journal = datasets_dir / "failures.jsonl"
    if corpus_journal.is_file():
        try:
            rows.extend(
                row
                for row in read_jsonl(corpus_journal)
                if row.get("run_id") == run_id
            )
        except Exception as exc:
            print(
                f"eval report: skip {corpus_journal}: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
    return tuple(rows) or None


def _local_ci95(
    run_dir: Path,
    datasets_dir: Path,
    run: Mapping[str, Any],
) -> tuple[Mapping[str, Any], ...] | None:
    """Bootstrap CI95 локальных метрик из ``per_query.jsonl`` (REQ-13).

    ``None`` — нет журнала/эталонов/чанков; отчёт печатает «не выполнялось»,
    а не падает.
    """
    from eval.io.jsonl import read_jsonl
    from eval.report.ci import local_ci95

    rows_path = run_dir / "per_query.jsonl"
    labels_path = datasets_dir / "labels.jsonl"
    chunks_dir = datasets_dir / "chunks"
    chunker = run.get("chunker")
    if (
        not rows_path.is_file()
        or not labels_path.is_file()
        or not chunks_dir.is_dir()
        or not isinstance(chunker, str)
        or not chunker
    ):
        return None
    try:
        from eval.datasets.labels import load_labels
        from eval.harness.parents import ParentIndex

        rows = read_jsonl(rows_path)
        question_ids = {
            row.get("question_id")
            for row in rows
            if isinstance(row.get("question_id"), str)
        }
        accepted = tuple(
            label
            for label in load_labels(labels_path)
            if label.judge_verdict == "accept"
            and label.question_id in question_ids
        )
        if not accepted:
            return None
        parent_index = ParentIndex.from_chunks_dir(chunks_dir, chunker)
        modes = [str(mode) for mode in (run.get("modes") or [])]
        return local_ci95(
            rows, accepted, parent_index, modes=modes or None
        )
    except Exception as exc:  # отчёт не должен падать из-за CI
        print(
            f"eval report: CI95 skipped: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return None


def _report_date(run_id: str, run: Mapping[str, Any]) -> str:
    """Дата отчёта: из UTC-префикса ``run_id``, иначе ``started_at``."""
    prefix = run_id[:8]
    if len(prefix) == 8 and prefix.isdigit():
        return f"{prefix[:4]}-{prefix[4:6]}-{prefix[6:8]}"
    started = run.get("started_at")
    if isinstance(started, str) and len(started) >= 10:
        return started[:10]
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).date().isoformat()


def _run_report(
    run_id: str,
    *,
    results: Path | None,
    datasets: Path | None,
    publish: bool = False,
) -> int:
    """Рендерит ``report.md`` и (по ``--publish``) полный отчёт E4 в docs.

    Поиск, метрики и сеть не используются: входы — готовые артефакты
    ``run.json``, ``hnsw_ef.json``, ``rerank.json``, ``rubq``-секция и
    ``per_query.jsonl`` (для CI95).
    """
    from eval.io.jsonl import read_json
    from eval.report.markdown import render_report

    results_dir = Path(results) if results is not None else _default_results_dir()
    run_dir = results_dir / run_id
    run = read_json(run_dir / "run.json")
    if not isinstance(run, Mapping):
        raise ValueError("run.json must be an object")
    datasets_dir = (
        Path(datasets) if datasets is not None else _default_datasets_dir()
    )
    summary_path = datasets_dir / "integrity_summary.json"
    integrity_summary: Mapping[str, Any] | None = None
    if summary_path.is_file():
        loaded = read_json(summary_path)
        if isinstance(loaded, Mapping):
            integrity_summary = loaded

    hnsw_ablation: Mapping[str, Any] | None = None
    hnsw_path = run_dir / "hnsw_ef.json"
    if hnsw_path.is_file():
        loaded_ablation = read_json(hnsw_path)
        if isinstance(loaded_ablation, Mapping):
            hnsw_ablation = loaded_ablation
    if hnsw_ablation is None:
        hnsw_ablation = _latest_artifact(results_dir, "hnsw_ef.json")

    rerank: Mapping[str, Any] | None = None
    rerank_path = run_dir / "rerank.json"
    if rerank_path.is_file():
        loaded_rerank = read_json(rerank_path)
        if isinstance(loaded_rerank, Mapping):
            rerank = loaded_rerank
    if rerank is None:
        rerank = _latest_artifact(results_dir, "rerank.json")

    rerank_cutoffs: Mapping[str, Any] | None = None
    cutoffs_path = run_dir / "rerank_cutoffs.json"
    if cutoffs_path.is_file():
        loaded_cutoffs = read_json(cutoffs_path)
        if isinstance(loaded_cutoffs, Mapping):
            rerank_cutoffs = loaded_cutoffs
    if rerank_cutoffs is None:
        rerank_cutoffs = _latest_artifact(results_dir, "rerank_cutoffs.json")

    semantic_ablation = _latest_semantic_run(results_dir)
    rubq = _latest_rubq(results_dir)
    reproducibility = _warm_reproducibility(results_dir, run)
    failures = _read_failures(run_dir, datasets_dir)
    ci95 = _local_ci95(run_dir, datasets_dir, run)

    # Артефакты до E5-T0b не содержат ``weights``: отпечатки считаются при
    # рендере (локальный кэш, без сети) и в run.json не перезаписываются.
    if not isinstance(run.get("weights"), Mapping) or not run.get("weights"):
        from eval.weights import weights_fingerprint

        names: dict[str, Any] = {
            "embedding": run.get("embedder_model"),
            "sparse": run.get("sparse_model"),
        }
        index_run_id = run.get("index_run_id")
        if isinstance(index_run_id, str) and index_run_id:
            index_path = results_dir / index_run_id / "run.json"
            if index_path.is_file():
                index_run = read_json(index_path)
                if isinstance(index_run, Mapping):
                    names["embedding"] = names["embedding"] or index_run.get(
                        "embedder_model"
                    )
                    names["sparse"] = names["sparse"] or index_run.get(
                        "sparse_model"
                    )
        computed: dict[str, Any] = {}
        for role, model_name in names.items():
            if isinstance(model_name, str) and model_name.strip():
                computed[role] = weights_fingerprint(model_name)
        if any(value is not None for value in computed.values()):
            run = {**run, "weights": computed}

    report = render_report(
        run,
        title=f"Eval run {run_id}",
        integrity_summary=integrity_summary,
        hnsw_ablation=hnsw_ablation,
        semantic_ablation=semantic_ablation,
        rubq=rubq,
        rerank=rerank,
        rerank_cutoffs=rerank_cutoffs,
        ci95=ci95,
        failures=failures,
        reproducibility=reproducibility,
    )
    target = run_dir / "report.md"
    target.write_text(report, encoding="utf-8", newline="\n")
    print(f"eval report ok: run_id={run_id} → {target}")

    if publish:
        from eval.config import EVAL_ROOT

        published = (
            EVAL_ROOT.parent
            / "docs"
            / "eval"
            / f"{_report_date(run_id, run)}-{run_id}.md"
        )
        published.parent.mkdir(parents=True, exist_ok=True)
        published.write_text(report, encoding="utf-8", newline="\n")
        print(f"eval report published: {published}")
    return EXIT_OK


def _run_milco_report(*, results: Path | None, publish: bool = False) -> int:
    """Рендерит сводный MILCO-отчёт E7 из артефактов T2–T5.

    Локальная копия пишется в ``eval/results/milco_report.md``; по
    ``--publish`` — штатная публикация в ``docs/eval/<date>-milco.md``.
    Поиск, Qdrant и сеть не используются: только готовые JSON-артефакты.
    """
    from eval.config import EVAL_ROOT
    from eval.report.milco import (
        MILCO_REPORT_NAME,
        load_milco_inputs,
        milco_publish_path,
        render_milco_report,
    )

    results_dir = Path(results) if results is not None else _default_results_dir()
    inputs = load_milco_inputs(results_dir)
    report = render_milco_report(inputs)
    target = results_dir / MILCO_REPORT_NAME
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(report, encoding="utf-8", newline="\n")
    print(f"eval milco report ok: → {target}")

    if publish:
        published = milco_publish_path(inputs, repo_root=EVAL_ROOT.parent)
        published.parent.mkdir(parents=True, exist_ok=True)
        published.write_text(report, encoding="utf-8", newline="\n")
        print(f"eval milco report published: {published}")
    return EXIT_OK


def _run_rubq_subset(
    raw: Path | None,
    out: Path | None,
    *,
    seed: int,
    queries: int,
    passages: int,
    split: str,
) -> int:
    """Собирает детерминированную подвыборку RuBQ 2.0 (research-08 §4).

    Сеть не используется: входы — локальные raw-файлы. В stdout попадают
    только счётчики, хеши и время; тексты параграфов/вопросов не печатаются.
    """
    import time

    from eval.io.jsonl import read_json
    from eval.rubq.subset import build_subset
    from eval.rubq.io import sha256_file, write_subset

    raw_dir = Path(raw) if raw is not None else _default_rubq_raw_dir()
    out_dir = Path(out) if out is not None else _default_rubq_dir()
    paragraphs_path = raw_dir / "RuBQ_2.0_paragraphs.json"
    questions_path = raw_dir / f"RuBQ_2.0_{split}.json"
    paragraphs = read_json(paragraphs_path)
    questions = read_json(questions_path)
    if not isinstance(paragraphs, list):
        raise ValueError("RuBQ_2.0_paragraphs.json must be a JSON array")
    if not isinstance(questions, list):
        raise ValueError(f"RuBQ_2.0_{split}.json must be a JSON array")

    raw_files_sha256 = {
        paragraphs_path.name: sha256_file(paragraphs_path),
        questions_path.name: sha256_file(questions_path),
    }
    started = time.perf_counter()
    result = build_subset(
        paragraphs,
        questions,
        seed=seed,
        split=split,
        target_queries=queries,
        target_passages=passages,
    )
    meta = write_subset(
        out_dir,
        paragraphs=paragraphs,
        result=result,
        raw_files_sha256=raw_files_sha256,
        seed=seed,
        split=split,
        target_queries=queries,
        target_passages=passages,
    )
    elapsed = time.perf_counter() - started
    counts = meta["counts"]
    print(
        "eval rubq subset ok: "
        f"queries={counts['queries']} passages={counts['passages']} "
        f"gold={counts['gold_passages']} hard_negatives={counts['hard_negatives']} "
        f"fillers={counts['fillers']} qrels={counts['qrels_rows']} "
        f"subset_sha256={meta['hash']['subset_sha256']} "
        f"elapsed={elapsed:.2f}s → {out_dir}"
    )
    return EXIT_OK


def _run_rubq_check(directory: Path | None) -> int:
    """Пересчитывает хеши и проверяет инварианты подвыборки RuBQ 2.0."""
    from eval.rubq.load import verify_subset

    target_dir = Path(directory) if directory is not None else _default_rubq_dir()
    meta = verify_subset(target_dir)
    counts = meta["counts"]
    print(
        "eval rubq check ok: "
        f"queries={counts['queries']} passages={counts['passages']} "
        f"gold={counts['gold_passages']} hard_negatives={counts['hard_negatives']} "
        f"fillers={counts['fillers']} qrels={counts['qrels_rows']} "
        f"subset_sha256={meta['hash']['subset_sha256']} → {target_dir}"
    )
    return EXIT_OK


def _run_rubq_run(
    *,
    rebuild: bool,
    cleanup: bool,
    directory: Path | None,
    out: Path | None,
) -> int:
    """Cold/warm индексация RuBQ 2.0 и retrieval 200 запросов (E4-T2).

    Прогон изолирован: своя коллекция ``rag_eval_rubq_<c8>_<s8>`` и scope
    ``eval-rubq``/``eval``/``rubq``. Тексты параграфов/вопросов не печатаются:
    только id, счётчики, хеши и метрики.
    """
    from eval.config import EVAL_ROOT, EvalConfig, EvalPaths, config_hash
    from eval.rubq.load import load_subset
    from eval.rubq.run import (
        RUBQ_CHUNKER,
        RUBQ_SESSION_ID,
        RUBQ_SPACE_ID,
        RUBQ_TENANT_ID,
        index_rubq,
        run_rubq,
    )
    from eval.runtime import set_offline_env
    from eval.store import build_eval_client, rubq_collection_name
    from eval.store.stack import build_eval_stack
    from rag_parser.core.ports import RetrievalFilters

    set_offline_env()
    # E4-T2b: glibc arena и CUDA-фрагментация. Ставятся до первого импорта
    # torch; для MALLOC_ARENA_MAX надёжнее экспорт в шелле (runbook).
    os.environ.setdefault("MALLOC_ARENA_MAX", "2")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    print(
        "eval rubq env: "
        f"MALLOC_ARENA_MAX={os.environ.get('MALLOC_ARENA_MAX')} "
        f"PYTORCH_CUDA_ALLOC_CONF="
        f"{os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}",
        flush=True,
    )
    dataset_dir = Path(directory) if directory is not None else _default_rubq_dir()
    results_dir = Path(out) if out is not None else _default_results_dir()
    settings = _settings()
    config = EvalConfig(
        paths=EvalPaths(
            root=EVAL_ROOT,
            datasets=dataset_dir,
            results=results_dir,
        )
    )
    subset = load_subset(dataset_dir)
    digest = config_hash(config, chunker=RUBQ_CHUNKER)
    collection = rubq_collection_name(digest, subset.subset_sha256)

    client = build_eval_client(settings)
    try:
        stack = build_eval_stack(
            settings,
            client=client,
            collection=collection,
            chunker=RUBQ_CHUNKER,
            tenant_id=RUBQ_TENANT_ID,
            space_id=RUBQ_SPACE_ID,
            lazy=True,
        )
        filters = RetrievalFilters.scoped(
            RUBQ_SESSION_ID, RUBQ_TENANT_ID, RUBQ_SPACE_ID
        )
        index_result = index_rubq(
            subset,
            stack=stack,
            client=client,
            collection=collection,
            config_digest=digest,
            rebuild=rebuild,
            cache_dir=EVAL_ROOT / ".cache",
        )
        result = run_rubq(
            subset,
            stack=stack,
            client=client,
            collection=collection,
            filters=filters,
            index_result=index_result,
            results_dir=results_dir,
            cleanup=cleanup,
        )
    finally:
        client.close()

    rubq = result.run["rubq"]
    ci = rubq["ci95"]
    print(
        "eval rubq run ok: "
        f"run_id={result.run_id} collection={collection} "
        f"passages={rubq['passages']} queries={rubq['queries']} "
        f"usable={rubq['usable_queries']} indexed={rubq['indexed']} "
        f"cold={str(rubq['cold']).lower()} "
        f"cold_s={rubq['cold_duration_s']} "
        f"recall@10={rubq['metrics']['recall@10']:.4f} "
        f"recall@50={rubq['metrics']['recall@50']:.4f} "
        f"ndcg@10={rubq['metrics']['ndcg@10']:.4f} "
        f"mrr@10={rubq['metrics']['mrr@10']:.4f} "
        f"ci95_recall@10=[{ci['recall@10']['lo']:.4f},"
        f"{ci['recall@10']['hi']:.4f}] "
        f"subset_sha256={rubq['subset_sha256']} → {result.out_dir}"
    )
    isolation = rubq.get("isolation") or {}
    print(
        "eval rubq isolation: "
        f"rag_dev={isolation.get('rag_dev_points_before')}"
        f"→{isolation.get('rag_dev_points_after')} "
        f"collection={isolation.get('collection_points_before')}"
        f"→{isolation.get('collection_points_after')} "
        f"other_unchanged={isolation.get('other_collections_unchanged')}"
    )
    cleanup_post = result.run.get("cleanup_post_check") or {}
    if isinstance(cleanup_post, Mapping) and cleanup_post:
        print(
            "eval rubq cleanup: "
            f"deleted={cleanup_post.get('deleted')} "
            f"collection_exists_after="
            f"{cleanup_post.get('collection_exists_after')} "
            f"rag_dev_after={cleanup_post.get('rag_dev_points_after_cleanup')}"
        )
    return EXIT_OK


def _run_rubq_sparse_only(
    collection: str,
    *,
    directory: Path | None,
    out: Path | None,
    top_k: int,
) -> int:
    """Sparse-only выдача по готовой RuBQ-коллекции (``not_prod_path``).

    Коллекция только читается: индексация не запускается, scope и
    ``subset_sha256`` берутся из артефактов подвыборки. Тексты не печатаются.
    """
    from eval.rubq.load import load_subset
    from eval.rubq.run import (
        RUBQ_CHUNKER,
        RUBQ_SESSION_ID,
        RUBQ_SPACE_ID,
        RUBQ_TENANT_ID,
    )
    from eval.rubq.sparse_only import run_rubq_sparse_only
    from eval.runtime import set_offline_env
    from eval.store import build_eval_client
    from eval.store.stack import build_eval_stack
    from rag_parser.core.ports import RetrievalFilters

    set_offline_env()
    dataset_dir = Path(directory) if directory is not None else _default_rubq_dir()
    results_dir = Path(out) if out is not None else _default_results_dir()
    subset = load_subset(dataset_dir)
    settings = _settings()
    client = build_eval_client(settings)
    try:
        stack = build_eval_stack(
            settings,
            client=client,
            collection=collection,
            chunker=RUBQ_CHUNKER,
            tenant_id=RUBQ_TENANT_ID,
            space_id=RUBQ_SPACE_ID,
            lazy=True,
        )
        result = run_rubq_sparse_only(
            subset,
            stack=stack,
            client=client,
            collection=collection,
            filters=RetrievalFilters.scoped(
                RUBQ_SESSION_ID, RUBQ_TENANT_ID, RUBQ_SPACE_ID
            ),
            results_dir=results_dir,
            top_k=top_k,
        )
    finally:
        client.close()

    run = result.run
    ci = run["ci95"]
    print(
        "eval rubq sparse-only ok: "
        f"run_id={result.run_id} collection={collection} "
        f"queries={run['queries']} usable={run['usable_queries']} "
        f"failed={run['queries_failed']} "
        f"recall@10={run['metrics']['recall@10']:.4f} "
        f"recall@50={run['metrics']['recall@50']:.4f} "
        f"ndcg@10={run['metrics']['ndcg@10']:.4f} "
        f"mrr@10={run['metrics']['mrr@10']:.4f} "
        f"ci95_recall@10=[{ci['recall@10']['lo']:.4f},"
        f"{ci['recall@10']['hi']:.4f}] "
        f"not_prod_path={str(run['not_prod_path']).lower()} → {result.out_dir}"
    )
    isolation = run.get("isolation") or {}
    print(
        "eval rubq sparse-only isolation: "
        f"other_unchanged={isolation.get('other_collections_unchanged')}"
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
    if command == "rubq":
        command = f"rubq {args.rubq_command}"
    if command == "milco":
        command = f"milco {args.milco_command}"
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
        if args.command == "audit-report":
            return _run_audit_report(
                args.labels,
                args.audit,
                run_id=args.run_id,
                results=args.results,
                datasets=args.datasets,
                seed=args.seed,
                write_audit=args.write_audit,
                publish=args.publish,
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
                compare_run=args.compare_run,
                cleanup=args.cleanup,
            )
        if args.command == "semantic":
            return _run_semantic(
                limit=args.limit,
                seed=args.seed,
                modes=args.modes,
                manifest=args.manifest,
                datasets=args.datasets,
                labels=args.labels,
                out=args.out,
                rebuild=args.rebuild,
                force_chunk=args.force_chunk,
            )
        if args.command == "milco":
            if args.milco_command == "preflight":
                return _run_milco_preflight(
                    args.model,
                    device=args.device,
                    max_length=args.max_length,
                    passages=args.passages,
                    datasets=args.datasets,
                    out=args.out,
                )
        if args.command == "sparse-only":
            return _run_sparse_only(
                args.model,
                chunker=args.chunker,
                design=args.design,
                device=args.device,
                top_k=args.top_k,
                limit=args.limit,
                index_run=args.index_run,
                labels=args.labels,
                datasets=args.datasets,
                out=args.out,
            )
        if args.command == "hnsw-ef":
            return _run_hnsw_ef(
                args.ef,
                limit=args.limit,
                chunker=args.chunker,
                index_run=args.index_run,
                labels=args.labels,
                datasets=args.datasets,
                out=args.out,
            )
        if args.command == "rerank":
            return _run_rerank(
                candidates=args.candidates,
                repeats=args.repeats,
                warmup=args.warmup,
                limit_questions=args.limit_questions,
                seed=args.seed,
                chunker=args.chunker,
                index_run=args.index_run,
                labels=args.labels,
                datasets=args.datasets,
                out=args.out,
            )
        if args.command == "rubq":
            if args.rubq_command == "subset":
                return _run_rubq_subset(
                    args.raw,
                    args.out,
                    seed=args.seed,
                    queries=args.queries,
                    passages=args.passages,
                    split=args.split,
                )
            if args.rubq_command == "check":
                return _run_rubq_check(args.dir)
            if args.rubq_command == "run":
                return _run_rubq_run(
                    rebuild=args.rebuild,
                    cleanup=args.cleanup,
                    directory=args.dir,
                    out=args.out,
                )
            if args.rubq_command == "sparse-only":
                return _run_rubq_sparse_only(
                    args.collection,
                    directory=args.dir,
                    out=args.out,
                    top_k=args.top_k,
                )
        if args.command == "parent-eval":
            return _run_parent_eval(
                args.run_id,
                results=args.results,
                datasets=args.datasets,
                labels=args.labels,
            )
        if args.command == "cutoff-metrics":
            return _run_cutoff_metrics(
                args.run_id,
                top_k=args.top_k,
                results=args.results,
                datasets=args.datasets,
            )
        if args.command == "rerank-metrics":
            return _run_rerank_metrics(
                args.run_id,
                top_k=args.top_k,
                results=args.results,
                datasets=args.datasets,
            )
        if args.command == "report":
            if args.milco:
                return _run_milco_report(
                    results=args.results,
                    publish=args.publish,
                )
            if not args.run_id:
                print(
                    "eval report: --run-id is required without --milco",
                    file=sys.stderr,
                )
                return EXIT_FAILURE
            return _run_report(
                args.run_id,
                results=args.results,
                datasets=args.datasets,
                publish=args.publish,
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
