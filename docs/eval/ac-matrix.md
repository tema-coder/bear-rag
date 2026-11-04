# Матрица приёмки AC-1…AC-11 (E5)

Источник формулировок: `specs/eval-benchmark/iterations.md` §6, ТЗ
`docs/specs/rag-eval-benchmark.md`. Числа — из `run.json` соответствующих прогонов
(каталог `eval/results/<run_id>/`, в git не входит), тесты — из `eval/tests/`.

Статусы: `выполнен` — доказано без оговорок; `выполнен с оговоркой` — доказано, но
формулировка ТЗ выполнена не буквально (зафиксированная причина); `недостижим` —
выполнение невозможно в текущих условиях (указана причина и решение владельца).

| AC | Формулировка | Статус | Доказательство |
|---|---|---|---|
| AC-1 | Cold-прогон корпуса, `indexed` = числу чанков; `formats_covered=14` (исходная формулировка 28 файлов) | выполнен с оговоркой (degraded) | `eval/datasets/local/manifest.json`: `files_total=21`, `formats_covered=10`, `coverage=degraded` (нет csv/tsv/htm/xls). Cold recursive `20261103T115643Z-535e18db`: `indexed=5996` = `chunks_total=5996`, `documents_indexed=20`, `failures_total=1`. Cold token `20261104T123228Z-7d805ef3`: `indexed=5572` = `chunks_total=5572`, `documents_indexed=20`. `formats_covered=14` **недостижим**: в корпусе 10 форматов, синтетика не создаётся (B-E1, решение владельца 2026-11-02). Тест: `eval/tests/test_manifest.py::test_real_corpus_reports_degraded_coverage` |
| AC-2 | Warm `indexed=0` ≤ 2 ч; смена `chunk_size` → новый `config_hash` | выполнен | Warm-индексация: `20261104T132821Z-535e18db` (`indexed=0`, `warm_duration_s=0.17`, `config_hash=535e18db…`) и `20261104T132832Z-7d805ef3` (`indexed=0`, `warm_duration_s=0.274`, `config_hash=7d805ef3…`) — обе < 2 ч. Смена `chunk_size` меняет хеш: `eval/tests/test_config.py::test_config_hash_changes_with_chunk_size`, `eval/tests/test_isolation.py::test_chunk_size_change_alters_config_hash` |
| AC-3 | 8 метрик целостности на фикстуре с известными потерями: text 0.90, header 0, table 0/1, parent_id 1.0, пустые/дубли 0 | выполнен | `eval/tests/test_integrity_metrics.py::test_ac3_metrics_match_manual_calculation` (точно 0.90 / 0.0 / 0.0 / 1.0 / 0.0 / 0.0), `::test_ac3_fixture_arithmetic_is_exact` (100 токенов, 10 потеряно), `::test_ac3_dropped_header_is_not_covered` |
| AC-4 | Формулы retrieval до 1e-9; перестановка хитов → рост nDCG/MRR | выполнен | `eval/tests/test_retrieval_metrics.py::test_ac4_ndcg_matches_manual` (0.6182885020492784 при abs=1e-9), `::test_ac4_mrr_matches_manual`, `::test_ac4_permutation_increases_ndcg_and_mrr` (nDCG 0.6183 → 0.8529, MRR 0.3333 → 1.0), `::test_ac4_recall_matches_manual`, `::test_ac4_precision_matches_manual` |
| AC-5 | Сборка родителя из 4 чанков; containment 1 → 0 при удалении чанка с ответом | выполнен | `eval/tests/test_parent_metrics.py::test_ac5_parent_text_contains_all_four_chunks_in_order`, `::test_ac5_answer_containment_is_one_when_chunk_two_retrieved` (1.0), `::test_ac5_removing_chunk_two_breaks_containment` (0.0), `::test_ac5_replacing_chunk_two_text_breaks_containment` (0.0) |
| AC-6 | 9 точек реранка (20/30/50 × 3), p50/p95, nDCG@10/Recall@10 | выполнен | `eval/results/20261104T053916Z-535e18db/rerank.json`: `by_candidate` 20/30/50, `samples=60` на точку (3 повтора × 20 вопросов), p50/p95 и `ndcg_10`/`recall_10`; `repeats_used=3`, `budget_guard.triggered=false`. Тест: `eval/tests/test_rerank_matrix.py::test_matrix_writes_artifacts` |
| AC-7 | RuBQ 2.0 ≥150 запросов, пометка «relative baseline, subset» | выполнен | `eval/results/20261104T133220Z-392aa686/run.json`: `rubq.queries=200`, `usable_queries=200`, `queries_failed=0`, `note="relative baseline, subset 200/5000…"`, `subset_sha256=2773c50d…`; Recall@10 0.95, Recall@50 0.98, nDCG@10 0.7577, MRR@10 0.7700. Тест: `eval/tests/test_rubq_run.py::test_run_writes_artifacts_and_rubq_section` |
| AC-8 | Изоляция `rag_eval_*`; `rag_dev` без изменений; cleanup только своих коллекций | выполнен с оговоркой | `eval/results/20261104T133045Z-535e18db/run.json → isolation`: `other_collections_unchanged=true`, `collection_points_before=after=5996`, `rag_dev_points_before=after=null`; аналогично token `20261104T133128Z-7d805ef3`. Cleanup: `eval/tests/test_isolation.py::test_cleanup_deletes_only_canonical_names`, `::test_live_cleanup_removes_only_disposable_collection` (opt-in `EVAL_LIVE_QDRANT=1`). Оговорка: `rag_dev` на стенде отсутствует (F-08), поэтому «не изменена» доказано тривиально (null → null) |
| AC-9 | `pytest -m eval_smoke` < 2 мин, без сети и весов | выполнен | `pytest -m eval_smoke` — 6 passed / 1 skipped за **16.17 s** (E5-T5; первый прогон 15.74 s, оба < 2 мин); маркер объявлен в `pytest.ini`. Тесты: `eval/tests/test_eval_smoke.py::test_smoke_run_in_clean_process_does_not_import_heavy_stack`, `::test_smoke_creates_all_artifacts_and_report_sections` (offline env, stub-провайдеры, без torch/Qdrant) |
| AC-10 | Два warm-прогона: stub побитово; HNSW drift ≤ 0.5 п.п. | выполнен | Recursive: `20261104T132843Z-535e18db` → `20261104T133045Z-535e18db`, `reproducibility.metric_drift_pp=0.0`, `metrics_compared=682`, `tolerance_pp=0.5`, `within_tolerance=true`. Token: `20261104T132958Z-7d805ef3` → `20261104T133128Z-7d805ef3`, те же 0.0 / 682. Побитовый stub: `eval/tests/test_eval_smoke.py::test_two_runs_are_bitwise_reproducible_on_stub`. В реальных прогонах `stub_bitwise_equal=false` — сравнение HNSW-выдачи, не stub |
| AC-11 | Битый файл → код 0, `failed=1`, покрытие пересчитано | выполнен | `eval/tests/test_ac11_broken_corpus.py::test_broken_file_keeps_run_code_zero_and_recomputes_coverage` (CLI exit 0, ровно 1 запись в `failures.jsonl`, `failed_documents=1`, `documents=2`). Реальный корпус: `eval/results/20261103T115643Z-535e18db/run.json`: `failures_total=1`, `failed_documents=["330be406…"]`, при этом `indexed=5996`; warm-прогон `eval/results/20261104T132843Z-535e18db/run.json`: `failed_by_stage.extract=1`; `eval/datasets/local/failures.jsonl` содержит `ресурс бфо.docx` (`document_parse_error`) |

## AC-1: зафиксированный `degraded`

- Факт: **21 файл, 10 форматов из 14**; отсутствуют `csv`, `tsv`, `htm`, `xls`;
  ≥2 файла только у `pdf` (9) и `docx` (4) — `eval/datasets/local/manifest.json`.
- `coverage=degraded`, `degraded_reasons` перечисляет missing/thin форматы.
- `formats_covered=14` **недостижим** без новых файлов и решения по Docling (B-E1/B-E6);
  синтетические документы не создаются (REQ-1).
- Индексация при этом полная по доступному корпусу: `indexed` совпадает с `chunks_total`
  у обоих чанкеров (5996 и 5572).

## Примечание о cold→warm

Cold-индекс E3 (`20261103T115643Z-535e18db`) и warm-переиндексация E5
(`20261104T132821Z-535e18db`) дают разные HNSW-графы при одном `config_hash`:
hybrid Recall@10 0.700 (cold) против 0.720 (warm). Это приближённость HNSW
(RISK-6), а не дрейф кода; два warm-прогона на одном индексе дают drift 0.0 п.п.
по 682 метрикам (AC-10).
