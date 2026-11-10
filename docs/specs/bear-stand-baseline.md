# BEAR stand — baseline состояния (S0-T1, обновлено S0-T2)

**Дата снимка:** 2026-11-06 (обновление S0-T2 — 2026-11-10)
**Ветка:** `feat/bear-stand/S0-T1` (база `feat/rag-eval-benchmark/E7-T5`, коммит `23ceace`)
**Окружение:** единое `/home/artemi/project/RAG/.venv/bin/python` (Python 3.12.14),
`qdrant-client 1.20.0`, `pytest 8.3.3`, `pytest-cov 7.1.0`, `PyYAML 6.0.3`,
`docling 2.143.1`, `easyocr 1.7.2`, `img2pdf 0.6.3`. Отдельного venv на
Python 3.10 больше нет.
**Режим:** только read-only. `--apply` не выполнялся, ничего не удалено.

## 1. Qdrant

Инвентаризация получена командой (dry-run — режим по умолчанию):

```bash
env -u QDRANT_API_KEY /home/artemi/project/RAG/.venv/bin/python \
  -m stand.scripts.reset_state --dry-run \
  --qdrant-url http://127.0.0.1:6333
```

| Коллекция | Точек | Dense | Sparse | Action (dry-run) |
|---|---:|---|---|---|
| `rag_eval_0e00bdc8ada7f97f2e555921197f908596e849e6821f83adaae502c7bdb97e0f` | 798 | `dense` (1024, Cosine) | `sparse` | delete |
| `rag_eval_51983a78a04fb4801d5d0793362abbee5f0718eba786b602d4a573d338b5bb73` | 5 996 | `dense` (1024, Cosine) | `sparse` | delete |
| `rag_eval_535e18dbb349ec76217a1069d94f133c406e4bff94517a388b2ba598d9bc5937` | 5 996 | `dense` (1024, Cosine) | `sparse` | delete |
| `rag_eval_7d805ef3ea4f421a192dd8f99dcb2888d507da628b9faa414a39d338c076884e` | 5 572 | `dense` (1024, Cosine) | `sparse` | delete |
| `rag_eval_ddb0157abb8e91f7e49627b015a1e643cab4a7efdbb941a061baed320c380654` | 5 996 | `dense` (1024, Cosine) | `sparse` | delete |
| `rag_eval_rubq_392aa686_2773c50d` | 5 000 | `dense` (1024, Cosine) | `sparse` | delete |
| `rag_eval_rubq_7d1949bc_2773c50d` | 5 000 | `dense` (1024, Cosine) | `sparse` | delete |
| `rag_eval_rubq_9bd9b3df_2773c50d` | 5 000 | `dense` (1024, Cosine) | `sparse` | delete |
| **Итого** | **39 358** | | | **8 к удалению** |

Наблюдения:

- Коллекций `rag_eval_*` — 8; `rag_dev` отсутствует; прод-коллекций `rag_<hash>` нет.
- Фактическое число точек — **39 358** (`count(exact=True)`), тогда как ТЗ/`specs/context-summary.md`
  фиксировали **35 358** на 2026-11-06. Расхождение **+4 000** (вероятно, догрузка двух коллекций
  по 2 000 точек после снятия цифры в ТЗ). Скрипт печатает фактическое значение из Qdrant;
  AC-1 по смыслу выполнен (8 коллекций, dry-run ничего не удаляет), число в ТЗ требует сверки владельцем.
- Проверка защиты `rag_dev`:

  ```bash
  env -u QDRANT_API_KEY /home/artemi/project/RAG/.venv/bin/python \
    -m stand.scripts.reset_state --prefix rag_eval_ --keep rag_dev
  ```

  Вывод: `TOTAL collections=8 points=39358 to_delete=8`; строки `rag_dev` нет (коллекция отсутствует),
  ни одна коллекция не помечена `keep`, потому что все 8 совпадают с `rag_eval_`. Если `rag_dev`
  появится, `--keep rag_dev` (дефолт) защитит её: это покрыто unit-тестом.

## 2. Локальные веса моделей

Отчёт (read-only):

```bash
env -u QDRANT_API_KEY /home/artemi/project/RAG/.venv/bin/python \
  -m stand.scripts.reset_state --hf-report
```

| Артефакт | Размер |
|---|---:|
| `milco_300m/` | 1.3 G |
| `milco_650m/` | 2.3 G |
| `milco-650m.zip` | 2.1 G |
| HF-кэш `~/.cache/huggingface/hub` (всего) | 7.1 G |
| — `blobs/` (общее хранилище) | 4.2 G |
| — `models--Qwen--Qwen3-Embedding-0.6B` | 1.2 G |
| — `models--Qwen--Qwen3-Reranker-0.6B` | 1.2 G |
| — `models--opensearch-project--opensearch-neural-sparse-encoding-multilingual-v1` | 650 M |
| — `models--tokiers--cl100k` | 6.7 M |
| — `models--openai-community--gpt2` | 4.5 M |
| — `models--opendatalab--MinerU2.5-Pro-2604-1.2B` | 4.4 M |
| — `models--sentence-transformers--all-MiniLM-L6-v2` | 772 K |
| — `models--docling-project--docling-layout-heron` | 152 K |
| — `models--docling-project--docling-models` | 108 K |
| — `models--Alibaba-NLP--new-impl` | 100 K |
| — `models--Alibaba-NLP--gte-multilingual-base` | 60 K |
| — `models--SeerRay-Lab--Xiaomi-OCR-0`, `models--xiaomi-research--Xiaomi-OCR-0` | по 52 K |
| — `models--datalab-to--surya-ocr-2-gguf` | 40 K |
| — `models--dedoc--paragraph_classifier` | 20 K |
| — `models--jinzhenj--MinerU2.5-Pro-2605-1.2B-GGUF`, `models--opendatalab--MinerU-4_models_onnx` | по 12 K |

Всего в HF-кэше 17 каталогов `models--*`. Часть каталогов содержит только метаданные/частичные
загрузки (12–152 K) — это нормально для baseline, удаление весов в S0-T1 не выполнялось.

## 3. Baseline тестов

`pytest.ini` не задаёт `testpaths`, поэтому запуск из корня `pytest -m "not integration"`
подхватывает служебные `temp/*.py` и падает на collection error (`temp/gpu_test.py`,
`temp/load_test.py`). Рабочая команда — с явными каталогами тестов:

```bash
/home/artemi/project/RAG/.venv/bin/python -m pytest rag_parser/tests stand/tests \
  -q -m "not integration"
```

Результат на 2026-11-10 (обновлено в S0-T2 после установки docling в 3.12):

`pytest rag_parser/tests -q -m "not integration"`:

```text
3 failed, 1805 passed, 11 skipped, 20 deselected, 35 warnings
```

`pytest bear/tests stand/tests -q -m "not integration"`:

```text
520 passed, 1 skipped
```

`pytest stand/tests bear/tests -q -m stand_smoke`:

```text
20 passed
```

- Единственное окружение — `/home/artemi/project/RAG/.venv` (Python 3.12.14,
  `docling==2.143.1`, `easyocr==1.7.2`, `img2pdf==0.6.3`).
- 3 падения — **предсуществующие** и не связаны с S0-T1/S0-T2:
  `test_format_parity[gost_report.pdf]` — Docling извлекает 10 таблиц против
  эталонных 9. Воспроизводится и на 2.143.1; на 2.149 падений больше (9).
  Эталон не подгонялся.
- 11 skipped, 20 deselected (`integration`).

## 4. Воспроизведение

```bash
# Qdrant (read-only)
env -u QDRANT_API_KEY /home/artemi/project/RAG/.venv/bin/python \
  -m stand.scripts.reset_state --dry-run --qdrant-url http://127.0.0.1:6333

# Веса (read-only)
env -u QDRANT_API_KEY /home/artemi/project/RAG/.venv/bin/python \
  -m stand.scripts.reset_state --hf-report

# Offline-тесты скрипта + coverage
/home/artemi/project/RAG/.venv/bin/python -m pytest stand/tests -q \
  --cov=stand.scripts.reset_state --cov-report=term-missing
# 15 passed, coverage 88%
```

Удаление не выполнялось. `--apply`, `--delete-runs`, `--delete-model` требуют отдельного
решения владельца.
