# stand — интерактивный стенд BEAR

`stand/` — Streamlit-приложение для проверки пайплайна: конфигурация моделей и
чанкинга, загрузка/разбор, индексация в Qdrant, гибридный поиск с диагностикой,
прогоны и экспорт. Стенд не пишет в PostgreSQL/MinIO/Redis; состояние живёт в
`stand/runs/<run_id>/`.

Полная инструкция: [`docs/specs/bear-stand-runbook.md`](../docs/specs/bear-stand-runbook.md).

## Быстрый старт

```bash
cd /home/artemi/project/RAG/RAG_VERSION_1
source /home/artemi/project/RAG/.venv/bin/activate

# Qdrant
deploy/scripts/qdrant.sh up
PYTHON="$(command -v python)" deploy/scripts/qdrant.sh status

# окружение
cp deploy/bear/.env.example deploy/bear/.env
set -a
. deploy/bear/.env
set +a
export BEAR_PROFILE=stand
export BEAR_MODELS_MANIFEST=configs/models.yaml
export BEAR_QDRANT_URL=http://127.0.0.1:6333
export QDRANT_URL=http://127.0.0.1:6333

# модели и первый запуск
python -m stand.scripts.reset_state --hf-report
streamlit run stand/app.py
```

Откройте URL из вывода Streamlit (обычно `http://localhost:8501`).

## Страницы

| Страница | Что показывает |
|---|---|
| Home | активный run, `config_hash`, коллекция, точки, чанки, модели |
| Upload | выбор моделей/чанкинга, загрузка и разбор |
| Chunking | Markdown, чанки, `text_for_embedding`, таблицы, дерево, метаданные |
| Index | индексация/переиндексация, `stats`, распределение `block_type` |
| Chat | ветки dense/sparse, RRF, кандидаты реранка, top-k детей, родители, тайминги |
| Runs | прогоны, сравнение, экспорт `run.json`/`report.md` |

Смена модели или параметра чанкинга меняет `config_hash` и создаёт новую
коллекцию `rag_stand_<hash16>`; старый run остаётся в `Runs`.

## Модели, устройство и память

- `BEAR_MODEL_DEVICE=auto|cpu|cuda` (по умолчанию `auto`) задаёт устройство
  локальных моделей; невалидное значение — `ConfigurationError`.
- CPU-режим для машин без достаточной GPU-памяти:

  ```bash
  BEAR_MODEL_DEVICE=cpu streamlit run stand/app.py
  ```

- Граф сервисов кэшируется в `st.session_state` по `(config_hash, run_id)`:
  rerun страницы не создаёт второй `ModelResolver`. При смене конфигурации или
  run старый resolver выгружается (`unload_all`, `gc`, `torch.cuda.empty_cache`)
  **до** загрузки новых моделей — это защита от CUDA OOM на 6-ГБ GPU.
- «Выгрузить модели» в боковой панели освобождает память и сбрасывает кэш графа.
  При OOM стенд показывает короткую подсказку: выгрузить модели, взять меньшую
  dense-модель (`minilm-l6-v2`), отключить rerank или запустить с
  `BEAR_MODEL_DEVICE=cpu`.

## Тесты и очистка

```bash
python -m pytest stand/tests -q
python -m pytest bear/tests stand/tests -m stand_smoke -q

# инвентаризация без удаления
python -m stand.scripts.reset_state --dry-run
# удаление только экспериментальных коллекций (неинтерактивно)
python -m stand.scripts.reset_state --apply --yes --prefix rag_eval_ --prefix rag_stand_
```

`--apply` требует `--yes` или интерактивного подтверждения. `rag_dev` и
прод-коллекции `rag_<hash>` по умолчанию не трогаются.
