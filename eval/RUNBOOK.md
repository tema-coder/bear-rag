# Eval runbook

## RuBQ 2.0 baseline: cold/warm run (E4-T2 / E4-T2b)

Машина 14 GiB; cold-прогон дважды убивался OOM-killer при `anon-rss ≈ 6.6 GB`.
Поэтому прогон идёт с ленивыми провайдерами, дисковыми dense/sparse-кэшами,
стриминговым upsert и memory-guard-ом (`VmHWM ≥ 7000 MB` → остановка с
диагностикой, без OOM-killer).

### Переменные окружения

Экспортируются **до** запуска (важно для glibc и первого импорта torch):

```bash
export MALLOC_ARENA_MAX=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

CLI дублирует их через `os.environ.setdefault` и печатает в лог строкой
`eval rubq env: ...`; значения попадают в `run.json → rubq.memory_env`.

### Запуск (фон, без блокировки сессии)

```bash
setsid nohup env MALLOC_ARENA_MAX=2 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/artemi/project/RAG/.venv/bin/python -m eval rubq run --rebuild \
  > eval/results/rubq_run.log 2>&1 < /dev/null &
```

Опрос (foreground ≤ 2 мин на шаг):

```bash
sleep 120; tail -5 eval/results/rubq_run.log
```

### Кэши

- `eval/.cache/rubq_dense_<key>.npy` + `.json` — dense-векторы (memmap,
  возобновление по пачкам). При полном кэше torch **не импортируется**.
- `eval/.cache/rubq_sparse_<key>.npz` + `.json` — sparse-векторы
  (`indices`/`values`/`offsets`, без списка `SparseVector`). Возобновление —
  шарды `rubq_sparse_<key>.<start>.npz`, после завершения сливаются в один
  `.npz`.
- Ключи: `sha256(subset_sha256 + revision + max_tokens...)`; смена модели
  или лимитов даёт новый ключ и полный пересчёт.

### Проверки после прогона

```bash
# warm-повтор: indexed=0, коллекция не пересоздаётся
/home/artemi/project/RAG/.venv/bin/python -m eval rubq run
```

- `eval/results/<run_id>/run.json → rubq`: метрики, CI95, `indexed`,
  `cold_duration_s`, `dense_source`/`sparse_source`, `peak_rss_mb`.
- Коллекция E3 `rag_eval_<64hex>` и `rag_dev` не трогаются: `--rebuild`
  удаляет только `rag_eval_rubq_<8>_<8>`.

## Правило: одно имя модели = одни веса (E5-T0b)

Числа отчёта сопоставляются с конкретными файлами весов, поэтому имя модели
в `Settings` — это **контракт**: под одним именем всегда одни и те же веса.

- **Нельзя подменять веса под тем же именем.** Не перекачивать `main` в
  существующий HF-кэш «поверх» и не подменять файлы снапшота вручную: иначе
  `config_hash` не изменится, а числа будут получены на других весах.
- **Новая версия — новое имя или явная ревизия.** Либо
  `EMBEDDING_MODEL_NAME=<org>/<new-name>`, либо `EMBEDDING_REVISION=<commit-sha>`
  (для sparse — `SPARSE_MODEL_NAME`/`SPARSE_REVISION`).
- **После смены** `config_hash` меняется → `python -m eval index` создаёт
  **новую** коллекцию `rag_eval_<config_hash>`. Старую коллекцию не удалять:
  она нужна для сравнения; `--cleanup` (и `collection delete`) — только
  осознанно, после сохранения артефактов.
- **Как проверить, чем получены числа:** поле `weights` в `run.json`
  (`embedding`/`sparse`: `model`, `snapshot`, `revision_ref`, `files`,
  `weights_sha256`) или секция «Веса моделей» в `report.md`. Значения
  считаются офлайн по локальному HF-кэшу (`eval/weights.py`); при отсутствии
  кэша печатается «н/д», прогон не падает.

Проверить отпечаток вручную:

```bash
/home/artemi/project/RAG/.venv/bin/python - <<'PY'
from eval.weights import weights_fingerprint
from rag_parser.core.config import Settings
s = Settings()
print(weights_fingerprint(str(s.EMBEDDING_MODEL_NAME)))
print(weights_fingerprint(str(s.SPARSE_MODEL_NAME)))
PY
```
