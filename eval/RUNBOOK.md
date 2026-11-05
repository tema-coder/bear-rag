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

## MILCO offline remote-code (E7-T1b)

MILCO-300m объявляет `model_type="new"` и `auto_map` на `Alibaba-NLP/new-impl`
(+ конфиг `Alibaba-NLP/gte-multilingual-base`). Без этих файлов в HF-кэше
preflight пишет `status="unavailable"`, `reason="missing_offline_remote_code"`.

**Сеть в eval-прогоне запрещена.** Скачивание — разовая ручная операция
владельца, выполняется вне eval-контура; в коде `eval/` сетевых вызовов нет.

Восстанавливаемые файлы (ревизии фиксированы):

| Репозиторий | Ревизия | Файл | sha256 |
|---|---|---|---|
| `Alibaba-NLP/new-impl` | `40ced75c3017eb27626c9d4ea981bde21a2662f4` | `configuration.py` | `3411088045ffb8a9a0aa9936eae275896b39983a2ee5b08f091b44e6289e4fe4` |
| `Alibaba-NLP/new-impl` | `40ced75c3017eb27626c9d4ea981bde21a2662f4` | `modeling.py` | `374670b416fcc82f081c9cd28b5fd61c2bd91bbe18eb4798fcc48a81f9c250a0` |
| `Alibaba-NLP/gte-multilingual-base` | `9bbca17d9273fd0d03d5725c7a4b0f6b45142062` | `config.json` | `711bdc81365fc25d30533cf05b9fdf588e5ba01f18540fbbb1307d787597a313` |

Куда: стандартный hub-кэш `~/.cache/huggingface/hub` (или `HF_HOME/hub`,
`HUGGINGFACE_HUB_CACHE`). Пример ручного скачивания (один раз, не в eval):

```bash
huggingface-cli download Alibaba-NLP/new-impl \
  --revision 40ced75c3017eb27626c9d4ea981bde21a2662f4 \
  --include configuration.py --include modeling.py
huggingface-cli download Alibaba-NLP/gte-multilingual-base \
  --revision 9bbca17d9273fd0d03d5725c7a4b0f6b45142062 --include config.json
```

Проверка (read-only, без сети):

```bash
/home/artemi/project/RAG/.venv/bin/python - <<'PY'
from eval.harness.milco_offline_check import check_offline_remote_code
print(check_offline_remote_code("300m"))
PY
```

Ожидаемо: `ok=True`, три записи с `present=True`, `sha256_ok=True`. Затем
`python -m eval milco preflight --model 300m`. Подробности и метрики —
`docs/research/10-milco-preflight.md`, раздел «300m: offline remote-code».
