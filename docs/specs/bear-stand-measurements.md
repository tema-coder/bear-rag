# Замеры стенда BEAR и прод-среза

**Статус:** template · заполняется после приёмки S5-T2
**ТЗ:** `docs/specs/bear-stand-and-retrieval.md` (REQ-D6, раздел 3 «Нефункциональные требования»)
**Runbook:** `docs/specs/bear-stand-runbook.md`
**Источники:** `stand/reports/acceptance-<date>.json` / `.md`, `stand/runs/<run_id>/run.json`,
`psutil`, `nvidia-smi`, Qdrant collection info.

> Числа ниже — **места для заполнения**, а не результаты. Не подставляйте
> ожидаемые значения: фиксируйте только фактический вывод прогона.
> Жёстких числовых гейтов нет (решение владельца): превышение — наблюдение,
> а не провал AC.

---

## 1. Метаданные прогона

| Поле | Значение |
|---|---|
| Дата и время (UTC) | `TBD` |
| Ветка / commit | `TBD` |
| Профиль | `stand` / `dev` / `prod` |
| Хост / CPU | `TBD` |
| RAM, GiB | `TBD` |
| GPU / VRAM, GiB | `TBD` / `n/a` |
| Python | `TBD` |
| torch / transformers / sentence-transformers | `TBD` |
| Qdrant | `TBD` (версия/URL) |
| Dense-модель | `TBD` |
| Sparse-модель | `TBD` |
| Rerank-модель | `TBD` |
| Чанкинг | `TBD` (`strategy`, `chunk_size`, `overlap`, `threshold`) |
| `config_hash` | `TBD` |
| Коллекция | `TBD` (`rag_stand_<hash16>`) |
| Набор документов | `TBD` (имена/форматы/размеры) |
| Число запросов | `TBD` (для p50/p95 — не меньше 10) |

---

## 2. Матрица по форматам

Заполняется из `stand/reports/acceptance-<date>.json`. Для каждого формата —
статус и причина, если `degraded`/`skipped`. Времена — миллисекунды.

| Формат | Расширения | Статус | Причина/владелец | Chunks | Points | parse p50 | parse p95 | chunk p50 | chunk p95 | embed p50 | embed p95 | index p50 | index p95 | search p50 | search p95 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DOCX | `.docx` | `TBD` | | | | | | | | | | | | | |
| DOC | `.doc` | `TBD` | | | | | | | | | | | | | |
| ODT | `.odt` | `TBD` | | | | | | | | | | | | | |
| RTF | `.rtf` | `TBD` | | | | | | | | | | | | | |
| XLSX | `.xlsx` | `TBD` | | | | | | | | | | | | | |
| XLS | `.xls` | `TBD` | | | | | | | | | | | | | |
| CSV | `.csv` | `TBD` | | | | | | | | | | | | | |
| TSV | `.tsv` | `TBD` | | | | | | | | | | | | | |
| PDF | `.pdf` | `TBD` | | | | | | | | | | | | | |
| PNG | `.png` | `TBD` | | | | | | | | | | | | | |
| JPG | `.jpg` | `TBD` | | | | | | | | | | | | | |
| JPEG | `.jpeg` | `TBD` | | | | | | | | | | | | | |
| HTML | `.html` | `TBD` | | | | | | | | | | | | | |
| HTM | `.htm` | `TBD` | | | | | | | | | | | | | |
| TXT | `.txt` | `TBD` | | | | | | | | | | | | | |
| XML | `.xml` | `TBD` | | | | | | | | | | | | | |
| MD | `.md` | `TBD` | | | | | | | | | | | | | |

Пояснения к колонкам:

- `parse p50/p95` — разбор файла (Dedoc/Docling), без чанкинга;
- `chunk p50/p95` — `HybridRagChunker` + маппинг в `Chunk`;
- `embed p50/p95` — dense+sparse кодирование чанков. Если acceptance-скрипт
  не разделяет этап, замерьте отдельным прогоном и укажите методику в
  примечании; не выдумывайте число;
- `index p50/p95` — upsert в Qdrant;
- `search p50/p95` — полный поиск (embedding + ANN + RRF + rerank + parents).

`degraded` допустим только с причиной и владельцем (`docling`, `libreoffice`,
`fixture`, `operator`). `skipped` — только с причиной (нет фикстуры, флаг
`--skip-images`).

---

## 3. Модели: холодная загрузка и warm-поиск

Холодная загрузка **не входит** в latency поиска; фиксируйте отдельно.

| Роль | Модель | Устройство | dtype | Cold load, ms | RSS после загрузки, MiB | VRAM после загрузки, MiB |
|---|---|---|---|---:|---:|---:|
| dense | `TBD` | CPU/GPU | `TBD` | | | |
| sparse | `TBD` | CPU/GPU | `TBD` | | | |
| rerank | `TBD` | CPU/GPU | `TBD` | | | |
| все роли | — | — | — | — | | |

Warm-поиск (после прогрева, без холодной загрузки):

| Запрос | top_k | prefetch | rerank_candidates | embedding_ms | sparse_ms | dense_search_ms | sparse_search_ms | fusion_ms | rerank_ms | parent_ms | total_ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `TBD` | 10 | 50 | 20 | | | | | | | | |
| `TBD` | 10 | 50 | 20 | | | | | | | | |
| … | | | | | | | | | | | | |

Сводка по 10+ запросам:

| Метрика | p50, ms | p95, ms | max, ms |
|---|---:|---:|---:|
| `total_ms` | | | |
| `embedding_ms` | | | |
| `sparse_ms` | | | |
| `dense_search_ms` | | | |
| `sparse_search_ms` | | | |
| `fusion_ms` | | | |
| `rerank_ms` | | | |
| `parent_ms` | | | |

Проверка: `total_ms ≥ max(остальных)`; при `use_rerank=false`
`rerank_ms=0`, `rerank_score=None`.

---

## 4. Память и масштаб

### 4.1. RSS/VRAM

| Сценарий | RSS peak, MiB | VRAM peak, MiB | Комментарий |
|---|---:|---:|---|
| пустой процесс | | | |
| после загрузки dense | | | |
| после загрузки dense+sparse | | | |
| после загрузки всех трёх моделей | | | |
| индексация N чанков | | | |
| 20 параллельных поисков | | | |

Методика: `psutil.Process().memory_info().rss` для RSS; `nvidia-smi
--query-gpu=memory.used --format=csv` для VRAM. Для 20 параллельных поисков
укажите, использовался ли `asyncio.gather` и сколько было ошибок/таймаутов.

### 4.2. Размеры коллекций

| Коллекция | Points | Dense vectors | Sparse vectors | Размер, MiB | Комментарий |
|---|---:|---|---|---:|---|
| `rag_stand_<hash16>` | | `dense` | `sparse` | | |
| `rag_<hash16>` (prod) | | `dense` | `sparse` | | |

Источник: Qdrant collection info или `python -m stand.scripts.reset_state
--dry-run` (печатает `points`, `vectors`, `sparse`; размер в MiB при необходимости
снимите средствами Qdrant/`du` для локального стораджа).

### 4.3. Нагрузка

| Сценарий | Точек | Параллельных поисков | Успешно | Ошибок | p50 `total_ms` | p95 `total_ms` |
|---|---:|---:|---:|---:|---:|---:|
| baseline | | 1 | | | | |
| scale | до 100 000 | 20 | | | | |

Scale-прогон — замер, не гейт. Синтетические точки не должны попадать в
прод-коллекции; используйте отдельный префикс и удалите его после замера.

---

## 5. Воспроизводимость

| Проверка | Результат |
|---|---|
| Два прогона с одним `config_hash` | hash совпал: `да/нет` |
| Top-k при одном конфиге | совпал: `да/нет` |
| `stats.points == len(chunks)` | `да/нет` |
| Повторная индексация не растит `points` | `да/нет` |
| `reset_state --dry-run` ничего не удалил | `да/нет` |

---

## 6. Наблюдения и отклонения

| # | Наблюдение | Влияние | Решение/владелец |
|---|---|---|---|
| 1 | `TBD` | | |
| 2 | `TBD` | | |

Примеры наблюдений: `docling` не установлен → PDF `degraded`; LibreOffice
отсутствует → `.doc/.odt/.rtf/.xls` `degraded`; torch собран под CUDA, а не CPU;
RSS выше ожидаемого при загрузке двух dense-моделей.

---

## 7. Итог

- [ ] Матрица содержит все 17 расширений (14 форматов).
- [ ] Для каждого `degraded`/`skipped` указаны причина и владелец.
- [ ] p50/p95 посчитаны по 10+ запросам.
- [ ] RSS/VRAM зафиксированы для всех загруженных моделей.
- [ ] Размеры коллекций записаны.
- [ ] Наблюдения внесены, секреты/токены в отчёт не попали.
- [ ] Отчёт приложен к S5-T2.
