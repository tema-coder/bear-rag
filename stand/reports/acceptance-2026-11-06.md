# Приёмка форматов — 2026-11-06

- **config_hash:** `d93a233f64b1d3d1d348a79716fd88496fb164c7caa84cdf77f29717be16f4b8`
- **collection:** `rag_stand_d93a233f64b1d3d1`
- **run_id:** `6038edfc-5e3a-50ff-89e8-67526832008b`
- **dense / sparse:** `stub` / `lexical`
- **чанкинг:** `recursive` (chunk_size=200, overlap=50)
- **флаги:** all_formats=true, skip_images=false, no_index=false, stub_models=true
- **сгенерирован:** 2026-11-06T15:41:46.211695+00:00

## Сводка

| status | count |
|---|---|
| ok | 13 |
| degraded | 4 |
| skipped | 0 |
| **всего** | **17** |

## Матрица

| extension | status | reason | points | parse_ms | index_ms | search_ms |
|---|---|---|---|---|---|---|
| .docx | ok |  | 142 | 2180.7 | 13.7 | 1.7 |
| .doc | ok |  | 227 | 864.7 | 22.8 | 2.6 |
| .odt | ok |  | 227 | 1147.5 | 24.0 | 2.5 |
| .rtf | ok |  | 227 | 1134.1 | 23.2 | 2.3 |
| .xlsx | ok |  | 1000 | 760.7 | 180.0 | 12.1 |
| .xls | ok |  | 1000 | 798.2 | 176.3 | 12.5 |
| .csv | ok |  | 2 | 3.5 | 0.7 | 0.3 |
| .tsv | ok |  | 2 | 3.2 | 0.7 | 0.3 |
| .pdf | degraded | Docling недоступен/упал: ошибка разбора документа: Docling processing failed for <path>: Docling is not installed. Install with: pip install docling | 0 | 10.7 | — | — |
| .png | degraded | Docling недоступен/упал: ошибка разбора документа: Docling processing failed for <path>: img2pdf is not installed. Install with: pip install img2pdf | 0 | 0.4 | — | — |
| .jpg | degraded | Docling недоступен/упал: ошибка разбора документа: Docling processing failed for <path>: img2pdf is not installed. Install with: pip install img2pdf | 0 | 0.3 | — | — |
| .jpeg | degraded | Docling недоступен/упал: ошибка разбора документа: Docling processing failed for <path>: img2pdf is not installed. Install with: pip install img2pdf | 0 | 0.3 | — | — |
| .html | ok |  | 227 | 47.9 | 22.9 | 3.1 |
| .htm | ok |  | 3 | 3.1 | 0.7 | 0.3 |
| .txt | ok |  | 227 | 29.6 | 23.7 | 2.3 |
| .xml | ok |  | 221 | 30.7 | 23.6 | 2.3 |
| .md | ok |  | 225 | 92.6 | 23.1 | 2.4 |

## Причины degraded/skipped

- `.pdf` — **degraded** (docling): Docling недоступен/упал: ошибка разбора документа: Docling processing failed for <path>: Docling is not installed. Install with: pip install docling
- `.png` — **degraded** (docling): Docling недоступен/упал: ошибка разбора документа: Docling processing failed for <path>: img2pdf is not installed. Install with: pip install img2pdf
- `.jpg` — **degraded** (docling): Docling недоступен/упал: ошибка разбора документа: Docling processing failed for <path>: img2pdf is not installed. Install with: pip install img2pdf
- `.jpeg` — **degraded** (docling): Docling недоступен/упал: ошибка разбора документа: Docling processing failed for <path>: img2pdf is not installed. Install with: pip install img2pdf

## Детали по форматам

### `.docx` — ok

- чанков: 142, точек: 142
- block_type: table=16, text=126
- chunk_ms: 827.4
- search_p95_ms: 2.4
- запрос `годовой`: 4 результатов, 2.4 мс
- запрос `отчет`: 4 результатов, 1.7 мс
- запрос `акционерного`: 4 результатов, 1.6 мс

### `.doc` — ok

- чанков: 227, точек: 227
- block_type: table=45, text=182
- chunk_ms: 338.1
- search_p95_ms: 2.7
- запрос `техническому`: 4 результатов, 2.7 мс
- запрос `регулированию`: 4 результатов, 2.6 мс
- запрос `метрологии`: 5 результатов, 2.5 мс

### `.odt` — ok

- чанков: 227, точек: 227
- block_type: table=45, text=182
- chunk_ms: 379.5
- search_p95_ms: 2.9
- запрос `техническому`: 5 результатов, 2.9 мс
- запрос `регулированию`: 4 результатов, 2.5 мс
- запрос `метрологии`: 4 результатов, 2.4 мс

### `.rtf` — ok

- чанков: 227, точек: 227
- block_type: table=45, text=182
- chunk_ms: 344.5
- search_p95_ms: 2.4
- запрос `техническому`: 5 результатов, 2.4 мс
- запрос `регулированию`: 3 результатов, 2.3 мс
- запрос `метрологии`: 4 результатов, 2.3 мс

### `.xlsx` — ok

- чанков: 1000, точек: 1000
- block_type: table=1000
- chunk_ms: 614.6
- search_p95_ms: 12.4
- запрос `регистрационный`: 5 результатов, 12.4 мс
- запрос `номер`: 5 результатов, 12.1 мс
- запрос `дата`: 5 результатов, 11.7 мс

### `.xls` — ok

- чанков: 1000, точек: 1000
- block_type: table=1000
- chunk_ms: 543.5
- search_p95_ms: 13.6
- запрос `регистрационный`: 5 результатов, 12.5 мс
- запрос `номер`: 5 результатов, 11.4 мс
- запрос `дата`: 5 результатов, 13.6 мс

### `.csv` — ok

- чанков: 2, точек: 2
- block_type: table=2
- chunk_ms: 304.7
- search_p95_ms: 0.3
- запрос `query`: 2 результатов, 0.3 мс
- запрос `answer`: 2 результатов, 0.3 мс
- запрос `поиск`: 2 результатов, 0.3 мс

### `.tsv` — ok

- чанков: 2, точек: 2
- block_type: table=2
- chunk_ms: 298.7
- search_p95_ms: 0.3
- запрос `query`: 2 результатов, 0.3 мс
- запрос `answer`: 2 результатов, 0.3 мс
- запрос `поиск`: 2 результатов, 0.3 мс

### `.html` — ok

- чанков: 227, точек: 227
- block_type: table=45, text=182
- chunk_ms: 340.1
- search_p95_ms: 4.2
- запрос `техническому`: 5 результатов, 3.1 мс
- запрос `регулированию`: 3 результатов, 4.2 мс
- запрос `метрологии`: 5 результатов, 2.4 мс

### `.htm` — ok

- чанков: 3, точек: 3
- block_type: table=1, text=2
- chunk_ms: 304.4
- search_p95_ms: 0.4
- запрос `матрица`: 1 результатов, 0.4 мс
- запрос `форматов`: 1 результатов, 0.3 мс
- запрос `тестовый`: 1 результатов, 0.3 мс

### `.txt` — ok

- чанков: 227, точек: 227
- block_type: table=45, text=182
- chunk_ms: 339.6
- search_p95_ms: 2.5
- запрос `техническому`: 3 результатов, 2.5 мс
- запрос `регулированию`: 4 результатов, 2.3 мс
- запрос `метрологии`: 5 результатов, 2.3 мс

### `.xml` — ok

- чанков: 221, точек: 221
- block_type: table=45, text=176
- chunk_ms: 318.0
- search_p95_ms: 2.5
- запрос `гост`: 5 результатов, 2.5 мс
- запрос `99999`: 4 результатов, 2.3 мс
- запрос `2026`: 5 результатов, 2.3 мс

### `.md` — ok

- чанков: 225, точек: 225
- block_type: table=45, text=180
- chunk_ms: 347.8
- search_p95_ms: 2.7
- запрос `гост`: 5 результатов, 2.3 мс
- запрос `99999`: 5 результатов, 2.7 мс
- запрос `2026`: 4 результатов, 2.4 мс
