# Semantic-абляция 20261104T083725Z-0e00bdc8

**REQ-20: semantic-чанкинг — абляция, не прод-конфиг**

## Параметры

| Параметр | Значение |
|---|---|
| chunker | semantic |
| chunker_version | 2 |
| chunk_size (cap) | 200 |
| overlap | 0 |
| threshold (percentile) | 0.500000 |
| threshold_semantics | percentile_of_local_minima |
| similarity_window | 3 |
| min_sentences_per_chunk | 2 |
| embedder_model | Qwen/Qwen3-Embedding-0.6B |
| embedder_revision | н/д |
| collection | rag_eval_0e00bdc8ada7f97f2e555921197f908596e849e6821f83adaae502c7bdb97e0f |

## Корпус

| Параметр | Значение |
|---|---|
| Документов | 5 |
| Проиндексировано документов | 5 |
| Чанков | 798 |
| Средний размер, токенов | 141.340000 |
| Максимум, токенов | 512 |
| Чанков сверх cap | 16 |
| Чанков пересекают заголовок | 99 |
| Вопросов | 25 |

## Метрики retrieval

| Метрика | hybrid | dense_only |
|---|---|---|
| recall@10 | 0.760000 | 0.800000 |
| ndcg@10 | 0.277400 | 0.259469 |
| mrr@10 | 0.400000 | 0.393667 |

## Стоимость и воспроизводимость

| Параметр | Значение |
|---|---|
| cold | да |
| cold_duration_s | 490.697000 |
| chunking_duration_s | 861.162000 |
| boundary_texts_total | 9184 |
| embedding_vectors_total | 2786 |
| determinism | {'repeats': 2, 'documents_checked': 1, 'identical': True, 'embeddings_cache': True} |
| failures_total | 0 |

Полные журналы: `index/run.json`, `retrieval/run.json`, `retrieval/per_query.jsonl`, `retrieval/metrics.csv`.
