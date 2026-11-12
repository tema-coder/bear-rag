# Вендоренный BPE-файл `tiktoken` (`cl100k_base`)

Здесь лежит **точная копия** BPE-таблицы, которую `tiktoken` скачал бы из
сети. Файл закоммичен, чтобы semantic-чанкинг работал в закрытом контуре
без egress (M-01 из `docs/security-reports/security-I5-T5.md`, REQ-24).

## Происхождение

| Параметр | Значение |
|---|---|
| Источник | `https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken` |
| Проект | [`openai/tiktoken`](https://github.com/openai/tiktoken) |
| Лицензия | MIT (см. репозиторий `openai/tiktoken`) |
| Имя файла | `9b5ad71b2ce5302211f9c61530b329a4922fc6a4` = `sha1(url)` — так файл ищется в кэше `tiktoken` |
| Размер | 1 681 126 байт |
| SHA-256 | `223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7` (совпадает с `expected_hash` в `tiktoken_ext.openai_public.cl100k_base`) |

## Как используется

`rag_parser/core/tokenization.py::ensure_encoding` ищет файл кэша в
порядке `TIKTOKEN_CACHE_DIR` → `DATA_GYM_CACHE_DIR` → этот каталог. Найденный
файл **сначала** сверяется по `sha256` (`VENDORED_SHA256` в
`core/tokenization.py`): при несовпадении поднимается `ModelUnavailableError`
(«vendored tiktoken BPE is corrupted»), файл не удаляется и сеть не
используется (L-06). Только после успешной сверки `TIKTOKEN_CACHE_DIR` (при
необходимости) указывается на его каталог и `tiktoken.get_encoding()` читает
BPE локально, без сети. Если файла нет нигде и `TIKTOKEN_ALLOW_DOWNLOAD != 1`,
поднимается `ModelUnavailableError` с фиксированным текстом.

CRLF-конверсия для этого каталога запрещена корневым `.gitattributes`
(`rag_parser/chunkers/data/tiktoken/* -text`, `*.tiktoken -text`): иначе
checkout с `core.autocrlf=true` изменил бы `sha256`.

## Обновление

Файл меняется **только вместе** с изменением кодировки
(`ENCODING_URLS["cl100k_base"]`/`ENCODING_NAME`): новое имя = `sha1(нового
URL)`, старый файл удаляется. Целостность проверяет сам `tiktoken`
(`expected_hash`) при загрузке.
