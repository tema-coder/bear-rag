"""Ввод-вывод артефактов харнесса: атомарные JSONL и JSON.

Импорт пакета не тянет тяжёлых зависимостей: только stdlib.
"""

from __future__ import annotations

from eval.io.jsonl import read_json, read_jsonl, write_json, write_jsonl

__all__ = ["read_json", "read_jsonl", "write_json", "write_jsonl"]
