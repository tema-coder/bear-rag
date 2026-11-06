"""Доменный контракт ``collection_config_hash`` (Приложение F)."""

from __future__ import annotations

import copy

import pytest

from bear.domain.config_hash import config_hash, hash16
from bear.domain.errors import ConfigurationError
from bear.tests.domain.test_retrieval import GOLDEN_CONFIG, GOLDEN_HASH


def test_config_hash_reexport_matches_golden() -> None:
    assert config_hash(GOLDEN_CONFIG) == GOLDEN_HASH


def test_config_hash_is_stable_for_key_order_and_not_mutating() -> None:
    snapshot = copy.deepcopy(GOLDEN_CONFIG)
    reordered = dict(reversed(list(GOLDEN_CONFIG.items())))
    assert config_hash(reordered) == GOLDEN_HASH
    assert GOLDEN_CONFIG == snapshot


def test_model_or_parameter_change_changes_hash() -> None:
    changed = copy.deepcopy(GOLDEN_CONFIG)
    changed["dense"]["id"] = "minilm-l6-v2"  # type: ignore[index]
    assert config_hash(changed) != GOLDEN_HASH

    changed = copy.deepcopy(GOLDEN_CONFIG)
    changed["chunker"]["chunk_size"] = 400  # type: ignore[index]
    assert config_hash(changed) != GOLDEN_HASH


def test_hash16_returns_prefix() -> None:
    assert hash16(GOLDEN_HASH) == GOLDEN_HASH[:16]
    with pytest.raises(ConfigurationError):
        hash16("too-short")
