"""Pure-тесты манифеста → опций UI, config_hash и имени коллекции (S4-T1)."""

from __future__ import annotations

from uuid import UUID

import pytest

from bear.domain.enums import ModelRole
from bear.domain.errors import ConfigurationError
from bear.infrastructure.config import BearSettings
from bear.infrastructure.models.manifest import ModelManifest
from stand.models import (
    collection_name,
    config_hash_value,
    config_payload,
    default_config,
    manifest_options,
    resolve_config,
    run_id_for,
    select_option,
    selectable_options,
)
from stand.state import StandConfig


def test_options_mark_available_enabled_and_loaded(manifest):
    options = manifest_options(manifest)
    dense = {option.id: option for option in options[ModelRole.DENSE]}

    assert dense["dense-ok"].selectable
    assert not dense["dense-missing"].available
    assert "недоступ" in dense["dense-missing"].reason
    assert not dense["dense-disabled"].enabled
    assert "отключена" in dense["dense-disabled"].reason
    assert {item.id for item in selectable_options(options[ModelRole.DENSE])} == {
        "dense-ok",
        "dense-alt",
    }
    assert all("⛔" in option.label for option in dense.values() if not option.selectable)


def test_select_option_rejects_unavailable_and_unknown(manifest):
    options = manifest_options(manifest)[ModelRole.DENSE]
    assert select_option(options, "dense-ok").id == "dense-ok"
    with pytest.raises(ConfigurationError, match="недоступна"):
        select_option(options, "dense-missing")
    with pytest.raises(ConfigurationError, match="отключена"):
        select_option(options, "dense-disabled")
    with pytest.raises(ConfigurationError, match="неизвестная"):
        select_option(options, "nope")


def test_default_config_falls_back_to_available_models(manifest):
    settings = BearSettings(profile="stand", acl_mode="allow_all")
    config = default_config(manifest, settings)
    assert config.dense_model_id == "dense-ok"
    assert config.sparse_model_id == "sparse-ok"
    assert config.rerank_model_id == "rerank-ok"
    assert config.chunking_strategy == "recursive"


def test_config_hash_is_deterministic_and_changes_with_any_field(manifest, config):
    first = config_hash_value(config, manifest, parser="rag_parser@test")
    second = config_hash_value(config, manifest, parser="rag_parser@test")
    assert first == second
    assert len(first) == 64

    changed = config.merge(dense_model_id="dense-alt")
    assert config_hash_value(changed, manifest, parser="rag_parser@test") != first

    changed_chunk = config.merge(chunk_size=100)
    assert config_hash_value(changed_chunk, manifest, parser="rag_parser@test") != first


def test_collection_and_run_id_are_derived_from_hash(manifest, config):
    resolution = resolve_config(config, manifest, parser="rag_parser@test")
    assert resolution.collection == f"rag_stand_{resolution.config_hash[:16]}"
    assert collection_name(resolution.config_hash) == resolution.collection
    assert UUID(resolution.run_id)
    assert resolution.run_id == run_id_for(resolution.config_hash)
    assert resolution.run_id != run_id_for("0" * 64)


def test_payload_matches_appendix_f_shape(manifest, config):
    payload = config_payload(config, manifest, parser="rag_parser@test")
    assert payload["schema_version"] == 1
    assert payload["parser_version"] == "rag_parser@test"
    assert payload["chunker"]["strategy"] == "recursive"
    assert payload["chunker"]["breadcrumb_max_depth"] == 2
    assert payload["payload_schema_version"] == 1
    assert payload["dense"]["id"] == "dense-ok"
    assert payload["sparse"]["id"] == "sparse-ok"
    assert "rerank" not in payload
    assert config.rerank_model_id not in str(payload)


def test_resolve_config_rejects_unavailable(manifest, config):
    unavailable = config.merge(dense_model_id="dense-missing")
    with pytest.raises(ConfigurationError, match="not available"):
        resolve_config(unavailable, manifest)
    resolution = resolve_config(unavailable, manifest, require_available=False)
    assert resolution.dense.id == "dense-missing"


def test_default_config_without_available_role_raises(manifest):
    only_bad = ModelManifest(
        schema_version=1,
        models=(
            manifest.get("dense-missing"),
            manifest.get("dense-disabled"),
            manifest.get("sparse-ok"),
            manifest.get("rerank-ok"),
        ),
    )
    with pytest.raises(ConfigurationError, match="no available"):
        default_config(only_bad)


def test_stand_config_validation():
    with pytest.raises(ConfigurationError, match="overlap"):
        StandConfig("a", "b", chunk_size=10, overlap=10)
    with pytest.raises(ConfigurationError, match="chunking_strategy"):
        StandConfig("a", "b", chunking_strategy="magic")
    with pytest.raises(ConfigurationError, match="dense_model_id"):
        StandConfig("", "b")
