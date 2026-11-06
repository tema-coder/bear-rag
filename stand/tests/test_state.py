"""Pure-тесты StandState и инвалидации конфигурации (REQ-S2/S15)."""

from __future__ import annotations

from uuid import uuid4

import pytest

from bear.domain.dto import IndexStats
from bear.domain.errors import ConfigurationError
from stand.state import (
    CONFIG_CHANGED_MESSAGE,
    SESSION_KEY,
    SearchRecord,
    StandDocument,
    StandState,
    append_history,
    clear_session_state,
    create_state,
    load_session_state,
    mark_indexed,
    mark_stale,
    state_from_record,
    state_to_record,
    store_session_state,
    with_chunks,
    with_config,
    with_document,
    with_run_id,
)


def test_create_state_has_stand_tenant_and_derived_ids(manifest, config):
    state = create_state(config, manifest)
    assert state.tenant_id == "stand"
    assert state.run_id == state.run_id.lower()
    assert state.collection.startswith("rag_stand_")
    assert len(state.config_hash) == 64
    assert not state.stale
    assert state.index_stats is None
    assert state.history == ()


def test_config_change_creates_new_ids_and_invalidates(manifest, config, chunk_factory):
    state = create_state(config, manifest)
    state = with_chunks(state, [chunk_factory()])
    state = mark_indexed(
        state,
        IndexStats(
            collection=state.collection,
            points=1,
            dimension=64,
            sparse=True,
            config_hash=state.config_hash,
        ),
    )
    state = append_history(state, SearchRecord(query="q"))
    assert state.indexed and not state.stale

    changed = with_config(state, config.merge(dense_model_id="dense-alt"), manifest)
    assert changed.config_hash != state.config_hash
    assert changed.collection != state.collection
    assert changed.run_id != state.run_id
    assert changed.index_stats is None
    assert changed.history == ()
    assert changed.stale is True
    assert changed.config_changed is True
    # исходное состояние не мутировано
    assert state.indexed and state.history and len(state.chunks) == 1
    assert CONFIG_CHANGED_MESSAGE


def test_same_config_keeps_ids(manifest, config):
    state = create_state(config, manifest)
    same = with_config(state, config.merge(chunk_size=200), manifest)
    assert same.config_hash == state.config_hash
    assert same.collection == state.collection
    assert same.run_id == state.run_id
    assert same.stale is False


def test_with_run_id_changes_space_and_invalidates(manifest, config):
    state = create_state(config, manifest)
    target = str(uuid4())
    changed = with_run_id(state, target)
    assert changed.run_id == target
    assert changed.stale is True
    assert changed.index_stats is None
    assert with_run_id(changed, target) is changed
    with pytest.raises(ConfigurationError):
        with_run_id(state, "../escape")


def test_document_and_chunks_are_immutable(manifest, config, chunk_factory):
    state = create_state(config, manifest)
    document = StandDocument(
        document_id=uuid4(),
        filename="gost.docx",
        size=10,
        markdown="# Документ",
    )
    with_doc = with_document(state, document)
    assert state.document is None
    assert with_doc.document is document
    chunks = [chunk_factory(1), chunk_factory(2)]
    with_chunks_state = with_chunks(with_doc, chunks)
    chunks.append(chunk_factory(3))
    assert len(with_chunks_state.chunks) == 2
    assert with_chunks_state.index_stats is None


def test_document_and_chunks_keep_stale_flag(manifest, config):
    from uuid import uuid4

    from stand.state import StandDocument

    state = create_state(config, manifest)
    stale = mark_stale(state)
    document = StandDocument(document_id=uuid4(), filename="x.md")
    assert with_document(stale, document).stale is True
    assert with_chunks(stale, []).stale is True


def test_mark_indexed_and_mark_stale(manifest, config):
    state = create_state(config, manifest)
    stats = IndexStats(
        collection=state.collection,
        points=12,
        dimension=64,
        sparse=True,
        config_hash=state.config_hash,
    )
    indexed = mark_indexed(state, stats)
    assert indexed.index_stats is stats
    assert indexed.indexed
    stale = mark_stale(indexed)
    assert stale.index_stats is None and stale.stale
    with pytest.raises(ConfigurationError):
        mark_indexed(state, {"points": 1})


def test_append_history_limit_and_immutability(manifest, config):
    state = create_state(config, manifest)
    first = append_history(state, SearchRecord(query="a"))
    second = append_history(first, SearchRecord(query="b"), limit=1)
    assert [item.query for item in first.history] == ["a"]
    assert [item.query for item in second.history] == ["b"]
    assert state.history == ()
    with pytest.raises(ConfigurationError):
        append_history(state, SearchRecord(query="c"), limit=0)


def test_record_roundtrip(manifest, config, chunk_factory):
    state = create_state(config, manifest)
    document = StandDocument(document_id=uuid4(), filename="a.md", markdown="# A")
    state = with_document(state, document)
    state = with_chunks(state, [chunk_factory()])
    stats = IndexStats(
        collection=state.collection,
        points=1,
        dimension=64,
        sparse=True,
        config_hash=state.config_hash,
    )
    state = mark_indexed(state, stats)
    state = append_history(
        state,
        SearchRecord(query="q", timings={"total_ms": 1.5}, top_chunk_ids=("c1",)),
    )

    record = state_to_record(state)
    restored = state_from_record(record)
    assert restored.run_id == state.run_id
    assert restored.config == state.config
    assert restored.config_hash == state.config_hash
    assert restored.collection == state.collection
    assert restored.document.filename == "a.md"
    assert restored.index_stats == stats
    assert restored.history[0].query == "q"
    assert restored.history[0].timings == {"total_ms": 1.5}


def test_session_helpers(manifest, config):
    state = create_state(config, manifest)
    session: dict = {}
    assert load_session_state(session) is None
    assert store_session_state(session, state) is state
    assert load_session_state(session) is state
    assert SESSION_KEY in session
    clear_session_state(session)
    assert load_session_state(session) is None


def test_state_rejects_foreign_tenant(manifest, config):
    resolution = create_state(config, manifest)
    with pytest.raises(ConfigurationError, match="tenant_id"):
        StandState(
            run_id=resolution.run_id,
            config=config,
            config_hash=resolution.config_hash,
            collection=resolution.collection,
            tenant_id="other",
        )
