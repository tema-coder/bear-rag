"""Streamlit-страница Upload: конфигурация → разбор документа (REQ-S2/S3)."""

from __future__ import annotations

import hashlib
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from stand import export, pipeline, ui
from stand.pages_common import (
    bootstrap_state,
    config_payload_for,
    config_widgets,
    guard,
    manifest,
    persist,
    session,
)
from stand.state import (
    StandDocument,
    store_session_state,
    with_chunks,
    with_document,
)


def _supported_extensions() -> str:
    try:
        from rag_parser.api.dependencies import supported_extensions

        return ", ".join(supported_extensions())
    except Exception:  # noqa: BLE001 - подсказка не должна ломать страницу
        return "определяется rag_parser"


def _parse_and_chunk(state, uploaded) -> None:
    data = uploaded.getvalue()
    document_id = uuid4()
    document = StandDocument(
        document_id=document_id,
        filename=uploaded.name,
        mime_type=uploaded.type or "",
        size=len(data),
        checksum=hashlib.sha256(data).hexdigest(),
    )

    with st.spinner("Разбираю документ и строю чанки…"):
        bundle = pipeline.parse_bytes(
            data,
            uploaded.name,
            document_id=document_id,
            mime_type=uploaded.type or None,
        )
        result = pipeline.chunk_document(bundle.parsed, state.config)

    document = replace(
        document,
        markdown=bundle.markdown,
        parsed_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    new_state = with_chunks(with_document(state, document), result.chunks)
    pipeline.save_bundle(new_state.run_id, bundle)
    store_session_state(session(), new_state)
    persist(new_state)
    try:
        export.export_run(new_state, config_payload=config_payload_for(new_state))
    except Exception as exc:  # noqa: BLE001 - артефакты не должны ронять разбор
        st.warning(f"Не удалось сохранить экспорт: {ui.error_text(exc)}")

    session()["stand_flash"] = (
        f"Разобрано `{uploaded.name}`: чанков {len(result.chunks)}, "
        f"parse {ui.format_ms(bundle.parse_ms)}, chunk {ui.format_ms(result.duration_ms)}."
    )
    st.switch_page("pages/2_Chunking.py")


def main() -> None:
    state = bootstrap_state()
    st.title("Upload")
    st.caption(
        "Парсинг и чанкинг выполняет rag_parser; стенд не дублирует парсеры. "
        "Документ и чанки остаются в stand/runs/, PG/MinIO/Redis не используются."
    )

    state = config_widgets(state, manifest())
    persist(state)

    st.subheader("Документ")
    uploaded = st.file_uploader(
        "Файл документа",
        type=None,
        accept_multiple_files=False,
        key="stand_upload_file",
    )
    if uploaded is None:
        st.caption(f"Поддерживаемые расширения: {_supported_extensions()}.")
    else:
        st.info(
            f"Выбран `{uploaded.name}` ({ui.format_number(uploaded.size)} байт). "
            "Нажмите «Разобрать» — стенд выполнит parse → chunking."
        )

    if st.button(
        "Разобрать",
        type="primary",
        disabled=uploaded is None,
        key="stand_parse_button",
    ):
        try:
            _parse_and_chunk(state, uploaded)
        except Exception as exc:  # noqa: BLE001 - без traceback (AC-5)
            st.error(f"Не удалось разобрать документ: {ui.error_text(exc)}")

    if state.document is not None:
        document = state.document
        st.subheader("Текущий документ")
        st.markdown(
            f"- файл: `{document.filename}`\n"
            f"- document_id: `{document.document_id}`\n"
            f"- размер: {ui.format_number(document.size)} байт\n"
            f"- чанков: {len(state.chunks)}"
        )
        if state.chunks:
            st.caption(
                f"config_hash `{ui.format_config_hash(state.config_hash)}` · "
                f"collection `{state.collection}`"
            )
            if st.button("Перейти к Chunking", key="stand_goto_chunking"):
                st.switch_page("pages/2_Chunking.py")
    else:
        st.caption("Документ ещё не разобран.")


guard(main)()
