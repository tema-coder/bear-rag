"""E7-T1: offline-тесты MILCO-адаптера (без реальных весов и torch).

Загрузчик подменяется фейковым ``SparseEncoder``: тесты проверяют контракт
порта (``SparseVector``), детерминизм, ошибку загрузки, выбор провайдера по
имени и локальный ``weights_sha256``. Сеть и ``sentence_transformers`` не
поднимаются.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

from eval.config import EvalConfig, EvalPaths, config_hash
from eval.sparse_milco import (
    MilcoSparseEncoder,
    canonical_milco_alias,
    is_milco_model,
    resolve_milco_model,
)
from eval.store.stack import _build_sparse_provider
from eval.weights import weights_fingerprint
from rag_parser.core.config import Settings
from rag_parser.core.errors import ModelUnavailableError
from rag_parser.core.ports import SparseVector


class _FakeIndices:
    """Минимальный интерфейс индексов COO-тензора (``shape`` + ``[0]``)."""

    def __init__(self, values: list[int]) -> None:
        self._values = values
        self.shape = (1, len(values))

    def __getitem__(self, index: int) -> "_FakeIndices":
        return _FakeIndices(self._values)

    def tolist(self) -> list[list[int]]:
        return [list(self._values)]


class _FakeValues:
    def __init__(self, values: list[float]) -> None:
        self._values = values

    def tolist(self) -> list[float]:
        return list(self._values)


class _FakeRow:
    """1-D row: ``coalesce/indices/values/shape`` как у sparse COO."""

    def __init__(self, pairs: list[tuple[int, float]], dim: int) -> None:
        self._pairs = pairs
        self.shape = (dim,)

    def coalesce(self) -> "_FakeRow":
        return self

    def indices(self) -> _FakeIndices:
        return _FakeIndices([index for index, _ in self._pairs])

    def values(self) -> _FakeValues:
        return _FakeValues([value for _, value in self._pairs])


class _FakeModel:
    """Фейковая ST-модель: детерминированный sparse-выход по длине текста."""

    max_seq_length = 512
    device = "cpu"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def encode_document(self, texts, **_: object):
        self.calls.append("document")
        return [self._row(text) for text in texts]

    def encode_query(self, texts, **_: object):
        self.calls.append("query")
        return [self._row(text) for text in texts]

    @staticmethod
    def _row(text: str) -> _FakeRow:
        size = len(text)
        return _FakeRow(
            [(1, 0.5 + size / 1000.0), (4, 0.25), (7, 0.0), (3, 2.0)],
            dim=16,
        )


def _adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MilcoSparseEncoder:
    model_dir = tmp_path / "milco_650m"
    model_dir.mkdir()
    (model_dir / "pytorch_model.bin").write_bytes(b"weights")
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    fake = _FakeModel()
    monkeypatch.setattr(MilcoSparseEncoder, "_load_model", lambda self: fake)
    return MilcoSparseEncoder(str(model_dir), max_length=256, batch_size=2)


def test_sparse_vector_format_is_canonical(tmp_path: Path, monkeypatch) -> None:
    adapter = _adapter(tmp_path, monkeypatch)

    vector = adapter.encode("привет")

    assert isinstance(vector, SparseVector)
    assert vector.indices == (1, 3, 4)
    assert vector.values == (0.506, 2.0, 0.25)
    assert len(vector.indices) == len(vector.values)
    assert adapter.info().provider == "milco"
    assert adapter.info().loaded is True
    assert adapter.info().max_tokens == 256
    assert adapter.output_dim == 16


def test_info_reports_env_sparse_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E7-T2: run.json получает ``sparse_revision`` локального снапшота из ENV."""
    adapter = _adapter(tmp_path, monkeypatch)
    monkeypatch.setenv("SPARSE_REVISION", "local-94182ad48de5")
    assert adapter.info().revision == "local-94182ad48de5"

    monkeypatch.delenv("SPARSE_REVISION")
    assert adapter.info().revision is None


def test_encode_batch_preserves_order_and_empty_text(tmp_path: Path, monkeypatch) -> None:
    adapter = _adapter(tmp_path, monkeypatch)

    vectors = adapter.encode_batch(["aa", "   ", "bbbb"])

    assert len(vectors) == 3
    assert vectors[0].indices == (1, 3, 4)
    assert vectors[1] == SparseVector((), ())
    assert vectors[2].indices == (1, 3, 4)


def test_empty_text_does_not_load_model(tmp_path: Path, monkeypatch) -> None:
    model_dir = tmp_path / "milco_300m"
    model_dir.mkdir()
    monkeypatch.setattr(
        MilcoSparseEncoder,
        "_load_model",
        lambda self: (_ for _ in ()).throw(AssertionError("must not load")),
    )
    adapter = MilcoSparseEncoder(str(model_dir))

    assert adapter.encode("  \n\t ") == SparseVector((), ())
    assert adapter.loaded is False


def test_determinism_two_runs_identical(tmp_path: Path, monkeypatch) -> None:
    adapter = _adapter(tmp_path, monkeypatch)

    first = adapter.encode_batch(["один", "два"])
    second = adapter.encode_batch(["один", "два"])

    assert first == second
    assert adapter.encode_query("один") == adapter.encode("один")


def test_load_error_is_model_unavailable(tmp_path: Path, monkeypatch) -> None:
    model_dir = tmp_path / "milco_300m"
    model_dir.mkdir()
    monkeypatch.setattr(
        MilcoSparseEncoder,
        "_load_model",
        lambda self: (_ for _ in ()).throw(OSError("missing new-impl offline")),
    )
    adapter = MilcoSparseEncoder(str(model_dir))

    with pytest.raises(ModelUnavailableError) as excinfo:
        adapter.encode("текст")

    message = str(excinfo.value)
    assert "milco_300m" in message
    assert "missing new-impl offline" in message


@pytest.mark.parametrize(
    "name",
    [
        "milco_300m",
        "milco_650m",
        "milco-650m.zip",
        "./milco_650m/",
        "/models/milco_300m",
        "omai-research/milco-300m",
    ],
)
def test_is_milco_model_accepts_names_and_paths(name: str) -> None:
    assert is_milco_model(name) is True


@pytest.mark.parametrize(
    "name",
    ["", "stub", "opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1"],
)
def test_is_milco_model_rejects_others(name: str) -> None:
    assert is_milco_model(name) is False


def test_alias_and_resolution(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    local = tmp_path / "milco_300m"
    local.mkdir()
    (local / "config.json").write_text("{}", encoding="utf-8")

    assert canonical_milco_alias("650m") == "650m"
    assert canonical_milco_alias("milco_650m") == "650m"
    assert canonical_milco_alias("omai-research/milco-300m") == "300m"
    assert canonical_milco_alias("opensearch") is None
    # Существующий путь не переписывается.
    assert resolve_milco_model(str(local)) == str(local)


def test_stack_selects_milco_without_loading() -> None:
    settings = Settings(
        SPARSE_PROVIDER="neural_sparse",
        SPARSE_MODEL_NAME="milco_650m",
        SPARSE_MAX_TOKENS=512,
    )

    encoder = _build_sparse_provider(settings)

    assert isinstance(encoder, MilcoSparseEncoder)
    assert encoder.loaded is False
    assert encoder.model_name == "milco_650m"


def test_stack_keeps_prod_factory_for_non_milco() -> None:
    settings = Settings(
        SPARSE_PROVIDER="lexical",
        SPARSE_MODEL_NAME="lexical-bm25",
        SPARSE_MAX_TOKENS=512,
    )

    encoder = _build_sparse_provider(settings)

    assert not isinstance(encoder, MilcoSparseEncoder)


def test_config_hash_changes_with_sparse_model(tmp_path: Path) -> None:
    config = EvalConfig(paths=EvalPaths(root=tmp_path, datasets=tmp_path, results=tmp_path))

    first = config_hash(config, {"SPARSE_MODEL_NAME": "milco_300m"})
    second = config_hash(config, {"SPARSE_MODEL_NAME": "milco_650m"})

    assert first != second
    assert len(first) == 64 and len(second) == 64


def test_local_weights_sha256_is_stable(tmp_path: Path) -> None:
    model_dir = tmp_path / "milco_650m"
    model_dir.mkdir()
    files = {"pytorch_model.bin": b"w" * 1024, "config.json": b"{}"}
    for name, content in files.items():
        (model_dir / name).write_bytes(content)

    fingerprint = weights_fingerprint(str(model_dir))

    assert fingerprint is not None
    assert fingerprint["snapshot"] == "milco_650m"
    assert fingerprint["revision_ref"] is None
    expected_files = {
        name: hashlib.sha256(content).hexdigest() for name, content in files.items()
    }
    assert fingerprint["files"] == expected_files
    assert fingerprint["weights_sha256"] == weights_fingerprint(str(model_dir))["weights_sha256"]


def test_adapter_weights_does_not_import_infrastructure(tmp_path: Path) -> None:
    model_dir = tmp_path / "milco_300m"
    model_dir.mkdir()
    (model_dir / "pytorch_model.bin").write_bytes(b"x")

    adapter = MilcoSparseEncoder(str(model_dir))
    source = Path(sys.modules["eval.sparse_milco"].__file__).read_text(encoding="utf-8")

    assert adapter.weights_sha256 is not None
    # Загрузка порта не тянет инфраструктуру прод-кода (rag_parser/ — 0 файлов).
    assert "from rag_parser.infrastructure" not in source
