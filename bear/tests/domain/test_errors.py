"""Иерархия и коды доменных ошибок."""

from __future__ import annotations

import pytest

from bear.domain.errors import (
    BearError,
    ConfigurationError,
    ConflictError,
    DiagnosticsForbiddenError,
    ModelUnavailableError,
    NotFoundError,
    ObjectStorageUnavailableError,
    PermissionDeniedError,
    ValidationError,
    VectorStoreUnavailableError,
)


@pytest.mark.parametrize(
    ("cls", "code"),
    [
        (ConfigurationError, "configuration_error"),
        (NotFoundError, "not_found"),
        (PermissionDeniedError, "forbidden"),
        (ValidationError, "validation_error"),
        (ConflictError, "conflict"),
        (ModelUnavailableError, "model_unavailable"),
        (VectorStoreUnavailableError, "vector_store_unavailable"),
        (ObjectStorageUnavailableError, "object_storage_unavailable"),
        (DiagnosticsForbiddenError, "diagnostics_forbidden"),
    ],
)
def test_error_codes_and_base_class(cls: type[BearError], code: str) -> None:
    error = cls("message")
    assert isinstance(error, BearError)
    assert error.code == code
    assert str(error) == "message"


def test_diagnostics_forbidden_is_permission_denied() -> None:
    assert issubclass(DiagnosticsForbiddenError, PermissionDeniedError)


def test_model_unavailable_keeps_safe_context() -> None:
    error = ModelUnavailableError("boom", role="dense", model_name="stub")
    assert error.role == "dense"
    assert error.model_name == "stub"


def test_custom_code_can_override_default() -> None:
    error = BearError("x", code="custom")
    assert error.code == "custom"
