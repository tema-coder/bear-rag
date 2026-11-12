"""BearSettings: профили, режимы, секреты (REQ-B14/B15)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError as PydanticValidationError

from bear.domain.errors import ConfigurationError
from bear.infrastructure.config import BearSettings


def test_stand_defaults_have_no_infrastructure_requirements() -> None:
    settings = BearSettings(profile="stand")
    assert settings.profile == "stand"
    assert settings.database_dsn is None
    assert settings.redis_dsn is None
    assert settings.s3_access_key_value is None


def test_secrets_are_not_rendered_in_repr() -> None:
    settings = BearSettings(
        profile="dev",
        database_url="postgresql://user:super-secret@db/bear",
        redis_url="redis://:super-secret@redis/0",
        s3_secret_key="super-secret",
    )
    rendered = repr(settings)
    assert "super-secret" not in rendered
    assert settings.database_dsn == "postgresql://user:super-secret@db/bear"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("profile", "unknown"),
        ("auth_mode", "magic"),
        ("acl_mode", "nope"),
        ("embedding_mode", "none"),
        ("sparse_mode", "remote"),
        ("rerank_mode", "auto"),
        ("qdrant_mode", "cloud"),
        ("chunking_strategy", "paragraph"),
    ],
)
def test_unknown_mode_is_configuration_error(field: str, value: str) -> None:
    with pytest.raises(ConfigurationError):
        BearSettings(**{field: value})


def test_prod_without_database_is_rejected() -> None:
    with pytest.raises(ConfigurationError, match="BEAR_DATABASE_URL"):
        BearSettings(profile="prod", acl_mode="enforce")


def test_prod_without_qdrant_is_rejected() -> None:
    with pytest.raises(ConfigurationError, match="BEAR_QDRANT_URL"):
        BearSettings(
            profile="prod",
            acl_mode="enforce",
            database_url="postgresql://bear:secret@localhost/bear",
            s3_endpoint="127.0.0.1:9000",
            s3_access_key="bear",
            s3_secret_key="secret",
            redis_url="redis://localhost:6379/0",
        )


def test_prod_rejects_allow_all_authorization() -> None:
    with pytest.raises(ConfigurationError, match="allow_all"):
        BearSettings(
            profile="prod",
            acl_mode="allow_all",
            database_url="postgresql://bear:secret@localhost/bear",
            qdrant_url="http://127.0.0.1:6333",
            s3_endpoint="127.0.0.1:9000",
            s3_access_key="bear",
            s3_secret_key="secret",
            redis_url="redis://localhost:6379/0",
        )


def test_presigned_ttl_is_capped_at_900_seconds() -> None:
    with pytest.raises(PydanticValidationError):
        BearSettings(presigned_ttl_s=901)
    assert BearSettings(presigned_ttl_s=900).presigned_ttl_s == 900


def test_chunking_config_is_canonical_copy() -> None:
    settings = BearSettings(chunking_strategy="token", chunk_size=128, chunk_overlap=16)
    first = settings.chunking_config()
    second = settings.chunking_config()
    first["chunk_size"] = 999
    assert second["chunk_size"] == 128


def test_model_device_defaults_to_auto() -> None:
    assert BearSettings().model_device == "auto"


@pytest.mark.parametrize("device", ["auto", "cpu", "cuda", "mps"])
def test_model_device_accepts_supported_values(device: str) -> None:
    assert BearSettings(model_device=device).model_device == device


def test_model_device_rejects_unknown_value() -> None:
    with pytest.raises(ConfigurationError, match="model_device"):
        BearSettings(model_device="tpu")
