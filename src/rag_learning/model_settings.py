"""Editable model connections, secret-free views and atomic local persistence."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import GENERATION_PROVIDERS, Settings

Role = Literal["generation", "embedding", "rerank"]


class ModelConnection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str = Field(max_length=32)
    base_url: str = Field(default="", max_length=2048)
    model: str = Field(default="", max_length=512)
    api_key: str | None = Field(default=None, max_length=8192, repr=False)
    clear_api_key: bool = False


class ModelSettingsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generation: ModelConnection
    embedding: ModelConnection
    rerank: ModelConnection | None = None


class ModelTestRequest(ModelSettingsRequest):
    target: Role


class ModelCatalogRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: str = Field(min_length=1, max_length=32)
    connection: ModelConnection


class ModelSettingsSaveError(RuntimeError):
    """Persisting connections failed; active providers have not been changed."""


def connection_values(settings: Settings, role: Role) -> dict:
    if role == "rerank":
        return {
            "provider": settings.rerank_provider,
            "base_url": settings.cohere_base_url,
            "model": settings.rerank_model,
            "api_key": settings.cohere_api_key,
        }
    return {
        "provider": getattr(settings, f"{role}_provider"),
        "base_url": getattr(settings, f"{role}_endpoint"),
        "model": getattr(settings, f"effective_{role}_model"),
        "api_key": getattr(settings, f"{role}_key"),
    }


def public_model_settings(settings: Settings, *, needs_rebuild: bool) -> dict:
    result: dict = {"index_requires_rebuild": needs_rebuild}
    for role in ("generation", "embedding", "rerank"):
        values = connection_values(settings, role)
        key = values.pop("api_key")
        result[role] = {**values, "api_key_configured": bool(key)}
    return result


def apply_model_settings(
    settings: Settings, request: ModelSettingsRequest, *, target: Role | None = None,
) -> Settings:
    """Blank keys retain existing credentials; clearing is always explicit."""
    changes: dict = {}
    for role in ("generation", "embedding", "rerank"):
        connection = getattr(request, role)
        if connection is None or (target is not None and target != role):
            continue
        allowed = {
            "generation": GENERATION_PROVIDERS,
            "embedding": {"ollama", "openai", "fastembed"},
            "rerank": {"none", "cohere", "cross_encoder"},
        }[role]
        if connection.provider not in allowed:
            raise ValueError("Unsupported model provider")
        if connection.clear_api_key and connection.api_key:
            raise ValueError("Supply a key or clear it, not both")
        model, endpoint = connection.model.strip(), connection.base_url.strip().rstrip("/")
        if role == "embedding" and connection.provider == "fastembed":
            changes.update(
                embedding_provider="fastembed", embedding_model=model,
                embedding_base_url="", embedding_api_key="",
            )
        elif role == "rerank":
            old = connection_values(settings, role)
            new_base_url = endpoint if connection.provider == "cohere" else old["base_url"]
            key = (
                "" if connection.clear_api_key
                else connection.api_key or (
                    old["api_key"]
                    if connection.provider == old["provider"]
                    and new_base_url == old["base_url"]
                    else ""
                )
            )
            changes.update(
                rerank_provider=connection.provider, rerank_model=model, cohere_api_key=key,
            )
            if connection.provider == "cohere":
                changes.update(cohere_base_url=endpoint, cohere_api_key=key)
        else:
            old = connection_values(settings, role)
            endpoint_settings = replace(settings, **{
                f"{role}_provider": connection.provider,
                f"{role}_base_url": endpoint,
            })
            new_endpoint = getattr(endpoint_settings, f"{role}_endpoint")
            key = (
                "" if connection.clear_api_key
                else connection.api_key or (
                    old["api_key"]
                    if connection.provider == old["provider"]
                    and new_endpoint == old["base_url"]
                    else ""
                )
            )
            changes.update({
                f"{role}_provider": connection.provider,
                f"{role}_model": model,
                f"openai_{role}_model": model,
                f"{role}_base_url": endpoint,
                f"{role}_api_key": key,
            })
    updated = replace(settings, **changes)
    updated.validate()
    return updated


def settings_path(settings: Settings) -> Path:
    return settings.data_dir / "model-settings.json"


def save_model_settings(settings: Settings) -> None:
    """Replace a complete local snapshot, without touching .env or index state."""
    path = settings_path(settings)
    temporary: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            role: connection_values(settings, role)
            for role in ("generation", "embedding", "rerank")
        }
        for values in payload.values():
            # Persist an explicit empty key so changed environment defaults do
            # not silently restore credentials cleared through the workbench.
            if not values["api_key"]:
                values["clear_api_key"] = True
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=".model-settings-", suffix=".tmp", delete=False,
        ) as stream:
            temporary = stream.name
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except OSError as exc:
        raise ModelSettingsSaveError("Model settings could not be saved") from exc
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def load_model_settings(settings: Settings) -> Settings:
    path = settings_path(settings)
    if not path.exists():
        return settings
    try:
        payload = ModelSettingsRequest.model_validate_json(path.read_text(encoding="utf-8"))
        return apply_model_settings(settings, payload)
    except (OSError, ValueError):
        # Do not expose raw validation errors: they can contain stored credentials.
        raise ModelSettingsSaveError("Saved model settings could not be loaded") from None
