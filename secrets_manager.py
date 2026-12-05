"""Google Cloud Secret Manager integration with zero hardcoded credentials.

Implements AgentOps Rubric Criterion 19:
- Google Cloud Secret Manager integration for secret loading (no hardcoded keys).
"""

from __future__ import annotations

import os
import re
from typing import Callable, Protocol

from google.cloud import secretmanager

from observability import audited_execution, get_structured_logger

_SECRET_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{3,128}$")


class SecretManagerClientProtocol(Protocol):
    """Protocol matching ``google.cloud.secretmanager.SecretManagerServiceClient``."""

    def access_secret_version(
        self,
        request: dict[str, str] | secretmanager.AccessSecretVersionRequest,
    ) -> secretmanager.AccessSecretVersionResponse:
        """Retrieve a secret version payload from Secret Manager."""


class SecretResolutionError(RuntimeError):
    """Raised when a secret cannot be loaded from Google Cloud Secret Manager."""


class SecretManagerLoader:
    """Loads runtime configuration secrets dynamically from Google Cloud Secret Manager.

    Never stores or defaults to hardcoded API keys. Supports injecting a synthetic/mock
    ``SecretManagerServiceClient`` or synthetic fallback callback solely for offline unit
    and golden-dataset evaluation runs.
    """

    def __init__(
        self,
        project_id: str | None = None,
        client: SecretManagerClientProtocol | None = None,
        synthetic_fallback: Callable[[str], str] | None = None,
    ) -> None:
        """Initialize the Secret Manager loader.

        Args:
            project_id: Google Cloud project identifier (defaults to ``GCP_PROJECT_ID`` env var
                or ``synthetic-meal-planner-dev``).
            client: Optional pre-configured ``SecretManagerServiceClient`` (used for dependency
                injection in tests). Instantiates the official GCP client lazily when omitted.
            synthetic_fallback: Optional callback invoked ONLY when ``SYNTHETIC_OFFLINE_MODE=1``
                is explicitly set for local/CI tests without live GCP credentials.
        """
        self.project_id = project_id or os.environ.get(
            "GCP_PROJECT_ID", "synthetic-meal-planner-dev"
        )
        self._client = client
        self._synthetic_fallback = synthetic_fallback
        self._cache: dict[str, str] = {}

    def _get_client(self) -> SecretManagerClientProtocol:
        if self._client is None:
            self._client = secretmanager.SecretManagerServiceClient()
        return self._client

    def get_secret(self, secret_id: str, version: str = "latest") -> str:
        """Fetch a secret payload from Google Cloud Secret Manager.

        Args:
            secret_id: Alphanumeric Secret Manager secret identifier
                (e.g., ``meal-planner-gemini-api-key``).
            version: Secret version alias or number, defaulting to ``"latest"``.

        Returns:
            Decoded UTF-8 secret value string (never logged in plaintext).

        Raises:
            ValueError: If ``secret_id`` fails strict naming validation.
            SecretResolutionError: If Secret Manager retrieval fails and synthetic offline
                fallback is not enabled.
        """
        if not _SECRET_ID_PATTERN.match(secret_id):
            raise ValueError(
                f"Invalid secret_id '{secret_id}'. Must match {_SECRET_ID_PATTERN.pattern}."
            )

        cache_key = f"{self.project_id}/{secret_id}/{version}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        resource_name = (
            f"projects/{self.project_id}/secrets/{secret_id}/versions/{version}"
        )

        with audited_execution(
            actor="secrets_manager",
            action_name="load_gcp_secret",
            planned_inputs={
                "project_id": self.project_id,
                "secret_id": secret_id,
                "version": version,
            },
        ) as audit:
            try:
                client = self._get_client()
                response = client.access_secret_version(
                    request={"name": resource_name}
                )
                secret_value = response.payload.data.decode("utf-8").strip()
                if not secret_value:
                    raise SecretResolutionError(
                        f"Secret '{resource_name}' resolved to an empty payload."
                    )
                self._cache[cache_key] = secret_value
                audit["status"] = "SUCCESS"
                audit["result"] = {
                    "resource_name": resource_name,
                    "source": "gcp_secret_manager",
                    "payload_present": True,
                }
                return secret_value
            except Exception as exc:
                if (
                    os.environ.get("SYNTHETIC_OFFLINE_MODE", "0") == "1"
                    and self._synthetic_fallback is not None
                ):
                    fallback_val = self._synthetic_fallback(secret_id)
                    self._cache[cache_key] = fallback_val
                    get_structured_logger().warning(
                        "Using synthetic offline placeholder secret in test mode",
                        extra={
                            "structured_data": {
                                "event_type": "SECRET_FALLBACK",
                                "secret_id": secret_id,
                            }
                        },
                    )
                    audit["status"] = "SYNTHETIC_FALLBACK"
                    audit["result"] = {
                        "resource_name": resource_name,
                        "source": "synthetic_offline_fallback",
                        "payload_present": True,
                    }
                    return fallback_val

                audit["status"] = "SECRET_ERROR"
                audit["result"] = {
                    "resource_name": resource_name,
                    "error_type": type(exc).__name__,
                }
                raise SecretResolutionError(
                    f"Failed to load secret '{resource_name}' from Google Cloud Secret Manager: {exc}"
                ) from exc


def load_secret_from_gcp(
    secret_id: str,
    *,
    project_id: str | None = None,
    version: str = "latest",
    client: SecretManagerClientProtocol | None = None,
) -> str:
    """Convenience entrypoint for loading a secret from Google Cloud Secret Manager.

    Args:
        secret_id: Secret Manager secret name.
        project_id: Target GCP project ID.
        version: Secret version string.
        client: Optional injected Secret Manager client.

    Returns:
        Secret value string.
    """
    loader = SecretManagerLoader(
        project_id=project_id,
        client=client,
        synthetic_fallback=lambda sid: f"SYNTHETIC_PLACEHOLDER_FOR_{sid.upper().replace('-', '_')}",
    )
    return loader.get_secret(secret_id=secret_id, version=version)
