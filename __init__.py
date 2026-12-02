"""Grok ACP provider profile for Hermes Agent.

grok does not speak OpenAI-over-HTTP. The profile spawns ``grok agent stdio``
and adapts it with :class:`grok_acp_client.GrokACPClient`, a subclass of
Hermes' in-tree Copilot ACP client. No hermes-agent core edit.
"""

from typing import Any

from providers import register_provider
from providers.base import ProviderProfile


def resolve_grok_command() -> str:
    """Binary override order. Imported lazily so discovery does not pull the ACP client in early."""
    from .grok_acp_client import resolve_grok_command as _impl

    return _impl()


def resolve_grok_args() -> list[str]:
    """Argv override (shlex-split). See :func:`resolve_grok_command`."""
    from .grok_acp_client import resolve_grok_args as _impl

    return _impl()


def _classify_api_error(error: BaseException, **kwargs: Any) -> dict | None:
    """Exhausted quota is billing; a failure after Grok changed files is not retried."""
    from .grok_acp_client import classify_grok_error

    return classify_grok_error(error, **kwargs)


class GrokACPProfile(ProviderProfile):
    """xAI Grok subscription via the logged-in ``grok`` CLI. No REST models endpoint."""

    def create_client(self, **client_kwargs: Any) -> Any:
        """Build the ACP stdio shim rather than an HTTP client.

        Launch command/args are forwarded only when the caller supplied them.
        The chat path (``create_openai_client`` → ``create_client(**client_kwargs)``)
        passes api key and base URL, not a binary. Filling those in here with
        ``process_command`` / ``process_args`` would skip
        ``HERMES_GROK_ACP_COMMAND``, ``GROK_CLI_PATH``, and ``HERMES_GROK_ACP_ARGS``.
        """
        from .grok_acp_client import GrokACPClient

        forwarded = {key: value for key, value in client_kwargs.items() if key not in ("command", "args")}
        command = client_kwargs.get("command")
        if isinstance(command, str) and command.strip():
            forwarded["command"] = command.strip()
        args = client_kwargs.get("args")
        if args:
            forwarded["args"] = list(args)
        return GrokACPClient(**forwarded)

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...]:
        """Grok 1.0.41 advertises xhigh/high/medium/low. It has no ``none`` level."""
        from .grok_acp_client import GROK_REASONING_EFFORTS

        return GROK_REASONING_EFFORTS

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, **context: Any,
    ) -> tuple[dict, dict]:
        """Put Hermes' resolved effort on the completion call.

        The client applies it with ``session/set_config_option`` after
        ``session/new``. Unset or disabled reasoning is omitted so the grok
        session keeps its own default.
        """
        from agent.reasoning_effort import clamp_effort, requested_effort

        from .grok_acp_client import GROK_REASONING_EFFORTS

        effort = requested_effort(reasoning_config)
        if not effort:
            return {}, {}
        mapped = str(clamp_effort(effort, GROK_REASONING_EFFORTS) or "").strip().lower()
        if mapped not in GROK_REASONING_EFFORTS:
            return {}, {}
        return {}, {"reasoning_effort": mapped}

    def setup_status(self, **kwargs: Any) -> dict[str, Any]:
        """Login check for ``hermes model``. Runs ``grok models``; does not start an ACP session."""
        from .grok_acp_client import grok_setup_status

        return grok_setup_status(**kwargs)

    def discover_models(self, **kwargs: Any) -> list[dict[str, str]] | None:
        """The account's live picker as ``[{id, label, note}]``, same ids as :meth:`fetch_models`.

        None when that probe fails, so setup keeps ``fallback_models``.
        """
        timeout = float(kwargs.get("timeout") or 15)
        ids = self.fetch_models(
            api_key=kwargs.get("api_key"),
            base_url=kwargs.get("base_url"),
            timeout=timeout,
        )
        if not ids:
            return None
        return [{"id": model_id, "label": model_id, "note": ""} for model_id in ids]

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 15.0
    ) -> list[str] | None:
        """Model ids from a short-lived ``session/new``. None when the CLI is missing or logged out.

        ``api_key`` and ``base_url`` are ignored. The subprocess owns auth.
        """
        from hermes_cli.auth import resolve_external_process_provider_credentials

        try:
            creds = resolve_external_process_provider_credentials(self.name)
            if not str(creds.get("base_url") or "").startswith("acp://"):
                return None
            client = self.create_client(
                api_key=creds.get("api_key"),
                base_url=creds.get("base_url"),
                command=creds.get("command"),
                args=creds.get("args"),
            )
            return client.list_models(timeout_seconds=timeout) or None
        except Exception:
            return None


grok_acp = GrokACPProfile(
    name="grok-acp",
    aliases=("xai-grok-acp", "grok-acp-agent"),
    display_name="Grok (subscription)",
    description="xAI Grok via the logged-in grok CLI (ACP subprocess, no API key)",
    api_mode="chat_completions",
    env_vars=(),
    base_url="acp://grok",
    auth_type="external_process",
    supports_health_check=False,
    process_command="grok",
    process_args=("agent", "--no-leader", "stdio"),
    process_command_env_vars=("HERMES_GROK_ACP_COMMAND", "GROK_CLI_PATH"),
    process_args_env_var="HERMES_GROK_ACP_ARGS",
    fallback_models=("grok-4.7", "grok-4.7-build-fast", "grok-4.6", "grok-4.5"),
    classify_api_error=_classify_api_error,
    supports_vision=True,
)

register_provider(grok_acp)
