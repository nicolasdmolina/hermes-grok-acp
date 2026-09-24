"""Grok ACP client — thin adaptation of Hermes' in-tree Copilot ACP shim.

``grok agent stdio`` speaks ACP JSON-RPC. Verified against grok 1.0.41, the
session shape matches what :class:`agent.copilot_acp_client.CopilotACPClient`
already drives: ``initialize`` (protocolVersion 1), ``session/new`` with a
``configOptions`` model select plus a legacy ``models.availableModels`` list,
``session/set_config_option`` with a string ``value``, ``session/prompt``, and
``session/update`` text/thought chunks. File reads and writes arrive as
``fs/read_text_file`` / ``fs/write_text_file`` and stay on the inherited
``agent.file_safety`` bridge.

This subclass replaces the Copilot command, argv, provider-name model
sentinel, and error text, and it strips Hermes provider credentials from the
child environment. Grok's shell runs inside that process, so those secrets
must not be inherited. Session lifecycle, streaming, permission cancellation,
and the file bridge stay inherited so upstream fixes apply here.

Grok-specific facts that are not Copilot's:

- Spawn argv is ``agent --no-leader stdio``. ``--model``, ``--always-approve``,
  and ``--permission-mode`` are not ``stdio`` subcommand flags. ``--model``
  works at spawn time, but ``session/set_config_option`` with a string value
  also works, so the inherited post-session switch is used and a model change
  does not respawn the process. The object form ``{"value": {"value": id}}``
  shown in Grok's user guide is rejected by grok 1.0.41.
- ``--always-approve`` is not passed. On grok 1.0.41, stdio did not send
  ``session/request_permission`` with or without that flag, and declining the
  fs bridge did not stall the process. The flag is not what keeps the pipe
  from hanging.
- ``--no-leader`` keeps each Hermes request on its own agent. Leader mode
  would share one backend with other local Grok clients.
- An unauthenticated CLI still answers ``initialize``. ``session/new`` returns
  JSON-RPC ``-32000`` ``Authentication required`` and the process stays up.
- Grok's own shell tool runs inside the CLI process. It does not ask over ACP,
  and ``--deny`` / ``--disallowed-tools`` placed before ``agent`` did not stop
  it. Hermes tool calls still travel as ``<tool_call>`` text, which is the
  inherited bridge. Native Grok tools are not a second Hermes tool channel.
"""

from __future__ import annotations

import contextvars
import logging
import os
import re
import shlex
import shutil
import subprocess
from typing import Any

from agent.copilot_acp_client import CopilotACPClient

GROK_MARKER_BASE_URL = "acp://grok"
_PROVIDER_MODEL_NAMES = frozenset({"grok-acp", "xai-grok-acp", "grok-acp-agent"})
_COPILOT_MODEL_LABEL = "copilot-acp"
_GROK_MODEL_LABEL = "grok-acp"
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_FALLBACK_SECRET_KEY = re.compile(r"(?i)(api[_-]?key|token|secret|password|credential)")
# Exact Tier-1 names the substring regex misses. Used only when
# tools.environments.local_env_policy cannot be imported. Kept in step with
# that module's _ALWAYS_STRIP_KEYS; the live set wins when the import works.
_TIER1_EXACT_KEYS = frozenset({
    "GH_TOKEN", "GITHUB_TOKEN", "GITHUB_APP_ID", "GITHUB_APP_PRIVATE_KEY_PATH",
    "GITHUB_APP_INSTALLATION_ID",
    "TELEGRAM_BOT_TOKEN", "DISCORD_BOT_TOKEN", "SLACK_BOT_TOKEN", "SLACK_APP_TOKEN",
    "SLACK_SIGNING_SECRET", "GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS",
    "GATEWAY_RELAY_ID", "GATEWAY_RELAY_SECRET", "GATEWAY_RELAY_DELIVERY_KEY",
    "HASS_TOKEN", "EMAIL_PASSWORD", "HERMES_DASHBOARD_SESSION_TOKEN",
    "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "DAYTONA_API_KEY",
})
# Advertised by grok 1.0.41 session/new configOptions id reasoning_effort.
GROK_REASONING_EFFORTS = ("xhigh", "high", "medium", "low")
_DEFAULT_ARGS = ["agent", "--no-leader", "stdio"]
_REQUEST_EFFORT: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "grok_acp_reasoning_effort", default=None,
)
logger = logging.getLogger(__name__)
_LOGGED_IN = re.compile(r"(?i)you are logged in(?: with (?P<plan>[^\n]+))?")
_NOT_AUTHENTICATED = re.compile(r"(?i)you are not authenticated|authentication required")


def _redact_process_text(text: str) -> str:
    """Drop credential-shaped substrings before an error string can be logged.

    Uses Hermes' own egress redactor (prefix patterns plus bearer/JWT), not a
    private subset of those shapes.
    """
    from agent.redact import redact_for_egress

    return redact_for_egress(_ANSI.sub("", text or ""))


def _fallback_strip_credentials(env: dict[str, str]) -> dict[str, str]:
    """Used only when the real scrubber cannot be imported.

    Name-substring matching misses exact Tier-1 keys such as ``GATEWAY_RELAY_ID``.
    Those come from ``_ALWAYS_STRIP_KEYS``; provider keys come from the blocklist.
    """
    always: frozenset[str] = frozenset()
    blocked = None
    try:
        from tools.environments.local_env_policy import (
            _ALWAYS_STRIP_KEYS,
            _is_provider_env_blocklisted,
        )

        always = _ALWAYS_STRIP_KEYS
        blocked = _is_provider_env_blocklisted
    except Exception:
        always = _TIER1_EXACT_KEYS
        blocked = None
    for key in list(env):
        folded = key.upper()
        if (
            key in always
            or folded in always
            or (blocked is not None and blocked(key))
            or _FALLBACK_SECRET_KEY.search(key)
        ):
            del env[key]
    return env


def _strip_provider_credentials(env: dict[str, str]) -> dict[str, str]:
    """Remove Hermes provider/tool secrets from the grok child environment.

    The inherited spawn keeps those variables because Copilot's client asks for
    them. Grok authenticates from its own login file, and its shell can print
    the environment, so the child gets the scrubbed copy instead.
    """
    cleaned = dict(env)
    try:
        from tools.environments.local import _scrub_credentials

        return _scrub_credentials(cleaned, inherit_credentials=False)
    except Exception:
        return _fallback_strip_credentials(cleaned)


def _nonblank_args(value: list[str] | tuple | None) -> list[str] | None:
    """Drop blank argv elements. An all-blank list is treated as "not provided"."""
    if value is None:
        return None
    cleaned = [part for part in value if str(part).strip()]
    return cleaned or None


def _relabel_completion(result: Any, label: str) -> Any:
    """Replace the inherited ``copilot-acp`` model label. Leave a real model id alone."""
    def _apply(obj: Any) -> None:
        if getattr(obj, "model", None) in (None, "", _COPILOT_MODEL_LABEL):
            obj.model = label

    if isinstance(result, list):
        for chunk in result:
            _apply(chunk)
        return result
    _apply(result)
    return result


def resolve_grok_command() -> str:
    """Binary override order: HERMES_GROK_ACP_COMMAND, then GROK_CLI_PATH, then ``grok``."""
    return (
        os.getenv("HERMES_GROK_ACP_COMMAND", "").strip()
        or os.getenv("GROK_CLI_PATH", "").strip()
        or "grok"
    )


def resolve_grok_args() -> list[str]:
    """Argv override (shlex-split), else ``agent --no-leader stdio``.

    The env value replaces the full argv. It is split, not passed to a shell.
    The shell assignment ``HERMES_GROK_ACP_ARGS="''"`` stores two quote
    characters. ``shlex`` turns that into ``['']``, which is not an argv
    element; it falls back to the default. A truly empty value does too.
    """
    raw = os.getenv("HERMES_GROK_ACP_ARGS", "").strip()
    if not raw:
        return list(_DEFAULT_ARGS)
    try:
        parsed = shlex.split(raw)
    except ValueError as exc:
        detail = _redact_process_text(str(exc))
        raise RuntimeError(
            "Grok ACP could not parse HERMES_GROK_ACP_ARGS. "
            "Check the quoting. The value replaces the full argv "
            "(default: agent --no-leader stdio). "
            f"Detail: {detail}"
        ) from exc
    return _nonblank_args(parsed) or list(_DEFAULT_ARGS)


def resolve_grok_executable(command: str | None = None) -> str | None:
    """Absolute executable, or None when the override / ``grok`` is not runnable."""
    raw = (command or resolve_grok_command()).strip()
    if not raw:
        return None
    if os.path.isabs(raw) or raw.startswith("."):
        return raw if os.access(raw, os.X_OK) else None
    return shutil.which(raw)


def _probe_env(env: dict[str, str] | None) -> dict[str, str]:
    """Child env for ``grok models`` / ``grok login``. Same credential scrub as the ACP spawn."""
    from agent.copilot_acp_client import _build_subprocess_env

    base = dict(env) if env is not None else _build_subprocess_env()
    return _strip_provider_credentials(base)


def grok_setup_status(
    *, command: str | None = None, env: dict[str, str] | None = None, timeout: float = 20,
) -> dict[str, Any]:
    """``{available, logged_in, plan, detail, login_command}`` from ``grok models``.

    ``grok models`` is a local listing, not an inference request. Logged-out it
    still prints a generic catalog and says ``You are not authenticated``.
    """
    executable = resolve_grok_executable(command)
    if executable is None:
        return {
            "available": False,
            "logged_in": False,
            "plan": "",
            "detail": (
                "Grok CLI is not installed (no `grok` on PATH). "
                "Install it from https://x.ai/grok or set HERMES_GROK_ACP_COMMAND."
            ),
            "login_command": None,
        }
    login_command = [executable, "login"]
    try:
        run = subprocess.run(
            [executable, "models"],
            env=_probe_env(env),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        text = _redact_process_text(f"{run.stdout}\n{run.stderr}")
    except (OSError, subprocess.SubprocessError):
        text = ""
    logged_in = bool(_LOGGED_IN.search(text)) and not _NOT_AUTHENTICATED.search(text)
    plan = ""
    if logged_in:
        match = _LOGGED_IN.search(text)
        plan = (match.group("plan") or "").strip().rstrip(".") if match else ""
    detail = "" if logged_in else (
        "Grok CLI is installed but not logged in. Run `grok login`, then select this provider again."
    )
    return {
        "available": True,
        "logged_in": logged_in,
        "plan": plan,
        "detail": detail,
        "login_command": login_command,
    }


def _normalize_effort(effort: str | None) -> str | None:
    """Map a Hermes effort onto grok's advertised set. Unknown levels are omitted."""
    text = str(effort or "").strip().lower()
    if not text:
        return None
    try:
        from agent.reasoning_effort import clamp_effort
    except Exception:
        return text if text in GROK_REASONING_EFFORTS else None
    mapped = str(clamp_effort(text, GROK_REASONING_EFFORTS) or "").strip().lower()
    return mapped if mapped in GROK_REASONING_EFFORTS else None


def _reasoning_selection(session: dict, session_id: str, effort: str):
    """Return the set_config request, ``None`` when already selected, or ``False`` if unsupported."""
    option = next(
        (
            item for item in (session.get("configOptions") or [])
            if isinstance(item, dict) and item.get("id") == "reasoning_effort"
        ),
        None,
    )
    if option is None:
        return False
    values = {
        str(item.get("value"))
        for item in (option.get("options") or [])
        if isinstance(item, dict) and item.get("value")
    }
    if effort not in values:
        return False
    if str(option.get("currentValue") or "") == effort:
        return None
    return (
        "session/set_config_option",
        {"sessionId": session_id, "configId": "reasoning_effort", "value": effort},
    )


def _normalize_model(model: str | None) -> str | None:
    """Provider ids are not Grok model ids. ``None`` keeps the session default."""
    text = str(model or "").strip()
    if not text or text.lower() in _PROVIDER_MODEL_NAMES:
        return None
    return text


class GrokACPClient(CopilotACPClient):
    """OpenAI-client-compatible facade driving ``grok agent --no-leader stdio``."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        acp_command: str | None = None,
        acp_args: list[str] | None = None,
        command: str | None = None,
        args: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        resolved_args = _nonblank_args(acp_args)
        if resolved_args is None:
            resolved_args = _nonblank_args(args)
        if resolved_args is None:
            resolved_args = resolve_grok_args()
        super().__init__(
            api_key=api_key or "grok-acp",
            base_url=base_url or GROK_MARKER_BASE_URL,
            acp_command=acp_command or command or resolve_grok_command(),
            acp_args=resolved_args,
            **kwargs,
        )

    def _translate_error(self, exc: BaseException) -> BaseException:
        """Rewrite Copilot-specific error text, including OSError from spawn.

        ``TimeoutError`` is an ``OSError`` subclass, so it is handled with the
        RuntimeError path. ``PermissionError`` (binary exists, mode forbids
        exec) is not converted by the base ``FileNotFoundError`` handler.
        """
        original = str(exc)
        text = _redact_process_text(original)
        command = getattr(self, "_acp_command", "") or "grok"
        if isinstance(exc, FileNotFoundError):
            return RuntimeError(
                f"Could not start Grok ACP command '{command}'. Install the grok CLI "
                "or set HERMES_GROK_ACP_COMMAND / GROK_CLI_PATH. "
                f"Detail: {text}"
            )
        if isinstance(exc, PermissionError):
            return RuntimeError(
                f"Could not start Grok ACP command '{command}': permission denied. "
                "The binary exists but is not executable. "
                "Install the grok CLI or set HERMES_GROK_ACP_COMMAND / GROK_CLI_PATH. "
                f"Detail: {text}"
            )
        if isinstance(exc, OSError) and not isinstance(exc, TimeoutError):
            # BrokenPipeError and similar can happen after a successful start.
            return RuntimeError(f"Grok ACP error: {text}")
        if not isinstance(exc, (RuntimeError, TimeoutError)):
            return exc
        if "Authentication required" in text:
            return RuntimeError(
                "Grok ACP authentication required. The grok CLI has no usable login "
                "(session/new returned \"Authentication required\"). Run `grok login` "
                "and retry. This provider does not take an API key; the CLI keeps the "
                "session in GROK_HOME (default ~/.grok)."
            )
        if "Could not start Copilot ACP command" in text:
            return RuntimeError(
                f"Could not start Grok ACP command '{command}'. Install the grok CLI "
                "or set HERMES_GROK_ACP_COMMAND / GROK_CLI_PATH."
            )
        if "ACP transport not supported" in text:
            return RuntimeError(
                f"ACP transport probe failed for '{command}'. grok does not use a --acp flag. "
                "The default argv is `agent --no-leader stdio`. HERMES_GROK_ACP_ARGS replaces "
                "that argv and must not include --acp."
            )
        if "Copilot ACP" in text:
            text = text.replace("Copilot ACP", "Grok ACP")
        if text == original:
            return exc
        return type(exc)(text)

    def _reraise(self, exc: BaseException) -> None:
        # list_models and _run_prompt wrap _spawn, which already translated.
        # A second pass must not rewrite the message again.
        if getattr(exc, "_grok_acp_translated", False):
            raise exc
        translated = self._translate_error(exc)
        if translated is exc:
            raise exc
        try:
            translated._grok_acp_translated = True  # type: ignore[attr-defined]
        except Exception:
            pass
        raise translated from exc

    def _spawn(self):
        """Start grok with a scrubbed env. Leaves ``subprocess.Popen`` itself alone.

        Replacing the stdlib class with a function makes ``isinstance(proc, subprocess.Popen)``
        raise ``TypeError`` for every later spawn in the process. This override calls ``Popen``
        and always passes ``env``; it does not assign back onto the subprocess module.
        """
        import agent.copilot_acp_client as copilot_mod
        from agent.copilot_acp_client import _acp_supported, _build_subprocess_env

        if _acp_supported(self._acp_command, self._acp_args) is False:
            preview = " ".join(self._acp_args[:3]) if self._acp_args else "(none)"
            try:
                raise RuntimeError(
                    f"ACP transport not supported by '{self._acp_command}': `{preview}` is rejected as an unknown option."
                )
            except RuntimeError as exc:
                self._reraise(exc)
        env = _strip_provider_credentials(_build_subprocess_env())
        try:
            from hermes_cli._subprocess_compat import windows_hide_flags

            proc = copilot_mod.subprocess.Popen(
                [self._acp_command] + self._acp_args,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=self._acp_cwd,
                env=env,
                creationflags=windows_hide_flags(),
            )
        except (RuntimeError, TimeoutError, OSError) as exc:
            self._reraise(exc)
        if proc.stdin is None or proc.stdout is None:
            proc.kill()
            self._reraise(RuntimeError("Grok ACP process did not expose stdin/stdout pipes."))
        with self._active_process_lock:
            self._active_processes.add(proc)
            self.is_closed = False
        return proc

    def _run_prompt(self, prompt_text: str, *, timeout_seconds: float, model: str | None = None) -> tuple[str, str]:
        from agent.copilot_acp_client import _model_selection_request

        requested_model = _normalize_model(model)
        effort = _REQUEST_EFFORT.get()
        try:
            with self._session(timeout_seconds) as (session, request):
                session_id = str(session.get("sessionId") or "").strip()
                if requested_model and requested_model != "copilot-acp":
                    try:
                        if (selection := _model_selection_request(session, requested_model)) is not None:
                            request(*selection)
                        else:
                            logger.warning(
                                "Grok ACP does not offer model %r; using the session default.",
                                requested_model,
                            )
                    except (RuntimeError, TimeoutError, OSError) as exc:
                        logger.warning(
                            "Grok ACP model selection for %r failed; continuing with the session default: %s",
                            requested_model, _redact_process_text(str(exc)),
                        )
                if effort:
                    try:
                        selection = _reasoning_selection(session, session_id, effort)
                        if selection is False:
                            logger.warning(
                                "Grok ACP does not offer reasoning effort %r; using the session default.",
                                effort,
                            )
                        elif selection is not None:
                            request(*selection)
                    except (RuntimeError, TimeoutError, OSError) as exc:
                        logger.warning(
                            "Grok ACP reasoning selection for %r failed; continuing with the session default: %s",
                            effort, _redact_process_text(str(exc)),
                        )
                text_parts: list[str] = []
                reasoning_parts: list[str] = []
                request(
                    "session/prompt",
                    {"sessionId": session_id, "prompt": [{"type": "text", "text": prompt_text}]},
                    text_parts=text_parts,
                    reasoning_parts=reasoning_parts,
                )
                return "".join(text_parts), "".join(reasoning_parts)
        except (RuntimeError, TimeoutError, OSError) as exc:
            self._reraise(exc)

    def _create_chat_completion(self, *, model=None, messages=None, **kwargs):
        requested = _normalize_model(model)
        effort = _normalize_effort(kwargs.pop("reasoning_effort", None))
        token = _REQUEST_EFFORT.set(effort)
        try:
            result = super()._create_chat_completion(model=requested, messages=messages, **kwargs)
        finally:
            _REQUEST_EFFORT.reset(token)
        return _relabel_completion(result, requested or _GROK_MODEL_LABEL)

    def list_models(self, *, timeout_seconds: float = 15.0) -> list[str]:
        try:
            return super().list_models(timeout_seconds=timeout_seconds)
        except (RuntimeError, TimeoutError, OSError) as exc:
            self._reraise(exc)
