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

import contextlib
import contextvars
import json
import logging
import os
import re
import shlex
import shutil
import signal
import subprocess
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from agent.copilot_acp_client import CopilotACPClient

GROK_MARKER_BASE_URL = "acp://grok"
_PROVIDER_MODEL_NAMES = frozenset({"grok-acp", "xai-grok-acp", "grok-acp-agent"})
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
# Seen live: 402 "Grok Build usage balance exhausted" (2026-09) and 429
# "subscription:free-usage-exhausted" (2026-12). Neither clears on a retry.
_QUOTA_EXHAUSTED = re.compile(
    r"(?i)free-usage-exhausted|usage balance exhausted|status 402 payment required"
)
# ACP stopReason -> OpenAI finish_reason. Anything else ended the run early.
_FINISH_REASONS = {
    "end_turn": "stop",
    "max_tokens": "length",
    "refusal": "content_filter",
}
_READ_ONLY_KINDS = frozenset({"read", "search", "think", "fetch"})
_DATA_URL = re.compile(r"^data:(image/[\w.+-]+);base64,(.+)$", re.S)
_NO_TOOLS_PREAMBLE = (
    "You are being used as the active ACP agent backend for Hermes.",
    "Tools are off for this request. Do not call any tool, read files, search, or run commands. "
    "Answer directly from the conversation and any attached images.",
)
_ASK_USER_REPLY = (
    "Hermes cannot show Grok's question dialog. Ask the question in your reply, "
    "or call Hermes' clarify tool with a <tool_call> block."
)


@dataclass
class _NativeAction:
    title: str
    kind: str
    read_only: bool
    status: str = "pending"


@dataclass
class _Turn:
    """Everything one ``session/prompt`` reported, read by the completion builder."""

    images: list[dict] = field(default_factory=list)
    tools_allowed: bool = True
    segments: list[list[str]] = field(default_factory=lambda: [[]])
    reasoning: list[str] = field(default_factory=list)
    actions: dict[str, _NativeAction] = field(default_factory=dict)
    blocked_tool: str = ""
    dispatched: bool = False
    grok_error: bool = False
    session_id: str = ""
    result: dict | None = None

    def track(self, update: dict) -> _NativeAction:
        call_id = str(update.get("toolCallId") or "")
        tool_meta = (update.get("_meta") or {}).get("x.ai/tool") or {}
        action = self.actions.get(call_id)
        if action is None:
            if any(self.segments[-1]):
                self.segments.append([])
            kind = str(update.get("kind") or tool_meta.get("kind") or "other")
            action = self.actions[call_id] = _NativeAction(
                title=str(update.get("title") or tool_meta.get("name") or "tool"),
                kind=kind,
                read_only=bool(tool_meta.get("read_only")) or kind in _READ_ONLY_KINDS,
            )
        if update.get("kind"):
            action.kind = str(update["kind"])
            action.read_only = action.read_only or action.kind in _READ_ONLY_KINDS
        if update.get("title"):
            action.title = str(update["title"])
        if update.get("status"):
            action.status = str(update["status"])
        return action

    def changes(self) -> list[str]:
        """Actions that may have changed something: any non-read-only tool that started.

        A failed edit can still have written part of a file, so failure does not clear it.
        """
        return [a.title for a in self.actions.values() if not a.read_only]

    def texts(self) -> list[str]:
        return ["".join(parts) for parts in self.segments if "".join(parts).strip()]


_TURN: contextvars.ContextVar[_Turn | None] = contextvars.ContextVar("grok_acp_turn", default=None)


def _changes_note(turn: _Turn) -> str:
    changes = turn.changes()
    if not changes:
        return ""
    listed = "; ".join(changes[:8]) + (f"; and {len(changes) - 8} more" if len(changes) > 8 else "")
    return f" Grok had already started or completed these actions, so check them before resending: {listed}."


def _blocked_error(turn: _Turn) -> RuntimeError:
    error = RuntimeError(
        f"Grok ACP stopped Grok's own tool '{turn.blocked_tool}' because this request allows no tools."
        + _changes_note(turn)
    )
    error.grok_blocked_tool = True  # type: ignore[attr-defined]
    error.grok_changed_state = bool(turn.changes())  # type: ignore[attr-defined]
    return error


def _split_images(messages: list[Any]) -> tuple[list[Any], list[dict]]:
    """Swap inline image parts for numbered placeholders and return them as ACP image blocks."""
    images: list[dict] = []
    out: list[Any] = []
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            out.append(message)
            continue
        parts: list[Any] = []
        for part in content:
            if not (isinstance(part, dict) and part.get("type") == "image_url"):
                parts.append(part)
                continue
            ref = part.get("image_url")
            url = str(ref.get("url") if isinstance(ref, dict) else ref or "")
            match = _DATA_URL.match(url)
            if match:
                images.append({"type": "image", "mimeType": match.group(1), "data": match.group(2).strip()})
                parts.append({"type": "text", "text": f"[Image {len(images)} attached]"})
            else:
                parts.append({"type": "text", "text": f"[Image not attached: {url[:200]}]"})
        out.append({**message, "content": parts})
    return out, images


def _no_tools_prompt(prompt_text: str) -> str:
    from agent.acp_client import _PROMPT_PREAMBLE

    head = "\n\n".join(_PROMPT_PREAMBLE)
    body = prompt_text[len(head):] if prompt_text.startswith(head) else "\n\n" + prompt_text
    return "\n\n".join(_NO_TOOLS_PREAMBLE) + body


def _usage(meta: dict) -> SimpleNamespace | None:
    """OpenAI-shaped usage from Grok's prompt receipt. ``None`` means Grok sent no receipt."""
    raw = meta.get("usage")
    if not isinstance(raw, dict):
        return None

    def count(key: str) -> int:
        value = raw.get(key)
        return int(value) if isinstance(value, (int, float)) else 0

    prompt, output = count("inputTokens"), count("outputTokens")
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=output,
        total_tokens=prompt + output,
        prompt_tokens_details=SimpleNamespace(
            cached_tokens=count("cachedReadTokens"),
            cache_write_tokens=count("cacheCreationTokens"),
        ),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=count("reasoningTokens")),
    )


def _effective_model(meta: dict) -> str:
    """The model that did the work: the busiest ``modelUsage`` entry, else ``modelId``."""
    by_model = (meta.get("usage") or {}).get("modelUsage") if isinstance(meta.get("usage"), dict) else None
    if isinstance(by_model, dict) and by_model:
        return max(by_model, key=lambda name: (by_model[name] or {}).get("outputTokens") or 0)
    return str(meta.get("modelId") or "")


def classify_grok_error(error: BaseException, *, message: str = "", **_: Any) -> dict | None:
    """Provider verdict for Hermes' error classifier.

    An exhausted subscription is billing: no retries, go to the configured
    fallback. A failure after Grok already changed something must not be
    retried or handed to another provider, which would repeat the change.
    """
    text = f"{message} {error}"
    if getattr(error, "grok_changed_state", False):
        return {"reason": "server_error", "retryable": False, "should_fallback": False}
    if getattr(error, "grok_blocked_tool", False):
        return {"reason": "server_error", "retryable": False, "should_fallback": True}
    if _QUOTA_EXHAUSTED.search(text):
        return {"reason": "billing", "retryable": False, "should_fallback": True}
    return None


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

    _cancelled = False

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

        if self._cancelled:
            self._reraise(RuntimeError("Grok ACP request was cancelled before grok started."))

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
                start_new_session=os.name == "posix",
            )
        except (RuntimeError, TimeoutError, OSError) as exc:
            self._reraise(exc)
        if proc.stdin is None or proc.stdout is None:
            proc.kill()
            self._reraise(RuntimeError("Grok ACP process did not expose stdin/stdout pipes."))
        with self._active_process_lock:
            self._active_processes.add(proc)
            self.is_closed = False
            cancelled = self._cancelled
        if cancelled:
            self._release_process(proc)
            self._reraise(RuntimeError("Grok ACP request was cancelled while grok was starting."))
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
                turn = _TURN.get() or _Turn()
                turn.session_id = session_id
                text_parts: list[str] = []
                reasoning_parts: list[str] = []
                turn.dispatched = True
                turn.result = request(
                    "session/prompt",
                    {"sessionId": session_id, "prompt": [{"type": "text", "text": prompt_text}, *turn.images]},
                    text_parts=text_parts,
                    reasoning_parts=reasoning_parts,
                ) or {}
                return "".join(text_parts), "".join(reasoning_parts)
        except (RuntimeError, TimeoutError, OSError) as exc:
            self._reraise(exc)

    def _request_error(self, method: str, err: Any) -> str:
        """Keep JSON-RPC ``data``. Grok puts the real reason there ("Rate limited" alone says nothing)."""
        text = super()._request_error(method, err)
        if (turn := _TURN.get()) is not None and method == "session/prompt":
            turn.grok_error = True
        data = err.get("data") if isinstance(err, dict) else None
        if data:
            text = f"{text}. {_redact_process_text(data if isinstance(data, str) else json.dumps(data))}"
        return text

    def _handle_server_message(self, msg, *, process, cwd, text_parts, reasoning_parts, allow_file_requests=True):
        method = msg.get("method")
        turn = _TURN.get()
        if method == "session/update" and turn is not None and text_parts is not None:
            update = (msg.get("params") or {}).get("update") or {}
            kind = update.get("sessionUpdate")
            content = update.get("content")
            chunk = str(content.get("text") or "") if isinstance(content, dict) else ""
            if kind == "agent_message_chunk":
                turn.segments[-1].append(chunk)
            elif kind == "agent_thought_chunk":
                turn.reasoning.append(chunk)
            elif kind in ("tool_call", "tool_call_update"):
                action = turn.track(update)
                if not turn.tools_allowed and not turn.blocked_tool:
                    turn.blocked_tool = action.title
                    self._terminate_process(process)
            return True
        if isinstance(method, str) and method != "session/update" and "id" not in msg:
            return True
        if turn is not None and method in ("fs/read_text_file", "fs/write_text_file"):
            path = str((msg.get("params") or {}).get("path") or "")
            if not turn.tools_allowed:
                turn.blocked_tool = turn.blocked_tool or method
                self._terminate_process(process)
                return True
            if any(turn.segments[-1]):
                turn.segments.append([])
            writes = method == "fs/write_text_file"
            turn.actions[f"fs-{len(turn.actions)}"] = _NativeAction(
                title=f"{'Write' if writes else 'Read'} `{path}`", kind="edit" if writes else "read",
                read_only=not writes)
        if method == "_x.ai/ask_user_question" and process.stdin is not None:
            reply = _ASK_USER_REPLY if turn is None or turn.tools_allowed else (
                "Hermes cannot show Grok's question dialog. Ask the question in your reply.")
            process.stdin.write(json.dumps(
                {"jsonrpc": "2.0", "id": msg.get("id"), "error": {"code": -32601, "message": reply}}
            ) + "\n")
            process.stdin.flush()
            return True
        return super()._handle_server_message(
            msg, process=process, cwd=cwd, text_parts=text_parts,
            reasoning_parts=reasoning_parts, allow_file_requests=allow_file_requests,
        )

    def cancel(self) -> None:
        """Hermes calls this on interrupt. Stop every live grok child so nothing keeps running.

        Hermes discards a client after interrupting it, so the latch is permanent: a request
        still formatting its prompt, or a child still inside ``Popen``, never reaches grok.
        """
        with self._active_process_lock:
            self._cancelled = True
            procs = tuple(self._active_processes)
        for proc in procs:
            self._terminate_process(proc)

    def _terminate_process(self, proc) -> None:
        """End grok and everything it started, on every teardown path (finish, timeout, cancel).

        grok runs in its own process group on POSIX. The group gets SIGTERM, grok gets the
        inherited terminate-then-kill, and whatever is left in the group gets SIGKILL.
        """
        pid = getattr(proc, "pid", None)
        group = isinstance(pid, int) and hasattr(os, "killpg")
        if group:
            with contextlib.suppress(OSError):
                os.killpg(pid, signal.SIGTERM)
        super()._terminate_process(proc)
        if group:
            with contextlib.suppress(OSError):
                os.killpg(pid, signal.SIGKILL)

    def _create_chat_completion(
        self, *, model=None, messages=None, timeout=None, tools=None, tool_choice=None, stream=False, **kwargs,
    ):
        from agent.acp_client import _effective_timeout, _format_messages_as_prompt
        from agent.acp_openai_bridge import completion_to_stream_chunks, extract_tool_calls_from_text

        requested = _normalize_model(model)
        effort = _normalize_effort(kwargs.pop("reasoning_effort", None))
        text_messages, images = _split_images(list(messages or []))
        turn = _Turn(images=images, tools_allowed=bool(tools) and tool_choice != "none")
        prompt_text = _format_messages_as_prompt(
            text_messages, tools=tools if turn.tools_allowed else None, tool_choice=tool_choice,
        )
        if not turn.tools_allowed:
            prompt_text = _no_tools_prompt(prompt_text)
        effort_token, turn_token = _REQUEST_EFFORT.set(effort), _TURN.set(turn)
        try:
            self._run_prompt(prompt_text, timeout_seconds=_effective_timeout(timeout), model=requested)
        except (RuntimeError, TimeoutError, OSError) as exc:
            if turn.blocked_tool:
                raise _blocked_error(turn) from exc
            note = _changes_note(turn)
            reported_by_grok = turn.grok_error
            if not note and turn.dispatched and turn.tools_allowed and not reported_by_grok:
                note = " Grok stopped mid-run, so it may already have changed files. Check before resending."
            if not note:
                raise
            failure = type(exc)(f"{exc}{note}")
            failure.grok_changed_state = True  # type: ignore[attr-defined]
            raise failure from exc
        finally:
            _REQUEST_EFFORT.reset(effort_token)
            _TURN.reset(turn_token)

        if turn.blocked_tool:
            raise _blocked_error(turn)
        result = turn.result or {}
        meta = result.get("_meta") if isinstance(result.get("_meta"), dict) else {}
        texts = turn.texts()
        if turn.actions and not "".join(turn.segments[-1]).strip():
            texts.append("[Grok ran its tools but did not write a final answer.]")
        tool_calls, _ = extract_tool_calls_from_text("\n\n".join(texts))
        _, content = extract_tool_calls_from_text(texts[-1] if texts else "")
        progress = [extract_tool_calls_from_text(text)[1] for text in texts[:-1]]
        reasoning = "\n\n".join(part for part in ["".join(turn.reasoning), *progress] if part.strip())
        if not turn.tools_allowed:
            tool_calls = None
        stop_reason = str(result.get("stopReason") or "")
        finish_reason = _FINISH_REASONS.get(stop_reason)
        if finish_reason is None or (finish_reason != "stop" and turn.changes()):
            # Hermes continues a "length" stop and hands a "content_filter" stop to another
            # provider. Either would repeat changes Grok already made, so report and stop.
            finish_reason = "stop"
            actions = turn.changes()
            done = f" It had already started or completed: {'; '.join(actions)}." if actions else ""
            content = (
                f"{content}\n\n[Grok stopped before finishing (stop reason: {stop_reason or 'none'}). "
                f"This reply is incomplete.{done}]"
            ).strip()
            tool_calls = None
        elif finish_reason == "stop" and tool_calls:
            finish_reason = "tool_calls"
        effective = _effective_model(meta)
        native_session = str(meta.get("sessionId") or turn.session_id)
        logger.info(
            "Grok ACP turn: native_session=%s model=%s stop=%s native_tools=%d",
            native_session, effective or requested or "default", stop_reason, len(turn.actions),
        )
        message = SimpleNamespace(
            content=content, tool_calls=tool_calls or None, reasoning=reasoning or None,
            reasoning_content=reasoning or None, reasoning_details=None,
        )
        completion = SimpleNamespace(
            id=native_session or None,
            choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
            usage=_usage(meta),
            model=effective or requested or _GROK_MODEL_LABEL,
            requested_model=requested,
            native_session_id=native_session or None,
            native_stop_reason=stop_reason or None,
        )
        if not stream:
            return completion
        chunks = completion_to_stream_chunks(completion)
        for chunk in chunks:
            chunk.id = completion.id
        return chunks

    def list_models(self, *, timeout_seconds: float = 15.0) -> list[str]:
        try:
            return super().list_models(timeout_seconds=timeout_seconds)
        except (RuntimeError, TimeoutError, OSError) as exc:
            self._reraise(exc)
