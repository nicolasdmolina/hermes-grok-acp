# hermes-grok-acp

Hermes model-provider plugin that drives the logged-in `grok` CLI (xAI Grok subscription) as an ACP subprocess, the same way the in-tree `copilot-acp` provider drives GitHub Copilot CLI and the community `kiro-acp` plugin drives AWS Kiro CLI.

**Status:** spec only — not built yet. Handing this to Claude Opus to implement.

## Why this works

- `grok agent stdio` already speaks ACP (Agent Client Protocol) JSON-RPC over stdio — confirmed via `grok --help`: `--output-format streaming-json` is documented as "NDJSON: one ACP session update per line, **the agent's native format**", and `grok agent stdio` ("Run the agent over stdio") is the literal ACP transport subcommand. No wrapper protocol needed on Grok's side.
- Hermes has a first-class, documented seam for exactly this: `ProviderProfile(auth_type="external_process")`. The in-tree reference implementation at `~/.hermes/hermes-agent/plugins/model-providers/copilot-acp/` is, per its own docstring, "the same three lines without touching core" — register a profile, point `create_client()` at an ACP stdio shim class, done.
- The plugin draws the Grok subscription's own rate/quota allowance (same account `grok models` already reports as logged in), not an xAI API key — same pattern as how `claude-subscription-directsdk-experimental` now draws Nicky's Claude Pro allowance in this Hermes install's fallback chain.

## Reference implementation to clone

`~/.hermes/hermes-agent/agent/copilot_acp_client.py` (`CopilotACPClient`) is the ground-truth pattern. Read it end to end before writing anything — it is short (~500 lines) and every method needed for Grok has a direct analog there. Do not reinvent the JSON-RPC plumbing; port it.

## 1. Provider profile

New file, e.g. `grok_acp_provider.py` (in-tree layout) or `__init__.py` (standalone plugin repo layout, matching `plugins/model-providers/copilot-acp/__init__.py`):

```python
from typing import Any
from providers import register_provider
from providers.base import ProviderProfile


class GrokACPProfile(ProviderProfile):
    """xAI Grok (subscription) via ACP subprocess — external process, no REST models endpoint."""

    def create_client(self, **client_kwargs: Any) -> Any:
        from agent.grok_acp_client import GrokACPClient
        return GrokACPClient(**client_kwargs)

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 15.0
    ) -> list[str] | None:
        from hermes_cli.auth import resolve_external_process_provider_credentials
        try:
            creds = resolve_external_process_provider_credentials(self.name)
            if not str(creds.get("base_url") or "").startswith("acp://"):
                return None
            client = self.create_client(
                api_key=creds.get("api_key"), base_url=creds.get("base_url"),
                command=creds.get("command"), args=creds.get("args"))
            return client.list_models(timeout_seconds=timeout) or None
        except Exception:
            return None


grok_acp = GrokACPProfile(
    name="grok-acp", aliases=("xai-grok-acp", "grok-acp-agent"),
    api_mode="chat_completions",
    env_vars=(),  # auth owned entirely by the grok CLI's own login state (~/.grok)
    base_url="acp://grok",
    auth_type="external_process",
    process_command="grok",
    process_args=("agent", "stdio", "--always-approve"),
    process_command_env_vars=("HERMES_GROK_ACP_COMMAND", "GROK_CLI_PATH"),
    process_args_env_var="HERMES_GROK_ACP_ARGS",
    fallback_models=("grok-4.7", "grok-4.7-build-fast", "grok-4.6", "grok-4.5"),
)

register_provider(grok_acp)
```

Notes:
- `process_args` is `("agent", "stdio", ...)`, **not** `("agent", "--output-format", "streaming-json", "stdio")` — `agent stdio` is already the raw ACP transport; `--output-format` belongs to the separate non-ACP headless text modes (`-p`/`--single`) and does not apply here.
- `--always-approve` is Grok's own "auto-approve all tool executions" flag (documented under `grok agent`). Include it as a safety valve in case Grok's local tool-execution path can block on an interactive prompt that can never arrive over a headless pipe — verify empirically whether it's actually reachable once ACP-level tool permission is always declined (see §3). If it turns out to be a no-op in `stdio` mode, drop it.
- `fallback_models` seeded from today's `grok models` output (`grok-4.7` default, `grok-4.7-build-fast`, `grok-4.6`, `grok-4.5`). Live enumeration should come from the ACP session itself (§2) when possible; treat this tuple as the picker fallback only.

## 2. ACP client (`agent/grok_acp_client.py`)

Port `CopilotACPClient` method-for-method. Required surface (mirrors the reference exactly):

| Method | Purpose |
|---|---|
| `__init__(**kwargs)` | Resolve command/args/cwd, set up `self.chat.completions.create`, process tracking |
| `close()` | Terminate all tracked child processes |
| `_create_chat_completion(*, model, messages, timeout, tools, tool_choice, stream, **_)` | Format messages → prompt text, run it, extract tool calls, return OpenAI-shaped completion (or stream chunks) |
| `_spawn()` | `subprocess.Popen([command, *args], stdin=PIPE, stdout=PIPE, stderr=PIPE, text=True, ...)` |
| `_session(timeout_seconds, *, allow_file_requests=True)` | Context manager: spawn → `initialize` → `session/new` → yield `(session, request_fn)` → terminate on exit |
| `list_models(timeout_seconds=15.0)` | Open a session with `allow_file_requests=False`, extract model ids from the `session/new` result |
| `_run_prompt(prompt_text, *, timeout_seconds, model=None)` | Select model if needed (§2.2), send `session/prompt`, collect streamed text |
| `_handle_server_message(msg, ...)` | Dispatch `session/update` (text/thought chunks), `session/request_permission`, `fs/read_text_file`, `fs/write_text_file` |

Set `HERMES_SKIP_TRANSPORT_WRAP = True` and `HERMES_SKIP_ASYNC_WRAP = True` on the class (same as `CopilotACPClient`) — this client is already a complete synchronous ACP driver and must not be re-wrapped by core's generic HTTP dispatch.

### 2.1 JSON-RPC wire protocol (identical framing to Copilot's)

- One JSON object per line over stdin/stdout, `{"jsonrpc": "2.0", "id": N, "method": ..., "params": ...}`.
- `initialize` params: `{"protocolVersion": 1, "clientCapabilities": {"fs": {"readTextFile": true, "writeTextFile": true}}, "clientInfo": {"name": "hermes-agent", "title": "Hermes Agent", "version": "0.0.0"}}`. **Verify against Grok's actual `initialize` response** — protocol version and capability negotiation could differ from Copilot's; read whatever Grok returns and adjust.
- `session/new` params: `{"cwd": acp_cwd, "mcpServers": []}` → expect `{"sessionId": "...", ...}` plus (per ACP v1) a model config option or (legacy) a `models.availableModels` list — whichever shape Grok returns, use it for `list_models`.
- `session/prompt` params: `{"sessionId": ..., "prompt": [{"type": "text", "text": prompt_text}]}`.
- Server → client during a prompt: `session/update` notifications with `params.update.sessionUpdate` of `agent_message_chunk` (→ text) or `agent_thought_chunk` (→ reasoning), each carrying `content.text`.
- One deadline for the whole session (initialize + session/new + prompt), not per-request — a hung process must not eat 2x timeout.

### 2.2 Model selection

**Do not** pass `-m/--model` as a spawn flag — same reasoning as Copilot: a spawn-time model flag either isn't validated per-request or forces a respawn per model switch. Instead, after `session/new`, send whichever of these the session advertises:
- ACP v1 stable: `session/set_config_option` with `{"sessionId", "configId": "model", "value": requested_model}` (only if `requested_model` is in the advertised options list).
- Legacy fallback: `session/set_model` with `{"sessionId", "modelId": requested_model}` (only if in the advertised `availableModels` list).
- If the requested model isn't advertised, log a warning and continue on the session default — never send an unrecognized id blind.

**Open question for Opus to verify:** does `grok agent stdio` advertise a model-config option or a legacy model list in `session/new` at all? If it advertises neither, model selection may only be possible via `grok agent --model <id> stdio` at spawn time instead (which would mean respawning per model, unlike Copilot). Check `session/new`'s raw response first; don't assume Copilot's exact shape carries over.

### 2.3 Tool-calling strategy — recommended: mirror Copilot's, don't build real ACP tool bridging

Copilot's client always answers `session/request_permission` with `{"outcome": {"outcome": "cancelled"}}` — it never lets the CLI actually execute a tool through ACP. Instead the prompt preamble instructs the model to emit `<tool_call>{...}</tool_call>` text blocks in OpenAI function-call JSON shape, and `_extract_tool_calls_from_text` (from `agent/acp_openai_bridge.py`) parses those back out client-side. Hermes' own agent loop then executes the tool calls — this is what "Hermes owns tools, approvals and compaction" means in practice.

Recommend the same for Grok: reuse `_PROMPT_PREAMBLE`, `_render_tool_bridge_sections`, `_extract_tool_calls_from_text`, and `_completion_to_stream_chunks` from `agent/acp_openai_bridge.py` unchanged. This is the proven, low-risk path and requires zero new tool-bridging code.

(A "real" ACP tool bridge — where Hermes supplies actual tool schemas at `session/new` and answers `session/request_permission` by executing Hermes tools and returning results — is possible in principle since Grok's `streaming-json` output format is described as ACP-native, but it's meaningfully more work and unproven even for Copilot. Don't attempt it for v1.)

`fs/read_text_file` / `fs/write_text_file` requests: bridge these for real, same as Copilot (`_fs_read_text_file` / `_fs_write_text_file`, gated by the existing `agent/file_safety.py` checks: `get_read_block_error`, `get_write_denied_error`, `is_write_approval_required`). These are reused verbatim — no Grok-specific logic needed.

### 2.4 Auth / errors

- No API key. `resolve_external_process_provider_credentials` returns a placeholder `api_key` keyed on the provider id; the subprocess owns real auth via `~/.grok`.
- "Not logged in": `grok agent stdio` will presumably fail the `initialize` or `session/new` call, or exit early with a stderr message. Mirror Copilot's pattern — catch process-exits-early with a stderr tail, raise `RuntimeError` with the actual stderr text surfaced (don't swallow it). Verify what an unauthenticated `grok agent stdio` actually does before writing the error-classification path — probe it locally (`grok logout && grok agent stdio` in a scratch shell, read stderr, `grok login` again after).
- Missing binary: `FileNotFoundError` on spawn → `RuntimeError` pointing at `HERMES_GROK_ACP_COMMAND` / `GROK_CLI_PATH`.

## 3. Plugin manifest

`plugin.yaml` (in-tree layout, mirrors `plugins/model-providers/copilot-acp/plugin.yaml`):

```yaml
name: grok-acp-provider
kind: model-provider
version: 1.0.0
description: xAI Grok via ACP subprocess (subscription, not API key)
author: <Nicky's plugin author name / handle>
```

For a **standalone publishable repo** (the actual target, per `kiro-acp`'s layout at `github.com/tobenwarrior/hermes-kiro-provider`): same `plugin.yaml`/`__init__.py` shape, plus `README.md`, `LICENSE`, `tests/`, a GitHub Actions test workflow, and a `.hermes-catalog.json` or catalog-admission file (see `admission.py` / `.hermes-catalog.json` in `~/.hermes/plugins/claude-subscription-directsdk-experimental/` for a worked example of what catalog admission metadata looks like in a real published plugin).

## 4. Wiring it into Hermes

Once installed (`hermes plugins install <name>` once published, or `--plugin-dir` for local dev), the config entry looks exactly like the Claude one already in `~/.hermes/config.yaml`:

```yaml
fallback_providers:
  - provider: grok-acp
    model: grok-4.7
```

Or as primary:

```yaml
model:
  default: grok-4.7
  provider: grok-acp
```

## 5. Testing

Port `~/.hermes/plugins/claude-subscription-directsdk-experimental/tests/` structure, or more directly `tests/agent/test_copilot_acp_client.py` in the Hermes source — same fixtures/mocking approach (fake subprocess, feed canned JSON-RPC lines, assert parsed output). Add:
- `list_models()` returns a non-empty list against a real logged-in `grok` CLI.
- `_run_prompt()` round-trip: send "reply with the single word pong", assert response text is `pong`.
- Model-switch request sent and honored (or gracefully skipped) when `model="grok-4.5"` differs from session default.
- Unauthenticated CLI (after `grok logout`) surfaces a clear error, not a hang.

Manual smoke test once wired into config, same two calls already used to validate the Claude plugin in this Hermes install:
```
hermes -z "Reply with the single word pong." --provider grok-acp -m grok-4.7
hermes -z "Reply with the single word pong."   # confirm it's actually in the fallback chain when tested there
```

## 6. Publishing (later, after it works locally)

1. Push the standalone repo (mirror `hermes-kiro-provider`'s structure).
2. Run `hermes plugins validate <path>` locally (the documented CI admission gate) before proposing catalog inclusion.
3. Catalog admission is a PR to Nous Research's `hermes-agent` repo adding an entry to `plugin-catalog/` (see `plugin-catalog/kiro-acp.yaml` for the exact shape: `name`, `repo`, `sha`, `description`, `maintainer`, `tier: community`, `category: models`, `docs_url`, `version`, `capabilities`). Treat that PR under the workspace's normal external-PR discipline — read `hermes-agent`'s current `CONTRIBUTING.md` and any plugin-admission-specific policy first; this hasn't been checked yet and may have its own review bar beyond what's spec'd here.

## Open questions Opus should resolve empirically before considering this done

1. Does `grok agent stdio`'s `initialize`/`session/new` response actually match ACP v1's shape closely enough to reuse `_session_model_ids` as-is, or does it need Grok-specific parsing?
2. Does `session/set_config_option` or `session/set_model` actually work against Grok, or is model selection spawn-time only (`grok agent --model <id> stdio`)? If the latter, the client needs to respawn per model instead of reusing Copilot's post-session-switch pattern.
3. Is `--always-approve` necessary/sufficient to prevent local tool-execution stalls in `stdio` mode, given ACP-level permission requests are already always declined?
4. What does an unauthenticated `grok agent stdio` actually output on stderr/exit — needed for the auth-failure error path.
