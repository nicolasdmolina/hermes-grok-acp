# hermes-grok-acp

Use the logged-in [`grok`](https://x.ai/grok) CLI (xAI Grok subscription) as a model provider inside [Hermes Agent](https://github.com/NousResearch/hermes-agent). Grok runs as an ACP subprocess. Hermes keeps its normal provider interface, tool loop, and approvals.

This follows the published [`hermes-kiro-provider`](https://github.com/tobenwarrior/hermes-kiro-provider) plugin: a `ProviderProfile` with `auth_type="external_process"` whose client subclasses Hermes' in-tree `CopilotACPClient`. Session lifecycle, streaming, permission cancellation, and the `fs/read_text_file` / `fs/write_text_file` bridge (including `agent/file_safety.py`) are inherited.

The original build spec is preserved in [docs/original-spec.md](docs/original-spec.md). What the live CLI actually did is in [docs/phase-1-findings.md](docs/phase-1-findings.md).

## Prerequisites

- Hermes Agent with the external-process provider seam (`CopilotACPClient`)
- `grok` on `PATH`, logged in (`grok models` says `You are logged in`)

First verified against grok 1.0.41 (`grok agent --no-leader stdio`, ACP protocol version 1).

## Install

Drop the repo in as a model-provider plugin:

```bash
git clone https://github.com/nicolasdmolina/hermes-grok-acp.git
mkdir -p "${HERMES_HOME:-$HOME/.hermes}/plugins/model-providers"
cp -a hermes-grok-acp "${HERMES_HOME:-$HOME/.hermes}/plugins/model-providers/grok-acp"
```

The next Hermes process registers the `grok-acp` provider. Auth is the `grok` CLI's own login (`~/.grok`, or `GROK_HOME`). This plugin does not take an API key. `hermes model` asks `grok models` whether that login exists and, on a terminal, runs `grok login` when it does not. The model list is the same short ACP `session/new` probe as `fetch_models`.

```yaml
model:
  provider: grok-acp
  default: grok-4.7
```

Or as a fallback:

```yaml
fallback_providers:
  - provider: grok-acp
    model: grok-4.7
```

```bash
hermes -z "Reply with the single word pong." --provider grok-acp -m grok-4.7
```

Provider name: `grok-acp`. Aliases: `xai-grok-acp`, `grok-acp-agent`.

## Configuration

| Env var | Purpose | Default |
|---|---|---|
| `HERMES_GROK_ACP_COMMAND` | Path to the grok binary | `grok` |
| `GROK_CLI_PATH` | Older alias for the same | — |
| `HERMES_GROK_ACP_ARGS` | Full argv, shlex-split, not a shell | `agent --no-leader stdio` |

`--model` and `--always-approve` belong on `grok agent`, before `stdio`. This plugin does not pass either. The model is selected after `session/new` with `session/set_config_option` (`value` is a string). `--no-leader` keeps the request off a shared Grok leader. `--always-approve` did not change stdio permission behavior on grok 1.0.41; see the findings note.

`HERMES_GROK_ACP_ARGS` replaces the whole argv. Do not include `--acp` (that flag is Copilot's, and grok rejects it). A broken quote raises a Grok error naming `HERMES_GROK_ACP_ARGS` instead of an uncaught parse error. Do not rebuild this argv just to set reasoning effort.

## Reasoning effort

On grok 1.0.41, reasoning effort is a session config option (`reasoning_effort`: `xhigh`, `high`, `medium`, `low`), same channel as the model. After `session/new`, the client sends `session/set_config_option` with a string `value`. Spawn-time `--reasoning-effort` only sets the session's starting value; a Hermes request overrides it without respawning.

Hermes already decides the effort: `agent.reasoning_effort` globally, and `agent.reasoning_overrides` per model. This provider maps that onto the session. For example, to run the grok-acp fallback at high while other providers stay on the global level:

```yaml
agent:
  reasoning_effort: medium
  reasoning_overrides:
    grok-4.7: high
```

Grok has no `none` level. An explicit disable leaves the session default alone. `ultra` and `max` clamp down to `xhigh`.

## How tool calls work

Hermes tools are sent in the prompt as OpenAI function schemas. The model emits `<tool_call>{...}</tool_call>` text, and the inherited bridge turns those blocks back into OpenAI tool calls. Hermes then runs the tools.

Grok also has its own tools. File reads and writes that arrive as `fs/read_text_file` / `fs/write_text_file` go through Hermes' file-safety gates (cwd jail, credential reads, write denylist, approval-gated paths fail closed). Grok's shell tool runs inside the `grok` process. On 1.0.41 it did not emit `session/request_permission`, and `--deny` / `--disallowed-tools` on `grok agent stdio` did not stop it. Those commands are Grok's own, under the account that owns the CLI, not a Hermes terminal approval. The child environment has Hermes provider credentials removed before spawn, so that shell cannot read `OPENAI_API_KEY`, `XAI_API_KEY`, and the other names Hermes already treats as provider secrets. Grok's own login file is unchanged.

## What Hermes gets back

Verified against grok 1.0.98 (MacBook) and the same ACP shape on 1.0.77 (Mini).

- **Interrupts stop Grok.** Hermes calls `cancel()` when you stop a turn. The plugin ends every live `grok` child, so Grok does not keep editing files after Hermes says the turn stopped.
- **Unfinished runs say so.** `end_turn` maps to `stop`, `max_tokens` to `length`, `refusal` to `content_filter`. Any other stop reason (such as `cancelled` or `max_turn_requests`), and any `length` or `refusal` stop after Grok changed something, keeps the partial reply and appends a note listing the changes Grok had started or made. Hermes does not continue such a run or hand it to another provider. If Grok ran tools but wrote no final answer, the reply says so. If the run fails after Grok changed something, the error names those changes and Hermes does not retry it or hand it to another provider.
- **Grok's question dialog.** Grok's `ask_user_question` is answered with an error telling Grok to ask in its reply or call Hermes' clarify tool.
- **Images.** Inline `data:` images become ACP image blocks next to the prompt, with `[Image N attached]` where each one sat. The profile sets `supports_vision`.
- **Exhausted quota.** The JSON-RPC `data` field is kept, so the error carries the real reason. `free-usage-exhausted`, `usage balance exhausted` and `402 Payment Required` classify as `billing`: no retries, straight to your configured fallback. A plain rate limit stays a retryable `rate_limit`.
- **No-tool requests.** When Hermes sends no tools (or `tool_choice: none`), the prompt drops the tool catalog and says tools are off. If Grok starts one of its own tools anyway, or asks Hermes to read or write a file, the plugin stops the run, reports which tool it was, and Hermes goes to the fallback instead of retrying. Grok offers no ACP setting that turns its tools off before they start.
- **Clean answers.** Text Grok writes between its own tool calls goes to reasoning. The message content is the text after the last tool call.
- **Usage and model.** Token counts come from Grok's prompt receipt (input including cached, cached, cache writes, output, reasoning). With no receipt, `usage` is `None`, not zero. `model` is the model Grok reports doing the work (`grok-4.7-build`, for example). The completion also carries `native_session_id` (the folder name under `~/.grok/sessions`) and `native_stop_reason`.

## Development

Unit tests need a Hermes checkout (default `~/.hermes/hermes-agent`) and that checkout's virtualenv:

```bash
~/.hermes/hermes-agent/venv/bin/python -m pytest tests -q -m "not integration"
~/.hermes/hermes-agent/venv/bin/python -m pytest tests -q
hermes plugins validate .
```

The integration tests spawn the real CLI. They copy the login file into a scratch `GROK_HOME` and delete it afterward. Set `GROK_ACP_INTEGRATION=0` to skip them.

## License

MIT
