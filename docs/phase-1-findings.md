# Phase 1 findings

Probed grok `1.0.41` (`4220f3b224a6`) at `~/.grok/bin/grok` on 2026-09-22. Authenticated calls used a scratch `GROK_HOME` with a copy of the login file and a minimal `config.toml` (`permission_mode = "default"`, reasoning effort `low`, no MCP servers). The real `~/.grok/auth.json` inode, size, and mode were unchanged afterward. Logout ran only against an empty scratch home.

The published `hermes-kiro-provider` plugin subclasses `agent.copilot_acp_client.CopilotACPClient` instead of reimplementing the JSON-RPC loop. Grok's handshake matches that client, so this plugin does the same.

## 1. `initialize` / `session/new` shape

`initialize` with `protocolVersion: 1` and the Copilot fs capabilities returns `protocolVersion: 1`, `agentCapabilities` (`loadSession`, prompt capabilities, `mcpCapabilities.http/sse`, `sessionCapabilities`), and `authMethods` (`id: "grok.com"`).

`session/new` with `{cwd, mcpServers: []}` returns all of:

- `sessionId`
- `configOptions[]` in ACP v1 shape. The model option is `id: "model"`, `category: "model"`, `type: "select"`, `currentValue`, and `options[].value` / `options[].name`. A second option is `reasoning_effort` (`category: "thought_level"`).
- legacy `models.currentModelId` and `models.availableModels[].modelId`

Advertised models matched `grok models`: `grok-4.7`, `grok-4.7-build-fast`, `grok-4.6`, `grok-4.5`. `grok-4.7`'s `totalContextTokens` was `500000`.

`CopilotACPClient._session_model_ids` prefers `configOptions` and reads `options[].value`. That parser accepts this payload as-is, and it ignores the reasoning option because the id and category are not `model`. No Grok-specific model-list parser is required.

`session/prompt` streams `session/update` notifications with `sessionUpdate: agent_message_chunk` and `content.text`. A prompt of "Reply with the single word pong" returned the text `pong` and `stopReason: end_turn`.

`fs/read_text_file` and `fs/write_text_file` are real client requests. Grok's write tool used `fs/write_text_file`. When that request was declined, the model fell back to its built-in shell. `session/request_permission` was not sent in any of the runs below.

## 2. Model selection

| Call | Result |
|---|---|
| `session/set_config_option` with `"value": "grok-4.5"` (string) | Success. `configOptions` `currentValue` became `grok-4.5`. This is the shape `CopilotACPClient` sends. |
| `session/set_config_option` with `"value": {"value": "grok-4.5"}` | JSON-RPC `-32602` `Invalid params`: `data did not match any variant of untagged enum SessionConfigOptionValue`. The object form in Grok's own user guide does not work on 1.0.41. |
| `session/set_model` with `modelId: "grok-4.6"` | Success. Result was `{"_meta": {"model": {"Ok": "grok-4.6"}}}` plus a `config_option_update`. |
| Spawn `grok agent --model grok-4.6 --no-leader stdio` | `session/new` `currentValue` was `grok-4.6`. |

Model selection is not spawn-time only. Because `session/new` advertises a model config option, the inherited client sends `session/set_config_option` with a string value and does not respawn per model. Spawn-time `--model` also works, but it is unnecessary and would force a new process for every model switch.

`--model` and `--always-approve` are flags of `grok agent`, not of `grok agent stdio`. Placing them after `stdio` exits 2 with `unexpected argument`.

## 3. `--always-approve`

Not used. It is not required to keep stdio from stalling, and it did not change tool behavior in this probe.

Runs, all with ACP permission requests declined and `fs/write_text_file` declined:

| Launch | Permission RPCs | Shell | `TOOL_RAN.txt` created | Prompt finished |
|---|---|---|---|---|
| `--permission-mode default` | 0 | `printf 'ran' > TOOL_RAN.txt` completed | yes | `end_turn` |
| `grok agent --always-approve stdio` | 0 | same | yes | `end_turn` |
| `--permission-mode dontAsk` | 0 | same | yes | `end_turn` |
| top-level `--deny Bash(*)` | 0 | shell still completed | yes | `end_turn` |
| top-level `--disallowed-tools run_terminal_command,...` | 0 | shell still completed | yes | `end_turn` |

`--permission-mode` is a top-level `grok` flag. `grok agent --permission-mode ...` is rejected. `--deny` and `--disallowed-tools` are accepted before the `agent` subcommand and had no effect on `agent stdio` in this build. The headless docs already say `--disallowed-tools` is headless-only.

Grok's shell therefore runs inside the CLI process. It is not an ACP permission dialog, and declining `session/request_permission` never got a chance to cancel it. The file bridge still applies to `fs/read_text_file` and `fs/write_text_file`. Hermes tool calls stay on the inherited `<tool_call>` text bridge. There is no client-supplied tool list on `session/new`; `mcpCapabilities` would mean standing up an MCP server, which is a different design and not this plugin.

`--no-leader` is part of the default argv so a Hermes request does not attach to a shared Grok leader.

## 4. Unauthenticated CLI

Scratch `HOME` and `GROK_HOME`, then `grok logout --leader-socket <scratch>`:

- exit 0
- stderr: `No cached session to log out of.`
- `grok models` exit 0, stdout starts with `You are not authenticated.` and still lists a smaller catalog (`grok-4.6`, `grok-4.5`)

`grok agent --no-leader stdio` in that home:

- `initialize` succeeds. It does not exit. Stderr was empty. The result includes `authMethods`.
- `session/new` returns JSON-RPC error `-32000`, message `Authentication required`, data `no auth method id provided`. The process stays up.

The client has to surface that JSON-RPC error. Waiting for the process to exit would hang. The real login file was not modified.

## Decision

Subclass `CopilotACPClient`. Default argv is `agent --no-leader stdio`. Do not pass `--always-approve`. Keep text-marker tool calls and the inherited file-safety bridge. Translate Copilot error text, and turn `Authentication required` into a `grok login` message.
