# Review log

The first "Pass 3 — clean" claim below was wrong. An independent review reproduced nine defects after it, including two in the credential scrub and the client-construction path that pass was supposed to have covered. That claim is withdrawn. The nine fixes and the review passes after them are further down.

## Pass 1 — not clean

Re-checked the methods the client actually sends against a live `grok agent --no-leader stdio` process (integration tests, not the Phase 1 notes alone): `initialize`, `session/new`, `session/set_config_option` with a string `value`, the object form of that value (rejected, `-32602`), `session/prompt` / `agent_message_chunk`, and unauthenticated `session/new` (`Authentication required`). Those shapes match the inherited client.

Findings:

1. Security. `CopilotACPClient._build_subprocess_env` keeps Hermes provider credentials (`inherit_credentials=True`). That is reasonable for Copilot. Grok's shell runs inside the same child, and Phase 1 showed it executes without an ACP permission request. `OPENAI_API_KEY` and `XAI_API_KEY` would have been visible to that shell.
2. Security. A crashed process reports its stderr tail. A token in that tail would be raised as the `RuntimeError` text and could be logged by Hermes.

Fixes: scrub provider credentials at `Popen` time using Hermes' own credential scrub (`inherit_credentials=False`), and redact bearer / `sk-` / JWT-shaped substrings in translated errors. Tests cover both.

## Pass 2 — not clean

Re-read the spawn path after the scrub landed.

Finding:

1. Security. The scrub was installed by replacing `agent.copilot_acp_client.subprocess.Popen` for the whole call. Any other code in the process that spawned through that same binding during the window — including a concurrent Copilot ACP client, which needs those credentials — would have been scrubbed too.

Fix: the replacement only scrubs when a thread-local flag is set, and only the grok spawn thread sets it. A unit test calls `Popen` from a second thread during spawn and checks that thread still receives `OPENAI_API_KEY` while the grok child does not.

## Pass 3 — clean

Checked the tree after the pass 2 fix. `30 passed` (unit + live grok integration). `hermes plugins validate` reported `ok: true`, security scan `safe`.

1. Protocol. No new method names. Live run still selects a model with string `session/set_config_option`, rejects the object form, returns `pong` from `session/prompt`, and fails a scratch `GROK_HOME` at `session/new` with `Authentication required` without touching `~/.grok/auth.json`.
2. Security. Argv is a list, `HERMES_GROK_ACP_ARGS` is `shlex.split`, metacharacters in the command are one argv element, the file bridge refuses paths outside the cwd (including a symlink), `.env` reads, NT-namespace paths, and `HERMES_WRITE_SAFE_ROOT`. Provider secrets stay out of the grok child and out of crash text. The second thread is not scrubbed.
3. Error handling. Missing binary, initialize timeout, crash with stderr, a non-JSON stdout line, and the unauthenticated CLI each have a test that fails the right way. MCP-style stderr on a live process does not fail the session.
4. Hermes fit. Profile fields match the copilot-acp / kiro-acp external-process shape. Drop-in discovery under a scratch `HERMES_HOME` registers `grok-acp`. Validate is clean.

No further defects in those four checks.

That last sentence was not true. See the correction at the top of this file and the passes below.

## Independent review — nine reproduced defects

Fixed, each with a test that fails on the old path.

1. `GrokACPProfile.create_client` filled in `process_command` / `process_args` whenever the caller omitted them. The chat path (`create_openai_client` → `create_client(**client_kwargs)`) does not pass `command` or `args` when the agent has no launch override, so `HERMES_GROK_ACP_COMMAND`, `GROK_CLI_PATH`, and `HERMES_GROK_ACP_ARGS` never reached `GrokACPClient`. `create_client` now forwards those kwargs only when they are non-blank. Absent kwargs fall through to `resolve_grok_command` / `resolve_grok_args`. Test: `test_chat_path_without_command_kwargs_honors_env`.

2. The Popen wrapper scrubbed only when `env` was a dict. A call with no `env=` kept the raw `os.environ`. The wrapper now builds a scrubbed env from `os.environ` when `env` is missing or not a dict. Test: `test_scrub_when_popen_is_called_without_env` (patches the base `_spawn` to call `Popen` with no env).

3. `original_popen` was read before `_SPAWN_LOCK`, and `finally` always wrote it back. A second spawn could capture the first spawn's wrapper and restore that wrapper as the process-wide `Popen`. The wrapper is now installed once, inside the lock, and is not restored. A second install sees the marker and does not stack another closure. Test: `test_concurrent_spawns_do_not_stack_popen_wrappers`.

4. Crash-stderr redaction used a private regex and missed Stripe, AWS, Google, and the rest of `agent.redact`'s prefix list. Error text now goes through `redact_for_egress` (that list, plus bearer/JWT). Test: `test_crash_stderr_redacts_stripe_aws_and_google_keys`.

5. `PermissionError` from `Popen` (binary present, not executable) is an `OSError`. `_translate_error` ignored it, and `list_models` / `_run_prompt` did not catch `OSError`, so it propagated with no redaction. Spawn errors of that type become a Grok `RuntimeError`, and those methods catch `OSError`. Test: `test_permission_error_is_translated_on_list_models`.

6. The scrubber-import fallback only substring-matched key names, so `GATEWAY_RELAY_ID` survived. The fallback now also applies `_ALWAYS_STRIP_KEYS` and the provider blocklist. Test: `test_fallback_strip_removes_tier1_names_when_scrubber_import_fails` (forces `ImportError` on `tools.environments.local`).

7. A completion with no real model id kept the base class label `copilot-acp`. The result is relabeled `grok-acp` unless a real model id was requested. Test: `test_completion_model_is_not_labeled_copilot` (`model=None`, `model="grok-acp"`, `model="grok-4.5"`, and a stream chunk).

8. `_SPAWN_LOCK` was held for the whole `super()._spawn()`. It now covers only the one-time wrapper install, so two spawns can sit inside `Popen` together. The concurrent test's barrier fails if the lock still wraps the spawn.

9. `HERMES_GROK_ACP_ARGS="''"` shlex-splits to `['']`, which the old "if not args" guard treated as present, so grok was spawned with an empty argv element. Blank tokens are dropped, and an all-blank list uses the default argv. Test: `test_empty_quoted_args_fall_back_to_the_default`.

## Post-fix pass 1 — not clean

Re-read the new `OSError` branch against mid-session failures. `TimeoutError` is an `OSError` subclass and was excluded, but every other `OSError` — including `BrokenPipeError` after a process had already started — was reported as "Grok ACP could not start". Narrowed `FileNotFoundError` and `PermissionError` to the install hint, and left other `OSError`s as `Grok ACP error:` plus the redacted text.

## Post-fix pass 2 — clean

Re-ran the suite after that wording fix: 38 passed, including the three live grok integration tests (string `session/set_config_option`, `pong`, scratch-home `Authentication required`). `hermes plugins validate` was `ok: true`, security scan `safe`.

Checked against the nine old repros, not against the previous write-up:

1. Protocol. No ACP method or parameter shape changed. Live integration still selects a model with a string `value`, rejects the object form, and returns `pong`.
2. Security. No-env `Popen` gets a scrubbed `os.environ` and still has `HOME`. Tier-1 `GATEWAY_RELAY_ID` is removed when the real scrubber import fails. Stripe, AWS, and Google shapes are redacted via `redact_for_egress`. Concurrent spawns do not stack wrappers, and the install lock is not held across `Popen`. A second thread during spawn still receives its own `OPENAI_API_KEY`.
3. Error handling. `list_models` turns `PermissionError` into a redacted Grok `RuntimeError`. Missing binary, timeout, crash stderr, malformed JSON, and the unauthenticated CLI tests still pass.
4. Hermes fit. `create_client(api_key=..., base_url=...)` with no launch kwargs honors `HERMES_GROK_ACP_*`. An explicit `command` / `args` pair still wins, which is what the auxiliary path passes after Hermes has already resolved those env vars. Validate is clean.

## Post-fix pass 3 — clean

Checked that each new test fails if its fix is reverted, by reading the assertion against the old branch rather than by trusting the test name:

- Env overrides: the test calls `create_client` with only `api_key` and `base_url`.
- No-env scrub: the base `_spawn` is replaced with a `Popen` that passes no `env`.
- Wrapper race and lock scope: two threads must be inside `Popen` at once, and unwrapping `_grok_acp_original` is at most one step.
- Redaction: the stderr fixture is `sk_live_`, `AKIA…`, and `AIza…`, which the old private regex did not match.
- `PermissionError`: `list_models` must raise `RuntimeError`, and the Stripe body must be absent.
- Fallback strip: `__import__` raises for `tools.environments.local` only.
- Model label: `completion.model` and the first stream chunk are asserted.
- Quoted-empty args: the env value is the two-character string `''`, and `args=[""]` is also rejected.

No further defect in those checks.

## Reasoning effort and the four follow-up findings

Live grok 1.0.41: `grok agent --reasoning-effort low --no-leader stdio` starts the session at `low`. `session/set_config_option` with `"value": "high"` (a string) changes `reasoning_effort` to `high`. The object form is `-32602`. `ultra` is `unknown reasoning_effort value`. An extra field on `session/prompt` is ignored. Effort is therefore a session config option, same as the model, not spawn-time only.

The client applies Hermes' `reasoning_effort` kwarg (from `build_api_kwargs_extras`, which reads `agent.reasoning_effort` / `agent.reasoning_overrides`) with that RPC. `ultra`/`max` clamp to `xhigh`. Disabled reasoning is omitted.

Follow-up fixes, each reverted once so its test failed, then restored:

1. When both scrubber imports fail, the embedded Tier-1 name set still removes `GATEWAY_RELAY_ID`.
2. A plain `OSError` is `Grok ACP error:`, not the install hint.
3. `list_models` does not translate a spawn error a second time; `_reraise` returns the same object.
4. An unterminated quote in `HERMES_GROK_ACP_ARGS` raises `RuntimeError` naming that variable, not a bare `ValueError`.

Post-fix check of those four plus the reasoning RPC found no further defect.
