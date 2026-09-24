"""Unit tests for GrokACPClient. The grok process is scripted, not spawned."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from grok_acp_client import GrokACPClient, resolve_grok_args, resolve_grok_command
from scripted_grok import install_scripted_grok, session_result, stdin_methods, stdin_requests


def _client(tmp_path: Path) -> GrokACPClient:
    return GrokACPClient(acp_cwd=str(tmp_path))


def _happy_handlers(extra_prompt=None):
    def initialize(proc, request):
        proc.push_raw_stdout("not-json-banner\n")
        proc.result(request, {"protocolVersion": 1, "agentCapabilities": {"loadSession": True}})

    def session_new(proc, request):
        proc.result(request, session_result())

    def set_config(proc, request):
        value = request["params"]["value"]
        proc.result(request, session_result(current=value))

    def prompt(proc, request):
        if extra_prompt is not None:
            extra_prompt(proc, request)
            return
        proc.push({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"update": {"sessionUpdate": "agent_thought_chunk", "content": {"text": "thinking"}}},
        })
        proc.push({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"update": {"sessionUpdate": "agent_message_chunk", "content": {"text": "pong"}}},
        })
        proc.result(request, {"stopReason": "end_turn"})

    return {
        "initialize": initialize,
        "session/new": session_new,
        "session/set_config_option": set_config,
        "session/prompt": prompt,
    }


def test_default_argv_is_agent_stdio_without_always_approve(monkeypatch, tmp_path):
    monkeypatch.delenv("HERMES_GROK_ACP_COMMAND", raising=False)
    monkeypatch.delenv("GROK_CLI_PATH", raising=False)
    monkeypatch.delenv("HERMES_GROK_ACP_ARGS", raising=False)
    captured = {}

    def _popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        raise FileNotFoundError("missing")

    monkeypatch.setenv("GROK_HOME", str(tmp_path / "grok-home"))
    monkeypatch.setattr("agent.copilot_acp_client.subprocess.Popen", _popen)
    client = _client(tmp_path)
    with pytest.raises(RuntimeError, match="HERMES_GROK_ACP_COMMAND / GROK_CLI_PATH"):
        client._spawn()
    assert captured["cmd"] == ["grok", "agent", "--no-leader", "stdio"]
    assert "--always-approve" not in captured["cmd"]
    assert "--acp" not in captured["cmd"]
    assert captured["kwargs"].get("shell") in (None, False)
    assert isinstance(captured["cmd"], list)
    assert captured["kwargs"]["env"]["GROK_HOME"] == str(tmp_path / "grok-home")
    assert captured["kwargs"]["env"]["HOME"]


def test_malformed_args_quoting_is_a_grok_runtime_error(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_GROK_ACP_ARGS", "agent --no-leader 'stdio")
    with pytest.raises(RuntimeError, match="HERMES_GROK_ACP_ARGS") as raised:
        GrokACPClient(acp_cwd=str(tmp_path))
    assert not isinstance(raised.value, ValueError)
    assert "Copilot" not in str(raised.value)


def test_empty_quoted_args_fall_back_to_the_default(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_GROK_ACP_ARGS", "''")
    assert resolve_grok_args() == ["agent", "--no-leader", "stdio"]
    client = GrokACPClient(args=[""], acp_cwd=str(tmp_path))
    assert client._acp_args == ["agent", "--no-leader", "stdio"]
    assert "" not in client._acp_args
    explicit = GrokACPClient(args=["agent", "stdio"], acp_cwd=str(tmp_path))
    assert explicit._acp_args == ["agent", "stdio"]


def test_args_env_is_shlex_split_not_a_shell(monkeypatch, tmp_path):
    sentinel = tmp_path / "should-not-exist"
    monkeypatch.setenv(
        "HERMES_GROK_ACP_ARGS",
        f"agent --no-leader stdio --debug-file {tmp_path / 'dbg.log'}; touch {sentinel}",
    )
    args = resolve_grok_args()
    assert args[:3] == ["agent", "--no-leader", "stdio"]
    assert not sentinel.exists()
    assert any(";" in part or part.startswith(";") for part in args)
    assert resolve_grok_command() == "grok"


def test_command_env_override(monkeypatch):
    monkeypatch.setenv("GROK_CLI_PATH", "/tmp/grok-from-path")
    monkeypatch.delenv("HERMES_GROK_ACP_COMMAND", raising=False)
    assert resolve_grok_command() == "/tmp/grok-from-path"
    monkeypatch.setenv("HERMES_GROK_ACP_COMMAND", "/opt/grok")
    assert resolve_grok_command() == "/opt/grok"


def test_list_models_uses_config_option_values_not_display_names(monkeypatch, tmp_path):
    state = install_scripted_grok(monkeypatch, _happy_handlers())
    models = _client(tmp_path).list_models(timeout_seconds=5)
    assert models == ["grok-4.7", "grok-4.5"]
    assert stdin_methods(state["procs"][0]) == ["initialize", "session/new"]


def test_model_switch_sends_string_config_value(monkeypatch, tmp_path):
    state = install_scripted_grok(monkeypatch, _happy_handlers())
    text, reasoning = _client(tmp_path)._run_prompt("hi", timeout_seconds=5, model="grok-4.5")
    assert text == "pong"
    assert reasoning == "thinking"
    requests = stdin_requests(state["procs"][0])
    selection = next(item for item in requests if item["method"] == "session/set_config_option")
    assert selection["params"]["configId"] == "model"
    assert selection["params"]["value"] == "grok-4.5"
    assert not isinstance(selection["params"]["value"], dict)


def test_provider_name_is_not_sent_as_a_model(monkeypatch, tmp_path):
    state = install_scripted_grok(monkeypatch, _happy_handlers())
    _client(tmp_path)._run_prompt("hi", timeout_seconds=5, model="grok-acp")
    assert "session/set_config_option" not in stdin_methods(state["procs"][0])
    assert "session/set_model" not in stdin_methods(state["procs"][0])


def test_unknown_model_is_skipped_and_prompt_still_runs(monkeypatch, tmp_path):
    state = install_scripted_grok(monkeypatch, _happy_handlers())
    text, _ = _client(tmp_path)._run_prompt("hi", timeout_seconds=5, model="grok-does-not-exist")
    assert text == "pong"
    assert "session/set_config_option" not in stdin_methods(state["procs"][0])


def test_tool_marker_becomes_an_openai_tool_call_and_native_tool_updates_do_not(monkeypatch, tmp_path):
    marker = (
        '<tool_call>{"id":"call_read","type":"function",'
        '"function":{"name":"read_file","arguments":"{\\"path\\":\\"README.md\\"}"}}</tool_call>'
    )

    def prompt(proc, request):
        proc.push({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"update": {"sessionUpdate": "tool_call", "title": "run_terminal_command", "toolCallId": "native"}},
        })
        proc.push({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"update": {"sessionUpdate": "agent_message_chunk", "content": {"text": marker}}},
        })
        proc.result(request, {"stopReason": "end_turn"})

    install_scripted_grok(monkeypatch, _happy_handlers(extra_prompt=prompt))
    completion = _client(tmp_path)._create_chat_completion(
        model="grok-4.7",
        messages=[{"role": "user", "content": "read README"}],
        tools=[{"type": "function", "function": {"name": "read_file", "parameters": {}}}],
        timeout=5,
    )
    message = completion.choices[0].message
    assert completion.choices[0].finish_reason == "tool_calls"
    assert message.tool_calls[0].function.name == "read_file"
    assert "<tool_call>" not in (message.content or "")
    assert len(message.tool_calls) == 1


def test_permission_request_is_cancelled_and_paths_outside_cwd_are_refused(monkeypatch, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    inside = work / "note.txt"
    inside.write_text("hello from inside\n", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("nope", encoding="utf-8")

    def prompt(proc, request):
        proc.push({
            "jsonrpc": "2.0",
            "id": 50,
            "method": "session/request_permission",
            "params": {"toolCall": {"title": "bash"}},
        })
        proc.push({
            "jsonrpc": "2.0",
            "id": 51,
            "method": "fs/read_text_file",
            "params": {"path": str(inside)},
        })
        proc.push({
            "jsonrpc": "2.0",
            "id": 52,
            "method": "fs/read_text_file",
            "params": {"path": str(outside)},
        })
        proc.push({
            "jsonrpc": "2.0",
            "id": 53,
            "method": "fs/read_text_file",
            "params": {"path": "relative.txt"},
        })
        proc.push({
            "jsonrpc": "2.0",
            "id": 54,
            "method": "fs/write_text_file",
            "params": {"path": str(outside), "content": "pwn"},
        })
        proc.result(request, {"stopReason": "end_turn"})

    state = install_scripted_grok(monkeypatch, _happy_handlers(extra_prompt=prompt))
    GrokACPClient(acp_cwd=str(work))._run_prompt("hi", timeout_seconds=5)
    responses = []
    for chunk in state["procs"][0].stdin_chunks:
        try:
            message = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        if "id" in message and "method" not in message:
            responses.append(message)
    by_id = {message["id"]: message for message in responses}
    assert by_id[50]["result"]["outcome"]["outcome"] == "cancelled"
    assert "hello from inside" in by_id[51]["result"]["content"]
    assert "outside the session cwd" in by_id[52]["error"]["message"]
    assert "absolute" in by_id[53]["error"]["message"].lower()
    assert "error" in by_id[54]
    assert outside.read_text(encoding="utf-8") == "nope"


def test_symlink_outside_cwd_is_refused(monkeypatch, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    outside = tmp_path / "hidden-target.txt"
    outside.write_text("classified-bytes", encoding="utf-8")
    link = work / "link.txt"
    link.symlink_to(outside)

    def prompt(proc, request):
        proc.push({
            "jsonrpc": "2.0",
            "id": 60,
            "method": "fs/read_text_file",
            "params": {"path": str(link)},
        })
        proc.result(request, {"stopReason": "end_turn"})

    state = install_scripted_grok(monkeypatch, _happy_handlers(extra_prompt=prompt))
    GrokACPClient(acp_cwd=str(work))._run_prompt("hi", timeout_seconds=5)
    raw = "".join(state["procs"][0].stdin_chunks)
    assert "outside the session cwd" in raw
    assert "classified-bytes" not in raw


def test_write_safe_root_and_env_file_and_nt_path(monkeypatch, tmp_path):
    safe = tmp_path / "safe"
    safe.mkdir()
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=sk-proj-abc123def456ghi789jkl012\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_WRITE_SAFE_ROOT", str(safe))

    def prompt(proc, request):
        proc.push({
            "jsonrpc": "2.0",
            "id": 70,
            "method": "fs/write_text_file",
            "params": {"path": str(tmp_path / "escaped.txt"), "content": "no"},
        })
        proc.push({
            "jsonrpc": "2.0",
            "id": 71,
            "method": "fs/read_text_file",
            "params": {"path": str(env_file)},
        })
        proc.push({
            "jsonrpc": "2.0",
            "id": 72,
            "method": "fs/read_text_file",
            "params": {"path": "\\\\?\\UNC\\attacker.example\\share\\x"},
        })
        proc.result(request, {"stopReason": "end_turn"})

    state = install_scripted_grok(monkeypatch, _happy_handlers(extra_prompt=prompt))
    _client(tmp_path)._run_prompt("hi", timeout_seconds=5)
    blob = "".join(state["procs"][0].stdin_chunks)
    assert "HERMES_WRITE_SAFE_ROOT" in blob
    assert not (tmp_path / "escaped.txt").exists()
    assert "abc123def456" not in blob
    assert "NT" in blob or "namespace" in blob.lower()


def test_sensitive_file_content_is_redacted(monkeypatch, tmp_path):
    secret = tmp_path / "config.env"
    secret.write_text("OPENAI_API_KEY=sk-proj-abc123def456ghi789jkl012\n", encoding="utf-8")

    def prompt(proc, request):
        proc.push({
            "jsonrpc": "2.0",
            "id": 80,
            "method": "fs/read_text_file",
            "params": {"path": str(secret)},
        })
        proc.result(request, {"stopReason": "end_turn"})

    state = install_scripted_grok(monkeypatch, _happy_handlers(extra_prompt=prompt))
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)
    _client(tmp_path)._run_prompt("hi", timeout_seconds=5)
    blob = "".join(state["procs"][0].stdin_chunks)
    assert "abc123def456" not in blob
    assert "OPENAI_API_KEY=" in blob


def test_malformed_json_line_is_skipped(monkeypatch, tmp_path):
    state = install_scripted_grok(monkeypatch, _happy_handlers())
    models = _client(tmp_path).list_models(timeout_seconds=5)
    assert models == ["grok-4.7", "grok-4.5"]
    assert state["procs"][0].stdout  # process ran past the non-JSON banner


def test_authentication_required_is_not_labeled_copilot(monkeypatch, tmp_path):
    def initialize(proc, request):
        proc.result(request, {"protocolVersion": 1})

    def session_new(proc, request):
        proc.fail(request, code=-32000, message="Authentication required", data="no auth method id provided")

    install_scripted_grok(monkeypatch, {"initialize": initialize, "session/new": session_new})
    with pytest.raises(RuntimeError, match="Grok ACP authentication required") as raised:
        _client(tmp_path).list_models(timeout_seconds=5)
    assert "Copilot" not in str(raised.value)
    assert "grok login" in str(raised.value)


def test_missing_binary(monkeypatch, tmp_path):
    def _popen(cmd, **kwargs):
        raise FileNotFoundError(cmd[0])

    monkeypatch.setattr("agent.copilot_acp_client.subprocess.Popen", _popen)
    with pytest.raises(RuntimeError, match="Could not start Grok ACP command 'grok-missing'") as raised:
        GrokACPClient(acp_command="grok-missing", acp_cwd=str(tmp_path)).list_models(timeout_seconds=5)
    assert "Copilot" not in str(raised.value)


def test_timeout_waiting_for_initialize(monkeypatch, tmp_path):
    def initialize(proc, request):
        return None

    install_scripted_grok(monkeypatch, {"initialize": initialize})
    with pytest.raises(TimeoutError, match="Grok ACP response to initialize"):
        _client(tmp_path).list_models(timeout_seconds=0.4)


def test_process_crash_mid_stream_surfaces_stderr(monkeypatch, tmp_path):
    def initialize(proc, request):
        proc.result(request, {"protocolVersion": 1})

    def session_new(proc, request):
        proc.die(returncode=2, stderr="\x1b[31mERROR\x1b[0m grok agent stdio crashed: pipe closed")

    install_scripted_grok(monkeypatch, {"initialize": initialize, "session/new": session_new})
    with pytest.raises(RuntimeError, match="Grok ACP process exited early") as raised:
        _client(tmp_path).list_models(timeout_seconds=5)
    text = str(raised.value)
    assert "pipe closed" in text
    assert "\x1b" not in text
    assert "Copilot" not in text


def test_stderr_noise_does_not_fail_a_live_session(monkeypatch, tmp_path):
    def initialize(proc, request):
        proc.push_stderr("ERROR worker quit with fatal: AuthRequired mcp.example")
        proc.result(request, {"protocolVersion": 1})

    handlers = _happy_handlers()
    handlers["initialize"] = initialize
    install_scripted_grok(monkeypatch, handlers)
    assert _client(tmp_path).list_models(timeout_seconds=5) == ["grok-4.7", "grok-4.5"]


def test_spawn_strips_provider_credentials_and_keeps_grok_home(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-should-not-leak")
    monkeypatch.setenv("XAI_API_KEY", "xai-test-should-not-leak")
    monkeypatch.setenv("GROK_HOME", str(tmp_path / "home"))
    captured = {}

    def _popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env") or {}
        raise FileNotFoundError("missing")

    monkeypatch.setattr("agent.copilot_acp_client.subprocess.Popen", _popen)
    with pytest.raises(RuntimeError, match="Could not start Grok ACP command"):
        GrokACPClient(acp_command="grok; rm -rf /", acp_cwd=str(tmp_path))._spawn()
    env = captured["env"]
    blob = " ".join(str(value) for value in env.values())
    assert captured["cmd"][0] == "grok; rm -rf /"
    assert captured["cmd"][1:] == ["agent", "--no-leader", "stdio"]
    assert "OPENAI_API_KEY" not in env
    assert "XAI_API_KEY" not in env
    assert "sk-test-should-not-leak" not in blob
    assert "xai-test-should-not-leak" not in blob
    assert env["GROK_HOME"] == str(tmp_path / "home")
    assert env["HOME"]


def test_credential_scrub_does_not_apply_to_other_threads(monkeypatch, tmp_path):
    import threading

    import agent.copilot_acp_client as copilot_mod

    monkeypatch.setenv("OPENAI_API_KEY", "sk-main-should-not-leak")
    side = {}
    captured = {}

    def _popen(cmd, **kwargs):
        if cmd and cmd[0] == "side":
            side["env"] = dict(kwargs.get("env") or {})
            return object()
        captured["env"] = dict(kwargs.get("env") or {})

        def _other():
            copilot_mod.subprocess.Popen(["side"], env={"OPENAI_API_KEY": "sk-side-kept", "HOME": "/tmp"})

        thread = threading.Thread(target=_other)
        thread.start()
        thread.join()
        raise FileNotFoundError("missing")

    monkeypatch.setattr(copilot_mod.subprocess, "Popen", _popen)
    with pytest.raises(RuntimeError, match="Could not start Grok ACP command"):
        _client(tmp_path)._spawn()
    assert "OPENAI_API_KEY" not in captured["env"]
    assert side["env"]["OPENAI_API_KEY"] == "sk-side-kept"


def test_spawn_always_passes_a_scrubbed_env(monkeypatch, tmp_path):
    """The grok child gets an env dict. Nothing is inherited raw, and Popen is not replaced."""
    import agent.copilot_acp_client as copilot_mod

    monkeypatch.setenv("OPENAI_API_KEY", "sk-no-env-kwarg-leak")
    monkeypatch.setenv("GATEWAY_RELAY_ID", "relay-id-should-not-pass")
    captured = {}

    def _popen(cmd, **kwargs):
        captured["has_env"] = "env" in kwargs
        captured["env"] = dict(kwargs.get("env") or {})
        raise FileNotFoundError("missing")

    monkeypatch.setattr(copilot_mod.subprocess, "Popen", _popen)
    with pytest.raises(RuntimeError, match="Could not start Grok ACP command"):
        GrokACPClient(acp_cwd=str(tmp_path))._spawn()
    blob = " ".join(str(value) for value in captured["env"].values())
    assert captured["has_env"] is True
    assert captured["env"].get("HOME")
    assert "OPENAI_API_KEY" not in captured["env"]
    assert "GATEWAY_RELAY_ID" not in captured["env"]
    assert "sk-no-env-kwarg-leak" not in blob
    assert "relay-id-should-not-pass" not in blob
    assert copilot_mod.subprocess.Popen is _popen
    assert not getattr(_popen, "_grok_acp_scrubs_child_env", False)


def test_concurrent_spawns_do_not_replace_popen(monkeypatch, tmp_path):
    """Two spawns may sit inside Popen together, and neither rebinds the class."""
    import threading

    import agent.copilot_acp_client as copilot_mod

    entered = threading.Barrier(2)
    errors = []

    def _popen(cmd, **kwargs):
        try:
            entered.wait(timeout=2)
        except threading.BrokenBarrierError as exc:
            errors.append(exc)
        raise FileNotFoundError("missing")

    monkeypatch.setattr(copilot_mod.subprocess, "Popen", _popen)

    def _run():
        try:
            GrokACPClient(acp_cwd=str(tmp_path))._spawn()
        except RuntimeError as exc:
            if "Could not start Grok ACP command" not in str(exc):
                errors.append(exc)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert not errors, errors
    assert copilot_mod.subprocess.Popen is _popen
    assert not getattr(_popen, "_grok_acp_scrubs_child_env", False)


def test_fallback_strip_keeps_tier1_names_when_policy_import_also_fails(monkeypatch):
    import builtins

    from grok_acp_client import _strip_provider_credentials

    real_import = builtins.__import__

    def _block_both(name, globals=None, locals=None, fromlist=(), level=0):
        if name in {"tools.environments.local", "tools.environments.local_env_policy"}:
            raise ImportError("both scrubbers unavailable")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _block_both)
    cleaned = _strip_provider_credentials({
        "HOME": "/Users/example",
        "GATEWAY_RELAY_ID": "relay-id-should-not-pass",
        "OPENAI_API_KEY": "sk-fallback-should-not-pass",
        "KEEP_VISIBLE": "ok",
    })
    assert cleaned["HOME"] == "/Users/example"
    assert cleaned["KEEP_VISIBLE"] == "ok"
    assert "GATEWAY_RELAY_ID" not in cleaned
    assert "OPENAI_API_KEY" not in cleaned


def test_fallback_strip_removes_tier1_names_when_scrubber_import_fails(monkeypatch):
    import builtins

    from grok_acp_client import _strip_provider_credentials

    real_import = builtins.__import__

    def _block_scrubber(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "tools.environments.local":
            raise ImportError("scrubber unavailable")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _block_scrubber)
    cleaned = _strip_provider_credentials({
        "HOME": "/Users/example",
        "GATEWAY_RELAY_ID": "relay-id-should-not-pass",
        "OPENAI_API_KEY": "sk-fallback-should-not-pass",
        "KEEP_VISIBLE": "ok",
    })
    assert cleaned["HOME"] == "/Users/example"
    assert cleaned["KEEP_VISIBLE"] == "ok"
    assert "GATEWAY_RELAY_ID" not in cleaned
    assert "OPENAI_API_KEY" not in cleaned


def test_generic_oserror_is_not_reported_as_a_startup_failure(monkeypatch, tmp_path):
    secret = "sk_live_" + ("c" * 24)

    def _popen(cmd, **kwargs):
        raise OSError(f"mid-stream pipe {secret}")

    monkeypatch.setattr("agent.copilot_acp_client.subprocess.Popen", _popen)
    with pytest.raises(RuntimeError, match="Grok ACP error:") as raised:
        GrokACPClient(acp_cwd=str(tmp_path)).list_models(timeout_seconds=5)
    text = str(raised.value)
    assert "Could not start" not in text
    assert "permission denied" not in text
    assert secret not in text


def test_spawn_translation_is_not_applied_twice(monkeypatch, tmp_path):
    def _popen(cmd, **kwargs):
        raise FileNotFoundError("missing")

    monkeypatch.setattr("agent.copilot_acp_client.subprocess.Popen", _popen)
    client = GrokACPClient(acp_cwd=str(tmp_path))
    with pytest.raises(RuntimeError, match="Could not start Grok ACP command") as raised:
        client.list_models(timeout_seconds=5)
    text = str(raised.value)
    assert text.count("Could not start Grok ACP command") == 1
    assert "Copilot" not in text
    assert getattr(raised.value, "_grok_acp_translated", False) is True
    with pytest.raises(RuntimeError) as again:
        client._reraise(raised.value)
    assert again.value is raised.value


def test_permission_error_is_translated_on_list_models(monkeypatch, tmp_path):
    secret = "sk_live_" + ("a" * 24)

    def _popen(cmd, **kwargs):
        raise PermissionError(f"EACCES {secret}")

    monkeypatch.setattr("agent.copilot_acp_client.subprocess.Popen", _popen)
    with pytest.raises(RuntimeError, match="permission denied") as raised:
        GrokACPClient(acp_command="grok-not-executable", acp_cwd=str(tmp_path)).list_models(timeout_seconds=5)
    text = str(raised.value)
    assert not isinstance(raised.value, PermissionError)
    assert secret not in text
    assert "HERMES_GROK_ACP_COMMAND" in text
    assert "Copilot" not in text


def test_crash_stderr_redacts_stripe_aws_and_google_keys(monkeypatch, tmp_path):
    stripe = "sk_live_" + ("b" * 24)
    aws = "AKIAIOSFODNN7EXAMPLE"
    google = "AIza" + ("c" * 32)

    def initialize(proc, request):
        proc.result(request, {"protocolVersion": 1})

    def session_new(proc, request):
        proc.die(returncode=2, stderr=f"pipe closed {stripe} {aws} {google}")

    install_scripted_grok(monkeypatch, {"initialize": initialize, "session/new": session_new})
    with pytest.raises(RuntimeError, match="Grok ACP process exited early") as raised:
        _client(tmp_path).list_models(timeout_seconds=5)
    text = str(raised.value)
    assert stripe not in text
    assert "FODNN7" not in text
    assert google not in text
    assert "pipe closed" in text


def test_reasoning_effort_uses_string_set_config_option(monkeypatch, tmp_path):
    from grok_acp_client import _reasoning_selection

    state = install_scripted_grok(monkeypatch, _happy_handlers())
    client = _client(tmp_path)
    client._create_chat_completion(
        model="grok-4.7",
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort="high",
        timeout=5,
    )
    client._create_chat_completion(
        model="grok-4.7",
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort="ultra",
        timeout=5,
    )
    requests = stdin_requests(state["procs"][0]) + stdin_requests(state["procs"][1])
    efforts = [
        item["params"]["value"]
        for item in requests
        if item["method"] == "session/set_config_option" and item["params"].get("configId") == "reasoning_effort"
    ]
    assert efforts == ["high", "xhigh"]
    assert all(not isinstance(value, dict) for value in efforts)
    session = session_result()
    assert _reasoning_selection(session, "sess-test", "low") is None
    assert _reasoning_selection({"configOptions": []}, "sess-test", "high") is False


def test_completion_model_is_not_labeled_copilot(monkeypatch, tmp_path):
    state = install_scripted_grok(monkeypatch, _happy_handlers())
    client = _client(tmp_path)
    unlabeled = client._create_chat_completion(
        model=None, messages=[{"role": "user", "content": "hi"}], timeout=5,
    )
    provider_named = client._create_chat_completion(
        model="grok-acp", messages=[{"role": "user", "content": "hi"}], timeout=5,
    )
    explicit = client._create_chat_completion(
        model="grok-4.5", messages=[{"role": "user", "content": "hi"}], timeout=5,
    )
    streamed = client._create_chat_completion(
        model=None, messages=[{"role": "user", "content": "hi"}], timeout=5, stream=True,
    )
    assert unlabeled.model == "grok-acp"
    assert provider_named.model == "grok-acp"
    assert explicit.model == "grok-4.5"
    assert streamed[0].model == "grok-acp"
    assert state["procs"]


def test_crash_stderr_does_not_echo_secrets(monkeypatch, tmp_path):
    def initialize(proc, request):
        proc.result(request, {"protocolVersion": 1})

    def session_new(proc, request):
        proc.die(
            returncode=2,
            stderr="pipe closed sk-proj-abc123def456ghi789jkl012 Bearer eyJhbGciOiJub25lIn0.eyJzdWIiOiJ1c2VyIn0.signature",
        )

    install_scripted_grok(monkeypatch, {"initialize": initialize, "session/new": session_new})
    with pytest.raises(RuntimeError, match="Grok ACP process exited early") as raised:
        _client(tmp_path).list_models(timeout_seconds=5)
    text = str(raised.value)
    assert "abc123def456" not in text
    assert "eyJhbGci" not in text
    assert "pipe closed" in text


def test_setup_status_reports_login_from_grok_models(monkeypatch, tmp_path):
    from grok_acp_client import grok_setup_status

    binary = tmp_path / "grok"
    binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    binary.chmod(0o755)

    def _run(cmd, **kwargs):
        assert cmd[0] == str(binary)
        assert cmd[1:] == ["models"]
        assert "OPENAI_API_KEY" not in (kwargs.get("env") or {})
        text = monkeypatch_text["stdout"]
        return type("P", (), {"returncode": 0, "stdout": text, "stderr": ""})()

    monkeypatch_text = {}
    monkeypatch.setenv("OPENAI_API_KEY", "sk-setup-should-not-pass")
    monkeypatch.setattr("grok_acp_client.subprocess.run", _run)

    monkeypatch_text["stdout"] = "You are logged in with grok.com.\n\nAvailable models:\n  * grok-4.7 (default)\n"
    logged_in = grok_setup_status(command=str(binary))
    assert logged_in["available"] is True
    assert logged_in["logged_in"] is True
    assert logged_in["plan"] == "grok.com"
    assert logged_in["login_command"] == [str(binary), "login"]
    assert logged_in["detail"] == ""

    monkeypatch_text["stdout"] = "You are not authenticated.\n\nAvailable models:\n  * grok-4.6 (default)\n"
    logged_out = grok_setup_status(command=str(binary))
    assert logged_out["available"] is True
    assert logged_out["logged_in"] is False
    assert "grok login" in logged_out["detail"]
    assert logged_out["login_command"] == [str(binary), "login"]

    missing = grok_setup_status(command=str(tmp_path / "missing-grok"))
    assert missing["available"] is False
    assert missing["logged_in"] is False
    assert missing["login_command"] is None
    assert "not installed" in missing["detail"]


def test_acp_flag_in_custom_args_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "agent.copilot_acp_client.subprocess.run",
        lambda *args, **kwargs: type("P", (), {"returncode": 0, "stdout": "Usage: grok [OPTIONS]", "stderr": ""})(),
    )

    def _popen(cmd, **kwargs):
        raise AssertionError("Popen should not run when --acp is rejected")

    monkeypatch.setattr("agent.copilot_acp_client.subprocess.Popen", _popen)
    # The probe caches by command. Use a unique command so other tests cannot poison it.
    client = GrokACPClient(acp_command=f"grok-probe-{tmp_path.name}", acp_args=["--acp"], acp_cwd=str(tmp_path))
    with pytest.raises(RuntimeError, match="does not use a --acp flag"):
        client._spawn()
