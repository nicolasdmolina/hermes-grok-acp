"""Integration tests that spawn the real grok CLI.

They copy the logged-in auth file into a private scratch GROK_HOME so the
user's MCP servers and permission mode are not used, and so ``grok logout``
in the unauthenticated case cannot see the real session. The copy is removed
when the test ends.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from grok_acp_client import GrokACPClient, resolve_grok_args, resolve_grok_command

_REAL_AUTH = Path.home() / ".grok" / "auth.json"


def _enabled() -> bool:
    if os.environ.get("GROK_ACP_INTEGRATION") == "0":
        return False
    return shutil.which("grok") is not None and _REAL_AUTH.is_file()


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _enabled(), reason="grok CLI is not logged in, or GROK_ACP_INTEGRATION=0"),
]


@pytest.fixture(scope="module")
def grok_home(tmp_path_factory):
    scratch = tmp_path_factory.mktemp("grok-home")
    os.chmod(scratch, 0o700)
    dest = scratch / "auth.json"
    before = _REAL_AUTH.stat()
    shutil.copy2(_REAL_AUTH, dest)
    os.chmod(dest, 0o600)
    (scratch / "config.toml").write_text(
        "[cli]\nauto_update = false\n"
        "[ui]\npermission_mode = \"default\"\nyolo = false\n"
        "[models]\ndefault = \"grok-4.7\"\ndefault_reasoning_effort = \"low\"\n"
        "[features]\ntelemetry = false\nfeedback = false\ncodebase_indexing = false\n",
        encoding="utf-8",
    )
    yield scratch
    shutil.rmtree(scratch, ignore_errors=True)
    after = _REAL_AUTH.stat()
    assert after.st_ino == before.st_ino
    assert stat.S_IMODE(after.st_mode) == 0o600


def _request(proc, method: str, params: dict, request_id: int, timeout: float = 30):
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}) + "\n")
    proc.stdin.flush()
    import time
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and proc.poll() is None:
        line = proc.stdout.readline()
        if not line:
            time.sleep(0.05)
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if message.get("id") == request_id and ("result" in message or "error" in message):
            return message
        if message.get("method") and message.get("id") is not None:
            # Decline anything the agent asks so the handshake cannot block.
            proc.stdin.write(json.dumps({
                "jsonrpc": "2.0", "id": message["id"],
                "error": {"code": -32601, "message": "integration test does not serve " + message["method"]},
            }) + "\n")
            proc.stdin.flush()
    raise AssertionError(f"no response to {method}")


def _spawn(cmd, cwd, env):
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", cwd=str(cwd), env=env,
    )
    import threading
    threading.Thread(target=lambda: [None for _ in proc.stderr or ()], daemon=True).start()
    return proc


def test_set_config_option_string_value_changes_the_live_model(grok_home, monkeypatch):
    monkeypatch.delenv("HERMES_GROK_ACP_ARGS", raising=False)
    monkeypatch.delenv("HERMES_GROK_ACP_COMMAND", raising=False)
    monkeypatch.setenv("GROK_HOME", str(grok_home))
    cwd = grok_home / "work"
    cwd.mkdir()
    proc = _spawn([resolve_grok_command(), *resolve_grok_args()], cwd, os.environ.copy())
    try:
        init = _request(proc, "initialize", {
            "protocolVersion": 1,
            "clientCapabilities": {"fs": {"readTextFile": True, "writeTextFile": True}},
            "clientInfo": {"name": "hermes-agent", "title": "Hermes Agent", "version": "0.0.0"},
        }, 1)
        assert "error" not in init
        created = _request(proc, "session/new", {"cwd": str(cwd), "mcpServers": []}, 2)
        assert "error" not in created, created.get("error")
        session = created["result"]
        assert session["sessionId"]
        current = next(option["currentValue"] for option in session["configOptions"] if option["id"] == "model")
        options = [option["value"] for option in next(option for option in session["configOptions"] if option["id"] == "model")["options"]]
        assert current in options and len(options) >= 2
        target = next(model for model in options if model != current)
        switched = _request(proc, "session/set_config_option", {
            "sessionId": session["sessionId"], "configId": "model", "value": target,
        }, 3)
        assert "error" not in switched, switched.get("error")
        updated = next(option["currentValue"] for option in switched["result"]["configOptions"] if option["id"] == "model")
        assert updated == target
        rejected = _request(proc, "session/set_config_option", {
            "sessionId": session["sessionId"], "configId": "model", "value": {"value": target},
        }, 4)
        assert rejected["error"]["code"] == -32602
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_set_reasoning_effort_string_value(grok_home, monkeypatch):
    monkeypatch.delenv("HERMES_GROK_ACP_ARGS", raising=False)
    monkeypatch.delenv("HERMES_GROK_ACP_COMMAND", raising=False)
    monkeypatch.setenv("GROK_HOME", str(grok_home))
    cwd = grok_home / "reason"
    cwd.mkdir()
    proc = _spawn([resolve_grok_command(), *resolve_grok_args()], cwd, os.environ.copy())
    try:
        init = _request(proc, "initialize", {
            "protocolVersion": 1,
            "clientCapabilities": {"fs": {"readTextFile": True, "writeTextFile": True}},
            "clientInfo": {"name": "hermes-agent", "title": "Hermes Agent", "version": "0.0.0"},
        }, 1)
        assert "error" not in init
        created = _request(proc, "session/new", {"cwd": str(cwd), "mcpServers": []}, 2)
        session = created["result"]
        option = next(item for item in session["configOptions"] if item["id"] == "reasoning_effort")
        values = [item["value"] for item in option["options"]]
        assert {"xhigh", "high", "medium", "low"} <= set(values)
        target = "high" if option["currentValue"] != "high" else "low"
        switched = _request(proc, "session/set_config_option", {
            "sessionId": session["sessionId"], "configId": "reasoning_effort", "value": target,
        }, 3)
        assert "error" not in switched, switched.get("error")
        updated = next(item["currentValue"] for item in switched["result"]["configOptions"] if item["id"] == "reasoning_effort")
        assert updated == target
        rejected = _request(proc, "session/set_config_option", {
            "sessionId": session["sessionId"], "configId": "reasoning_effort", "value": {"value": target},
        }, 4)
        assert rejected["error"]["code"] == -32602
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_client_lists_models_switches_and_pongs(grok_home, monkeypatch, tmp_path):
    monkeypatch.setenv("GROK_HOME", str(grok_home))
    written: list[str] = []
    real_popen = subprocess.Popen

    def _popen(cmd, **kwargs):
        proc = real_popen(cmd, **kwargs)
        assert kwargs.get("shell") in (None, False)
        assert isinstance(cmd, list)
        assert "--always-approve" not in cmd
        real_write = proc.stdin.write

        def _write(data):
            written.append(data)
            return real_write(data)

        proc.stdin.write = _write
        return proc

    monkeypatch.setattr("agent.copilot_acp_client.subprocess.Popen", _popen)
    client = GrokACPClient(acp_cwd=str(tmp_path))
    try:
        models = client.list_models(timeout_seconds=45)
        assert models
        assert "grok-4.7" in models or models[0]
        target = "grok-4.5" if "grok-4.5" in models else models[-1]
        text, _reasoning = client._run_prompt(
            "Reply with the single word pong. Do not use tools.",
            timeout_seconds=120,
            model=target,
        )
    finally:
        client.close()
    assert "pong" in text.lower()
    assert len(text) < 200
    blob = "".join(written)
    assert "session/set_config_option" in blob
    assert target in blob
    # The wire value is a JSON string, not the object form grok rejects.
    assert f'"value": "{target}"' in blob or f'"value":"{target}"' in blob


def test_unauthenticated_scratch_home_fails_clearly(monkeypatch, tmp_path):
    home = tmp_path / "empty-home"
    grok_home = home / ".grok"
    grok_home.mkdir(parents=True)
    os.chmod(grok_home, 0o700)
    assert grok_home.resolve() != (Path.home() / ".grok").resolve()
    env = os.environ.copy()
    env["HOME"] = str(home)
    env["GROK_HOME"] = str(grok_home)
    env.pop("XAI_API_KEY", None)
    socket = tmp_path / "leader.sock"
    logout = subprocess.run(
        [resolve_grok_command(), "logout", "--leader-socket", str(socket)],
        capture_output=True, text=True, env=env, timeout=30,
    )
    assert logout.returncode == 0
    assert "No cached session" in (logout.stderr + logout.stdout)
    monkeypatch.setenv("GROK_HOME", str(grok_home))
    client = GrokACPClient(acp_cwd=str(tmp_path))
    try:
        with pytest.raises(RuntimeError, match="Grok ACP authentication required") as raised:
            client.list_models(timeout_seconds=30)
    finally:
        client.close()
    assert "Copilot" not in str(raised.value)
