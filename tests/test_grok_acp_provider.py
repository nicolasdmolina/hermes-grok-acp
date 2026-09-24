"""Profile contract and drop-in discovery. No live grok process."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(monkeypatch):
    module_name = "_hermes_user_provider_grok_acp_contract"
    sys.modules.pop(module_name, None)
    spec = importlib.util.spec_from_file_location(
        module_name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_profile_shape(monkeypatch):
    module = _load(monkeypatch)
    profile = module.grok_acp
    assert profile.name == "grok-acp"
    assert profile.auth_type == "external_process"
    assert profile.base_url == "acp://grok"
    assert profile.supports_health_check is False
    assert profile.process_command == "grok"
    assert profile.process_args == ("agent", "--no-leader", "stdio")
    assert "--always-approve" not in profile.process_args
    assert profile.process_command_env_vars == ("HERMES_GROK_ACP_COMMAND", "GROK_CLI_PATH")
    assert profile.process_args_env_var == "HERMES_GROK_ACP_ARGS"
    assert "grok-4.7" in profile.fallback_models
    assert "xai-grok-acp" in profile.aliases


def test_env_overrides(monkeypatch):
    module = _load(monkeypatch)
    monkeypatch.setenv("HERMES_GROK_ACP_COMMAND", "/opt/custom/grok")
    monkeypatch.setenv("HERMES_GROK_ACP_ARGS", "agent --no-leader --reasoning-effort low stdio")
    assert module.resolve_grok_command() == "/opt/custom/grok"
    assert module.resolve_grok_args() == ["agent", "--no-leader", "--reasoning-effort", "low", "stdio"]


def test_create_client_ignores_copilot_args(monkeypatch):
    module = _load(monkeypatch)
    monkeypatch.delenv("HERMES_GROK_ACP_COMMAND", raising=False)
    monkeypatch.delenv("GROK_CLI_PATH", raising=False)
    monkeypatch.delenv("HERMES_GROK_ACP_ARGS", raising=False)
    monkeypatch.setenv("HERMES_COPILOT_ACP_ARGS", "--acp --stdio")
    monkeypatch.setenv("HERMES_COPILOT_ACP_COMMAND", "copilot")
    client = module.grok_acp.create_client()
    assert type(client).__name__ == "GrokACPClient"
    assert client.base_url == "acp://grok"
    assert client._acp_command == "grok"
    assert client._acp_args == ["agent", "--no-leader", "stdio"]
    assert client.HERMES_SKIP_TRANSPORT_WRAP is True
    assert client.HERMES_SKIP_ASYNC_WRAP is True
    client.close()


def test_reasoning_effort_follows_hermes_config(monkeypatch):
    module = _load(monkeypatch)
    profile = module.grok_acp
    assert profile.supported_reasoning_efforts("grok-4.7") == ("xhigh", "high", "medium", "low")
    assert profile.build_api_kwargs_extras(reasoning_config={"enabled": True, "effort": "high"}) == (
        {}, {"reasoning_effort": "high"},
    )
    assert profile.build_api_kwargs_extras(reasoning_config={"enabled": True, "effort": "ultra"}) == (
        {}, {"reasoning_effort": "xhigh"},
    )
    assert profile.build_api_kwargs_extras(reasoning_config={"enabled": False, "effort": "high"}) == ({}, {})
    assert profile.build_api_kwargs_extras(reasoning_config=None) == ({}, {})


def test_chat_path_without_command_kwargs_honors_env(monkeypatch):
    """create_openai_client calls create_client(**client_kwargs) with no command/args."""
    module = _load(monkeypatch)
    monkeypatch.setenv("HERMES_GROK_ACP_COMMAND", "/opt/operator/grok")
    monkeypatch.setenv("GROK_CLI_PATH", "/should/not/win")
    monkeypatch.setenv("HERMES_GROK_ACP_ARGS", "agent --no-leader --debug stdio")
    client = module.grok_acp.create_client(api_key="grok-acp", base_url="acp://grok")
    assert client._acp_command == "/opt/operator/grok"
    assert client._acp_args == ["agent", "--no-leader", "--debug", "stdio"]
    explicit = module.grok_acp.create_client(command="/bin/explicit-grok", args=["agent", "stdio"])
    assert explicit._acp_command == "/bin/explicit-grok"
    assert explicit._acp_args == ["agent", "stdio"]
    explicit.close()
    client.close()


def test_discover_models_reuses_fetch_models(monkeypatch):
    module = _load(monkeypatch)
    monkeypatch.setattr(module.grok_acp, "fetch_models", lambda **kwargs: ["grok-4.7", "grok-4.5"])
    assert module.grok_acp.discover_models(timeout=3) == [
        {"id": "grok-4.7", "label": "grok-4.7", "note": ""},
        {"id": "grok-4.5", "label": "grok-4.5", "note": ""},
    ]
    monkeypatch.setattr(module.grok_acp, "fetch_models", lambda **kwargs: None)
    assert module.grok_acp.discover_models() is None


def test_fetch_models_reads_the_session_and_hides_failures(monkeypatch):
    module = _load(monkeypatch)

    def _creds(name):
        assert name == "grok-acp"
        return {
            "base_url": "acp://grok",
            "api_key": "grok-acp",
            "command": "grok",
            "args": ["agent", "--no-leader", "stdio"],
        }

    class _Client:
        def list_models(self, timeout_seconds=15):
            assert timeout_seconds == 9
            return ["grok-4.7", "grok-4.6"]

    monkeypatch.setattr("hermes_cli.auth.resolve_external_process_provider_credentials", _creds)
    monkeypatch.setattr(module.grok_acp, "create_client", lambda **kwargs: _Client())
    assert module.grok_acp.fetch_models(timeout=9) == ["grok-4.7", "grok-4.6"]

    monkeypatch.setattr(
        "hermes_cli.auth.resolve_external_process_provider_credentials",
        lambda name: {"base_url": "https://example.invalid", "command": "grok", "args": []},
    )
    assert module.grok_acp.fetch_models() is None

    def _boom(name):
        raise RuntimeError("cli missing")

    monkeypatch.setattr("hermes_cli.auth.resolve_external_process_provider_credentials", _boom)
    assert module.grok_acp.fetch_models() is None


def test_plugin_dir_discovered_from_isolated_hermes_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    target = home / "plugins" / "model-providers" / "grok-acp"
    target.mkdir(parents=True)
    for name in ("__init__.py", "grok_acp_client.py", "plugin.yaml"):
        (target / name).write_bytes((ROOT / name).read_bytes())
    monkeypatch.setenv("HERMES_HOME", str(home))

    import providers

    profile = providers.get_provider_profile("grok-acp")
    assert profile is not None
    assert profile.auth_type == "external_process"
    assert profile.process_args == ("agent", "--no-leader", "stdio")
    assert providers.get_provider_profile("xai-grok-acp") is profile
    assert providers.provider_source("grok-acp") == "user"
