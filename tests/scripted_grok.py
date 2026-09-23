"""In-process grok stand-in for unit tests.

The real client reads stdout on a thread and writes one JSON-RPC line per
call. This fake answers those writes without starting grok.
"""

from __future__ import annotations

import json
import queue
import time
from typing import Any, Callable


class _Lines:
    def __init__(self) -> None:
        self._queue: queue.Queue[str | None] = queue.Queue()

    def push_raw(self, line: str) -> None:
        self._queue.put(line if line.endswith("\n") else line + "\n")

    def push_json(self, payload: dict[str, Any]) -> None:
        self.push_raw(json.dumps(payload))

    def close(self) -> None:
        self._queue.put(None)

    def __iter__(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            yield item


class ScriptedGrok:
    """A ``Popen`` substitute whose stdout is scripted from stdin writes."""

    def __init__(self, handlers: dict[str, Callable[["ScriptedGrok", dict], None]]) -> None:
        self.handlers = handlers
        self.stdout = _Lines()
        self.stderr = _Lines()
        self.stdin_chunks: list[str] = []
        self.stdin = self
        self.returncode: int | None = None
        self._alive = True

    def write(self, data: str) -> int:
        self.stdin_chunks.append(data)
        try:
            message = json.loads(data)
        except json.JSONDecodeError:
            return len(data)
        method = message.get("method")
        if isinstance(method, str) and method in self.handlers:
            self.handlers[method](self, message)
        return len(data)

    def flush(self) -> None:
        return None

    def push(self, payload: dict[str, Any]) -> None:
        self.stdout.push_json(payload)

    def push_raw_stdout(self, line: str) -> None:
        self.stdout.push_raw(line)

    def push_stderr(self, line: str) -> None:
        self.stderr.push_raw(line)

    def result(self, request: dict, result: Any) -> None:
        self.push({"jsonrpc": "2.0", "id": request["id"], "result": result})

    def fail(self, request: dict, *, code: int, message: str, data: Any = None) -> None:
        error: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            error["data"] = data
        self.push({"jsonrpc": "2.0", "id": request["id"], "error": error})

    def die(self, returncode: int = 1, *, stderr: str | None = None) -> None:
        if stderr:
            self.push_stderr(stderr)
            time.sleep(0.2)
        self._alive = False
        self.returncode = returncode

    def poll(self) -> int | None:
        return None if self._alive else self.returncode

    def wait(self, timeout: float | None = None) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self._alive = False
        if self.returncode is None:
            self.returncode = -15
        self.stdout.close()
        self.stderr.close()

    def kill(self) -> None:
        self.terminate()


def install_scripted_grok(monkeypatch, handlers: dict[str, Callable[[ScriptedGrok, dict], None]]) -> dict:
    """Patch ``Popen`` and return ``{"procs": [...]}``."""
    state: dict[str, list] = {"procs": []}

    def _popen(cmd, **kwargs):
        state["cmd"] = cmd
        state["kwargs"] = kwargs
        proc = ScriptedGrok(handlers)
        state["procs"].append(proc)
        return proc

    monkeypatch.setattr("agent.copilot_acp_client.subprocess.Popen", _popen)
    return state


def session_result(current: str = "grok-4.7", models: tuple[str, ...] = ("grok-4.7", "grok-4.5")) -> dict:
    return {
        "sessionId": "sess-test",
        "configOptions": [
            {
                "id": "model",
                "name": "Model",
                "category": "model",
                "type": "select",
                "currentValue": current,
                "options": [{"value": model, "name": model} for model in models],
            },
            {
                "id": "reasoning_effort",
                "category": "thought_level",
                "currentValue": "low",
                "options": [
                    {"value": "xhigh", "name": "Extra High"},
                    {"value": "high", "name": "High"},
                    {"value": "medium", "name": "Medium"},
                    {"value": "low", "name": "Low"},
                ],
            },
        ],
        "models": {
            "currentModelId": current,
            "availableModels": [{"modelId": model, "name": model} for model in models],
        },
    }


def stdin_methods(proc: ScriptedGrok) -> list[str]:
    methods = []
    for chunk in proc.stdin_chunks:
        try:
            message = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        method = message.get("method")
        if isinstance(method, str):
            methods.append(method)
    return methods


def stdin_requests(proc: ScriptedGrok) -> list[dict]:
    requests = []
    for chunk in proc.stdin_chunks:
        try:
            message = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        if isinstance(message.get("method"), str):
            requests.append(message)
    return requests
