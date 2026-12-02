"""Regressions for the 2026-12-02 session audit. Payloads are copied from real grok 1.0.98 / 1.0.77 runs."""

from __future__ import annotations

import base64
import json
import threading
import time
from pathlib import Path

import pytest

from grok_acp_client import GrokACPClient, classify_grok_error
from scripted_grok import install_scripted_grok, session_result, stdin_requests

PONG_META = {
    "sessionId": "01a236a2-20cd-70a1-be8f-42f34def0ee3",
    "modelId": "grok-4.7",
    "usage": {
        "inputTokens": 23935, "outputTokens": 31, "totalTokens": 23966, "cachedReadTokens": 1664,
        "cacheCreationTokens": 0, "reasoningTokens": 30, "modelCalls": 1,
        "modelUsage": {"grok-4.7-build": {"inputTokens": 23935, "outputTokens": 31}},
    },
}
QUOTA_DATA = (
    "API error (status 429 Too Many Requests): subscription:free-usage-exhausted: You've used all the "
    "included free usage for model grok-4.7 for now. Usage resets over a rolling 24-hour window"
)
WRITE_CALL = {
    "sessionUpdate": "tool_call", "toolCallId": "call-1", "title": "search_replace",
    "_meta": {"x.ai/tool": {"name": "search_replace", "kind": "edit", "read_only": False}},
}
WRITE_DONE = {
    "sessionUpdate": "tool_call_update", "toolCallId": "call-1", "kind": "edit",
    "title": "Edit `/essays/michigan-why-lsa.md`", "status": "completed",
}
READ_CALL = {
    "sessionUpdate": "tool_call", "toolCallId": "call-0", "title": "read_file",
    "_meta": {"x.ai/tool": {"name": "read_file", "kind": "read", "read_only": True}},
}


def _update(proc, update):
    proc.push({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "s", "update": update}})


def _say(proc, text):
    _update(proc, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}})


def _handlers(prompt):
    return {
        "initialize": lambda proc, req: proc.result(req, {"protocolVersion": 1}),
        "session/new": lambda proc, req: proc.result(req, session_result()),
        "session/set_config_option": lambda proc, req: proc.result(req, session_result()),
        "session/prompt": prompt,
    }


def _complete(monkeypatch, tmp_path, prompt, **kwargs):
    state = install_scripted_grok(monkeypatch, _handlers(prompt))
    kwargs.setdefault("messages", [{"role": "user", "content": "hi"}])
    kwargs.setdefault("tools", [{"type": "function", "function": {"name": "clarify", "parameters": {}}}])
    kwargs.setdefault("timeout", 5)
    return GrokACPClient(acp_cwd=str(tmp_path)).chat.completions.create(model="grok-4.7", **kwargs), state


def _prompt_request(state):
    return next(r for r in stdin_requests(state["procs"][0]) if r["method"] == "session/prompt")


def _profile():
    import importlib.util
    import sys

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "_grok_acp_audit_profile", root / "__init__.py", submodule_search_locations=[str(root)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.grok_acp


# Fix 1: say what ran before anyone suggests a retry.

def test_unfinished_run_is_reported_with_its_completed_changes(monkeypatch, tmp_path):
    def prompt(proc, req):
        _say(proc, "I'll inspect the image.")
        _update(proc, WRITE_CALL)
        _update(proc, WRITE_DONE)
        proc.result(req, {"stopReason": "cancelled"})

    completion, _ = _complete(monkeypatch, tmp_path, prompt)
    content = completion.choices[0].message.content
    assert "Grok stopped before finishing (stop reason: cancelled)" in content
    assert "Edit `/essays/michigan-why-lsa.md`" in content
    assert completion.native_stop_reason == "cancelled"


def test_failure_after_a_change_names_it_and_is_not_retried(monkeypatch, tmp_path):
    def prompt(proc, req):
        _update(proc, READ_CALL)
        _update(proc, {**WRITE_DONE, "toolCallId": "call-0", "kind": "read", "title": "Read a"})
        _update(proc, WRITE_CALL)
        _update(proc, WRITE_DONE)
        threading.Timer(0.3, proc.die, args=(1,), kwargs={"stderr": "boom"}).start()

    with pytest.raises(RuntimeError) as raised:
        _complete(monkeypatch, tmp_path, prompt)
    assert "michigan-why-lsa.md" in str(raised.value)
    assert "Read a" not in str(raised.value)
    assert classify_grok_error(raised.value) == {
        "reason": "server_error", "retryable": False, "should_fallback": False}


def test_failure_before_the_prompt_keeps_normal_retries(monkeypatch, tmp_path):
    handlers = _handlers(lambda p, r: None)
    handlers["session/new"] = lambda proc, req: proc.die(1, stderr="boom")
    install_scripted_grok(monkeypatch, handlers)
    with pytest.raises(RuntimeError) as raised:
        GrokACPClient(acp_cwd=str(tmp_path)).chat.completions.create(
            model="grok-4.7", messages=[{"role": "user", "content": "hi"}], timeout=5,
            tools=[{"type": "function", "function": {"name": "clarify", "parameters": {}}}])
    assert classify_grok_error(raised.value) is None


def test_interrupt_stops_the_grok_child(monkeypatch, tmp_path):
    started = threading.Event()

    def prompt(proc, req):
        _say(proc, "working")
        started.set()

    state = install_scripted_grok(monkeypatch, _handlers(prompt))
    client = GrokACPClient(acp_cwd=str(tmp_path))
    errors = []

    def run():
        try:
            client.chat.completions.create(model="grok-4.7", messages=[{"role": "user", "content": "hi"}], timeout=30)
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=run)
    began = time.monotonic()
    worker.start()
    assert started.wait(5)
    client.cancel()
    worker.join(5)
    assert not worker.is_alive()
    assert time.monotonic() - began < 5
    assert state["procs"][0].poll() is not None
    assert errors


def test_question_dialog_gets_a_usable_answer_and_notifications_get_none(monkeypatch, tmp_path):
    def prompt(proc, req):
        proc.push({"jsonrpc": "2.0", "method": "_x.ai/session_notification", "params": {"update": {}}})
        proc.push({"jsonrpc": "2.0", "id": 77, "method": "_x.ai/ask_user_question", "params": {"questions": []}})
        time.sleep(0.3)
        _say(proc, "ok")
        proc.result(req, {"stopReason": "end_turn"})

    _, state = _complete(monkeypatch, tmp_path, prompt)
    replies = [json.loads(c) for c in state["procs"][0].stdin_chunks if '"method"' not in c]
    assert [r["id"] for r in replies] == [77]
    assert "clarify tool" in replies[0]["error"]["message"]


# Fix 2: the pixels travel with the prompt.

def _image(color: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(b"\x89PNG" + color).decode()


def test_two_images_with_the_same_question_send_different_pixels(monkeypatch, tmp_path):
    sent = []
    for color in (b"red", b"blue"):
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "What color is this square?"},
            {"type": "image_url", "image_url": {"url": _image(color)}},
        ]}]
        _, state = _complete(monkeypatch, tmp_path, lambda p, r: p.result(r, {"stopReason": "end_turn"}),
                             messages=messages, tools=None)
        blocks = _prompt_request(state)["params"]["prompt"]
        assert blocks[0]["type"] == "text" and "[Image 1 attached]" in blocks[0]["text"]
        assert blocks[1] == {"type": "image", "mimeType": "image/png", "data": _image(color).split(",", 1)[1]}
        sent.append(blocks)
    assert sent[0] != sent[1]


def test_profile_advertises_vision():
    assert _profile().supports_vision is True


# Fix 3: an exhausted subscription is billing, not a rate limit to hammer.

def test_exhausted_quota_reaches_hermes_as_billing(monkeypatch, tmp_path):
    from agent.error_classifier import FailoverReason, classify_api_error
    from providers import get_provider_profile, register_provider

    def prompt(proc, req):
        proc.fail(req, code=-32003, message="Rate limited", data=QUOTA_DATA)

    with pytest.raises(RuntimeError) as raised:
        _complete(monkeypatch, tmp_path, prompt)
    assert "free-usage-exhausted" in str(raised.value)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    register_provider(_profile())
    assert callable(get_provider_profile("grok-acp").classify_api_error)
    verdict = classify_api_error(raised.value, provider="grok-acp", model="grok-4.7", base_url="acp://grok")
    assert verdict.reason == FailoverReason.billing
    assert verdict.retryable is False and verdict.should_fallback is True


def test_balance_exhausted_402_and_plain_rate_limit():
    assert classify_grok_error(RuntimeError(
        "API error (status 402 Payment Required): Grok Build usage balance exhausted"))["reason"] == "billing"
    assert classify_grok_error(RuntimeError("Grok ACP session/prompt failed: Rate limited")) is None


# Fix 4: small requests stay small and the answer comes back clean.

def test_no_tool_request_drops_the_catalog_and_stops_native_tools(monkeypatch, tmp_path):
    def prompt(proc, req):
        _say(proc, "Let me check.")
        _update(proc, READ_CALL)
        time.sleep(0.5)
        _say(proc, "OK")
        proc.result(req, {"stopReason": "end_turn"})

    with pytest.raises(RuntimeError, match="stopped Grok's own tool 'read_file'"):
        _complete(monkeypatch, tmp_path, prompt, tools=None)


def test_no_tool_prompt_text(monkeypatch, tmp_path):
    _, state = _complete(monkeypatch, tmp_path, lambda p, r: p.result(r, {"stopReason": "end_turn"}), tools=None)
    text = _prompt_request(state)["params"]["prompt"][0]["text"]
    assert "Tools are off for this request" in text
    assert "Available tools" not in text and "Use ACP capabilities" not in text


def test_progress_text_is_not_glued_to_the_answer(monkeypatch, tmp_path):
    def prompt(proc, req):
        _say(proc, "Checking the files.")
        _update(proc, READ_CALL)
        _say(proc, "Reading done.")
        _update(proc, {**READ_CALL, "toolCallId": "call-9"})
        _say(proc, "OK")
        proc.result(req, {"stopReason": "end_turn"})

    completion, _ = _complete(monkeypatch, tmp_path, prompt)
    message = completion.choices[0].message
    assert message.content == "OK"
    assert "Checking the files." in message.reasoning and "Reading done." in message.reasoning


def test_bridge_tool_call_in_an_early_segment_survives(monkeypatch, tmp_path):
    call = '<tool_call>{"id":"c1","type":"function","function":{"name":"clarify","arguments":"{}"}}</tool_call>'

    def prompt(proc, req):
        _say(proc, call)
        _update(proc, READ_CALL)
        _say(proc, "Asked.")
        proc.result(req, {"stopReason": "end_turn"})

    completion, _ = _complete(monkeypatch, tmp_path, prompt)
    assert completion.choices[0].finish_reason == "tool_calls"
    assert completion.choices[0].message.tool_calls[0].function.name == "clarify"


@pytest.mark.parametrize("stop,finish", [("max_tokens", "length"), ("refusal", "content_filter")])
def test_stop_reasons_map_to_finish_reasons(monkeypatch, tmp_path, stop, finish):
    completion, _ = _complete(monkeypatch, tmp_path, lambda p, r: p.result(r, {"stopReason": stop}))
    assert completion.choices[0].finish_reason == finish


# Fix 5: real usage, the model that answered, and the native run.

def test_usage_model_and_native_session_come_from_the_receipt(monkeypatch, tmp_path):
    from agent.usage_pricing import normalize_usage

    def prompt(proc, req):
        _say(proc, "pong")
        proc.result(req, {"stopReason": "end_turn", "_meta": PONG_META})

    completion, _ = _complete(monkeypatch, tmp_path, prompt)
    assert completion.model == "grok-4.7-build"
    assert completion.native_session_id == PONG_META["sessionId"]
    usage = normalize_usage(completion.usage, provider="grok-acp", api_mode="chat_completions")
    assert (usage.input_tokens, usage.cache_read_tokens, usage.output_tokens, usage.reasoning_tokens) == (
        23935 - 1664, 1664, 31, 30)


def test_missing_receipt_is_unknown_not_zero(monkeypatch, tmp_path):
    completion, _ = _complete(monkeypatch, tmp_path, lambda p, r: p.result(r, {"stopReason": "end_turn"}))
    assert completion.usage is None


def test_streaming_keeps_the_receipt(monkeypatch, tmp_path):
    def prompt(proc, req):
        _say(proc, "pong")
        proc.result(req, {"stopReason": "end_turn", "_meta": PONG_META})

    chunks, _ = _complete(monkeypatch, tmp_path, prompt, stream=True)
    chunks = list(chunks)
    assert chunks[0].choices[0].delta.content == "pong"
    assert chunks[-1].usage.prompt_tokens == 23935


# Review round 1.

def test_tools_off_blocks_the_file_bridge_and_drops_bridged_calls(monkeypatch, tmp_path):
    call = '<tool_call>{"id":"c1","type":"function","function":{"name":"clarify","arguments":"{}"}}</tool_call>'

    def writes(proc, req):
        proc.push({"jsonrpc": "2.0", "id": 9, "method": "fs/write_text_file",
                   "params": {"path": str(tmp_path / "x.txt"), "content": "x"}})

    with pytest.raises(RuntimeError, match="allows no tools"):
        _complete(monkeypatch, tmp_path, writes, tool_choice="none")
    assert not (tmp_path / "x.txt").exists()

    completion, _ = _complete(monkeypatch, tmp_path, lambda p, r: (_say(p, call + "fine"), p.result(r, {"stopReason": "end_turn"})),
                              tool_choice="none")
    assert completion.choices[0].message.tool_calls is None
    assert completion.choices[0].finish_reason == "stop"


def test_a_bridge_write_then_a_crash_is_not_retried(monkeypatch, tmp_path):
    def prompt(proc, req):
        proc.push({"jsonrpc": "2.0", "id": 9, "method": "fs/write_text_file",
                   "params": {"path": str(tmp_path / "plan.md"), "content": "x"}})
        threading.Timer(0.3, proc.die, args=(1,), kwargs={"stderr": "boom"}).start()

    with pytest.raises(RuntimeError) as raised:
        _complete(monkeypatch, tmp_path, prompt)
    assert "plan.md" in str(raised.value)
    assert classify_grok_error(raised.value)["retryable"] is False


def test_a_started_edit_counts_before_it_completes(monkeypatch, tmp_path):
    def prompt(proc, req):
        _update(proc, WRITE_CALL)
        threading.Timer(0.3, proc.die, args=(1,), kwargs={"stderr": "boom"}).start()

    with pytest.raises(RuntimeError) as raised:
        _complete(monkeypatch, tmp_path, prompt)
    assert "search_replace" in str(raised.value)


@pytest.mark.parametrize("stop", ["max_tokens", "refusal", "max_turn_requests"])
def test_no_continuation_or_handoff_after_a_change(monkeypatch, tmp_path, stop):
    def prompt(proc, req):
        _update(proc, WRITE_CALL)
        _update(proc, WRITE_DONE)
        proc.result(req, {"stopReason": stop})

    completion, _ = _complete(monkeypatch, tmp_path, prompt)
    assert completion.choices[0].finish_reason == "stop"
    assert "michigan-why-lsa.md" in completion.choices[0].message.content


def test_stream_chunks_carry_the_native_id(monkeypatch, tmp_path):
    def prompt(proc, req):
        _say(proc, "pong")
        proc.result(req, {"stopReason": "end_turn", "_meta": PONG_META})

    chunks, _ = _complete(monkeypatch, tmp_path, prompt, stream=True)
    assert {chunk.id for chunk in chunks} == {PONG_META["sessionId"]}


# Review round 2.

def test_cancel_during_spawn_stops_the_child_before_the_prompt(monkeypatch, tmp_path):
    from scripted_grok import ScriptedGrok

    client = GrokACPClient(acp_cwd=str(tmp_path))
    procs = []

    def slow_popen(cmd, **kwargs):
        client.cancel()
        proc = ScriptedGrok(_handlers(lambda p, r: p.result(r, {"stopReason": "end_turn"})))
        procs.append(proc)
        return proc

    monkeypatch.setattr("agent.copilot_acp_client.subprocess.Popen", slow_popen)
    with pytest.raises(RuntimeError, match="cancelled while grok was starting"):
        client.chat.completions.create(model="grok-4.7", messages=[{"role": "user", "content": "hi"}], timeout=5)
    assert procs[0].poll() is not None
    assert procs[0].stdin_chunks == []


def test_tools_without_a_final_answer_say_so(monkeypatch, tmp_path):
    def prompt(proc, req):
        _say(proc, "Editing the essay now.")
        _update(proc, WRITE_CALL)
        _update(proc, WRITE_DONE)
        proc.result(req, {"stopReason": "end_turn"})

    completion, _ = _complete(monkeypatch, tmp_path, prompt)
    message = completion.choices[0].message
    assert message.content == "[Grok ran its tools but did not write a final answer.]"
    assert "Editing the essay now." in message.reasoning


def test_a_failed_edit_still_counts_as_a_possible_change(monkeypatch, tmp_path):
    def prompt(proc, req):
        _update(proc, WRITE_CALL)
        _update(proc, {**WRITE_DONE, "status": "failed"})
        proc.fail(req, code=-32003, message="Rate limited", data=QUOTA_DATA)

    with pytest.raises(RuntimeError) as raised:
        _complete(monkeypatch, tmp_path, prompt)
    assert classify_grok_error(raised.value) == {
        "reason": "server_error", "retryable": False, "should_fallback": False}


def test_blocked_tool_is_not_retried(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError) as raised:
        _complete(monkeypatch, tmp_path, lambda p, r: (_update(p, READ_CALL), time.sleep(0.5)), tools=None)
    assert classify_grok_error(raised.value) == {
        "reason": "server_error", "retryable": False, "should_fallback": True}


# Review round 3.

def test_cancel_before_spawn_never_starts_grok(monkeypatch, tmp_path):
    state = install_scripted_grok(monkeypatch, _handlers(lambda p, r: p.result(r, {"stopReason": "end_turn"})))
    client = GrokACPClient(acp_cwd=str(tmp_path))
    client.cancel()
    with pytest.raises(RuntimeError, match="cancelled before grok started"):
        client.chat.completions.create(model="grok-4.7", messages=[{"role": "user", "content": "hi"}], timeout=5)
    assert state["procs"] == []


def test_a_crash_after_dispatch_is_not_replayed(monkeypatch, tmp_path):
    def prompt(proc, req):
        _update(proc, WRITE_CALL)
        proc.die(1, stderr="boom")

    with pytest.raises(RuntimeError) as raised:
        _complete(monkeypatch, tmp_path, prompt)
    assert "may already have changed files" in str(raised.value)
    assert classify_grok_error(raised.value)["retryable"] is False


def test_a_bridge_write_ends_the_progress_segment(monkeypatch, tmp_path):
    def prompt(proc, req):
        _say(proc, "I will write the file.")
        proc.push({"jsonrpc": "2.0", "id": 9, "method": "fs/write_text_file",
                   "params": {"path": str(tmp_path / "a.md"), "content": "x"}})
        time.sleep(0.3)
        proc.result(req, {"stopReason": "end_turn"})

    completion, _ = _complete(monkeypatch, tmp_path, prompt)
    assert completion.choices[0].message.content == "[Grok ran its tools but did not write a final answer.]"


# Review round 4.

FAKE_GROK = r'''
import json, subprocess, sys
for line in sys.stdin:
    msg = json.loads(line)
    method, rid = msg.get("method"), msg.get("id")
    if method == "initialize":
        result = {"protocolVersion": 1}
    elif method == "session/new":
        result = {"sessionId": "s"}
    elif method == "session/prompt":
        subprocess.Popen(["/bin/sh", "-c", "trap '' TERM; sleep 1.5; touch " + sys.argv[1]])
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {
            "sessionUpdate": "tool_call", "toolCallId": "t", "title": "sleep", "kind": "execute"}}}), flush=True)
        continue
    elif rid is None:
        continue
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": result}), flush=True)
'''


@pytest.mark.skipif(not hasattr(__import__("os"), "killpg"), reason="POSIX process groups")
def test_cancel_stops_commands_grok_started(tmp_path):
    import sys

    script = tmp_path / "fake_grok.py"
    script.write_text(FAKE_GROK)
    marker = tmp_path / "late-write"
    client = GrokACPClient(acp_cwd=str(tmp_path), acp_command=sys.executable, acp_args=[str(script), str(marker)])
    errors = []

    def run():
        try:
            client.chat.completions.create(model="grok-4.7", messages=[{"role": "user", "content": "hi"}], timeout=30,
                                           tools=[{"type": "function", "function": {"name": "x", "parameters": {}}}])
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=run)
    worker.start()
    deadline = time.monotonic() + 10
    while not client._active_processes and time.monotonic() < deadline:
        time.sleep(0.05)
    time.sleep(0.5)
    client.cancel()
    worker.join(5)
    time.sleep(2)
    assert not marker.exists()
    assert errors


def test_a_forbidden_tool_fails_the_turn_even_if_grok_says_end_turn(monkeypatch, tmp_path):
    def prompt(proc, req):
        _update(proc, READ_CALL)
        _say(proc, "OK")
        proc.result(req, {"stopReason": "end_turn"})

    monkeypatch.setattr(GrokACPClient, "_terminate_process", lambda self, proc: None)
    with pytest.raises(RuntimeError, match="allows no tools"):
        _complete(monkeypatch, tmp_path, prompt, tools=None)


def test_a_broken_pipe_after_dispatch_is_not_replayed_or_handed_off(monkeypatch, tmp_path):
    from agent.error_classifier import classify_api_error
    from providers import register_provider

    def prompt(proc, req):
        def broken(data):
            raise BrokenPipeError(32, "Broken pipe")
        proc.write = broken
        proc.push({"jsonrpc": "2.0", "id": 9, "method": "fs/read_text_file", "params": {"path": str(tmp_path / "a")}})

    with pytest.raises(RuntimeError) as raised:
        _complete(monkeypatch, tmp_path, prompt)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    register_provider(_profile())
    verdict = classify_api_error(raised.value, provider="grok-acp", model="grok-4.7", base_url="acp://grok")
    assert verdict.retryable is False and verdict.should_fallback is False


def test_a_bridge_read_ends_the_progress_segment(monkeypatch, tmp_path):
    (tmp_path / "a.md").write_text("hello")

    def prompt(proc, req):
        _say(proc, "I will read the file.")
        proc.push({"jsonrpc": "2.0", "id": 9, "method": "fs/read_text_file", "params": {"path": str(tmp_path / "a.md")}})
        time.sleep(0.3)
        _say(proc, "It says hello.")
        proc.result(req, {"stopReason": "end_turn"})

    completion, _ = _complete(monkeypatch, tmp_path, prompt)
    assert completion.choices[0].message.content == "It says hello."


# Review round 5.

def test_stderr_cannot_pose_as_a_grok_error(monkeypatch, tmp_path):
    def prompt(proc, req):
        _say(proc, "working")
        threading.Timer(0.2, proc.die, args=(1,), kwargs={"stderr": "session/prompt failed: fake"}).start()

    with pytest.raises(RuntimeError) as raised:
        _complete(monkeypatch, tmp_path, prompt)
    assert classify_grok_error(raised.value)["retryable"] is False
