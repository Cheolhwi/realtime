"""Exercise the loopback API, subprocess bridge and library using only test files."""

import base64
from http.client import HTTPConnection
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, patch

import console_server as web
from agent.context import PRESETS
import audio.voice_library as library
from agent.controls import VoiceControls
from tests.test_voices import wav


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(library, "ROOT", self.root / "voices"))
        clean_env = {
            k: v for k, v in os.environ.items() if not k.startswith("RV_DELEGATE_")
        }
        self.enterContext(patch.dict(os.environ, clean_env, clear=True))
        self.s = web.server(0)
        self.addCleanup(self.s.server_close)
        thread = threading.Thread(
            target=self.s.serve_forever, args=(0.03,), daemon=True
        )
        thread.start()
        self.addCleanup(self.s.shutdown)
        self.addCleanup(self.s.studio.manager.close)
        self.addCleanup(self.s.studio.stop)

    def request(self, path="/api/state", data=None, status=200, **headers):
        conn = HTTPConnection(self.s.authority, timeout=5)
        try:
            headers = {
                "Content-Type": "application/json",
                "X-Voice-Token": self.s.token,
                **headers,
            }
            conn.request(
                "POST" if data else "GET",
                path,
                json.dumps(data) if data else None,
                headers,
            )
            r = conn.getresponse()
            body = r.read()
            self.assertEqual(r.status, status, body[:120])
            return (
                json.loads(body)
                if r.headers.get_content_type() == "application/json"
                else body
            )
        finally:
            conn.close()

    def op(self, op, status=200, **values):
        return self.request("/api/action", dict(op=op, **values), status)

    def test_page_and_local_access(self):
        self.assertIn(self.s.token.encode(), self.request("/"))
        for path in ["/console.js", "/console.css"]:
            self.assertTrue(self.request(path))
        self.request("/voice.py", status=404)
        self.request(status=403, Host="outside.invalid")
        self.request(status=403, Origin="https://outside.invalid")
        self.request(status=403, **{"X-Voice-Token": "bad"})
        self.op("start", 400, buffer=2)
        self.op("route", 400, input="abc")
        self.op("choose", 400, name="../escape")
        self.assertFalse(self.request()["running"])

    def test_default_mac_tools_run_immediately_and_respect_off(self):
        with (
            patch("tools.builtin.mac", return_value="30") as mac,
            patch(
                "tools.builtin.app_path", return_value=Path("/Applications/Safari.app")
            ),
        ):
            self.op("tool_run", name="open_app", args={"app": "Safari"})
            self.wait_for(lambda s: s["jobs"][0]["status"] == "success")
            mac.assert_awaited_once_with("/usr/bin/open", "/Applications/Safari.app")
            self.op("tool_run", name="set_volume", args={"level": 30})
            self.wait_for(lambda s: s["jobs"][0]["status"] == "success")
            self.assertEqual(mac.await_count, 2)
            self.op("tool_policy", name="open_app", policy="off")
            self.op("tool_run", 400, name="open_app", args={"app": "Safari"})
            self.assertEqual(mac.await_count, 2)

    def test_tool_approvals_use_authenticated_api(self):
        payload = dict(op="tool_run", name="set_volume", args=dict(level=25))
        self.request("/api/action", payload, 403, **{"X-Voice-Token": "bad"})
        self.op("tool_policy", name="set_volume", policy="ask")
        self.op("tool_run", 400, name="set_volume", args={"level": 256})
        self.assertEqual(self.request()["jobs"], [])
        job = self.request("/api/action", payload)
        self.assertEqual(self.request()["jobs"][0]["status"], "pending")
        self.op("tool_decide", **job, decision="deny")
        self.op("tool_decide", 400, **job, decision="approve")
        self.assertEqual(self.request()["jobs"][0]["status"], "denied")
        self.op("tool_clear")
        self.assertEqual(self.request()["jobs"], [])

    def test_upload_choose_play_delete(self):
        path = self.root / "file.wav"
        wav(path)
        fields = dict(
            name="落日",
            ext="wav",
            text="格式测试",
            audio=base64.b64encode(path.read_bytes()).decode(),
        )
        self.op("import", **fields)
        self.op("import", 400, **fields)
        self.assertEqual(self.request()["voices"][0]["name"], "落日")
        self.assertEqual(self.op("reference", name="落日")[:4], b"RIFF")
        self.op("choose", name="落日")
        self.assertEqual(self.request()["default"], "落日")
        self.op("delete", name="落日")
        self.assertEqual(self.request()["default"], "off")
        self.assertTrue(path.is_file())

    def wait_for(self, predicate):
        until = time.monotonic() + 4
        while time.monotonic() < until:
            s = self.request()
            if predicate(s):
                return s
            time.sleep(0.02)
        self.fail(str(s))

    def test_control_process(self):
        # No default launch, microphone, model or speaker in this fixture.
        self.enterContext(patch.object(web, "HERE", self.root))
        run = self.root / "Start.command"
        run.write_text(
            "#!"
            + sys.executable
            + "\n"
            + """
import json,os,sys
def say(event,**kw):
    print(os.environ["RV_EVENT_PREFIX"]+json.dumps(dict(event=event,**kw)),flush=True)
assert "--offline" in sys.argv
if "--preview-voice" in sys.argv:
    sys.exit(0)
assert "--no-aec" in sys.argv
say("ready",route="input to output")
say("status",playing=False,listening=False,voice="off",level=0,turns=1,latency=123,can_save=True)
say("reply",text="第一条")
for line in sys.stdin:
    cmd,arg=line.strip().split(" ",1)
    if cmd=="/devices":
        say("ready",route=arg)
    elif cmd=="/voice":
        say("switched",name=arg)
    elif cmd=="/save-voice":
        say("saved",name=arg)
"""
        )
        run.chmod(0o700)
        self.op("start", aec=False)
        s = self.wait_for(lambda s: s["replies"])
        self.assertEqual(s["replies"][0]["text"], "第一条")
        self.assertEqual(s["latency"], 123)
        self.op("start", 400)
        self.op("route", input=4, output=None)
        self.op("choose", name="off")
        self.op("save", name="新声音")
        s = self.wait_for(lambda s: s["serial"] == 2)
        self.assertEqual(s["route"], "[4, null]")
        self.assertIn("新声音", s["notice"])
        self.op("clear")
        self.assertFalse(self.request()["replies"])
        self.op("stop")
        self.assertFalse(self.wait_for(lambda s: not s["running"])["error"])
        self.op("preview", name="off")
        self.assertEqual(
            self.wait_for(lambda s: not s["running"])["notice"], "试听结束"
        )

    def test_command_pipe_does_not_lose_second_line(self):
        r, w = os.pipe()
        with (
            os.fdopen(r, "r") as read,
            os.fdopen(w, "w") as write,
            patch("sys.stdin", read),
            patch.dict(os.environ, REALTIME_CONSOLE="1"),
            patch("sys.stdout", io.StringIO()),
        ):
            c = VoiceControls("off")
            s = NS(reply=None, listening=False)
            write.write("/devices [1, null]\n/devices [2, 3]\n")
            write.flush()
            c.poll(s)
            self.assertEqual(c.devices, [1, None])
            c.poll(s)
            self.assertEqual(c.devices, [2, 3])
            write.close()
            with self.assertRaises(KeyboardInterrupt):
                c.poll(s)

    def test_context_config_memory_compact_and_reset_api(self):
        # Auth enforcement on every new endpoint.
        for payload in (
            dict(op="context_update", preset="coder"),
            dict(op="memory_add", text="偏好简洁回答"),
            dict(op="memory_delete", index=0),
            dict(op="memory_clear"),
            dict(op="context_compact"),
            dict(op="context_reset"),
            dict(op="harness_run", suite="all"),
            dict(op="delegate_update", enabled=False),
            dict(op="delegate_models"),
        ):
            self.request("/api/action", payload, 403, **{"X-Voice-Token": "bad"})

        # Validation failures return 400.
        self.op("context_update", 400)
        self.op("context_update", 400, preset="nonexistent")
        self.op("context_update", 400, max_context_tokens=True)
        self.op("context_update", 400, max_context_tokens=500)
        self.op("context_update", 400, compact_threshold=0.1)
        self.op("context_update", 400, max_tool_steps=9)
        self.op("context_update", 400, trace_enabled="yes")
        self.op("memory_add", 400, text="   ")
        self.op("memory_delete", 400, index=0)
        self.op("memory_delete", 400, index="0")

        # Update config and verify snapshot.
        self.op(
            "context_update",
            preset="coder",
            custom_instructions="始终先给结论。",
            max_context_tokens=16384,
            compact_threshold=0.8,
            max_tool_steps=3,
            trace_enabled=False,
        )
        ctx = self.request()["context"]
        self.assertEqual(ctx["preset"], "coder")
        self.assertEqual(ctx["custom_instructions"], "始终先给结论。")
        self.assertEqual(ctx["max_context_tokens"], 16384)
        self.assertAlmostEqual(ctx["compact_threshold"], 0.8)
        self.assertEqual(ctx["max_tool_steps"], 3)
        self.assertFalse(ctx["trace_enabled"])
        self.assertIn("始终先给结论。", ctx["rendered_static_prompt"])

        # Memory CRUD.
        res = self.op("memory_add", text="用户在上海")
        self.assertEqual(res["memories"], ["用户在上海"])
        self.op("memory_add", text="常用 Python")
        ctx = self.request()["context"]
        self.assertEqual(ctx["memories"], ["用户在上海", "常用 Python"])
        self.assertIn("用户在上海", ctx["rendered_dynamic_context"])
        self.op("memory_delete", index=0)
        self.assertEqual(self.request()["context"]["memories"], ["常用 Python"])

        # Idle compact and reset preserve config & memories.
        self.s.studio.context.record_turn(spoken="第一句测试回复", context_tokens=2048)
        self.s.studio.traces.append(dict(turn_id=1, at="12:00:00", spoken="第一句"))
        self.op("context_compact")
        ctx = self.request()["context"]
        self.assertEqual(ctx["compactions"], 1)
        self.assertTrue(ctx["compacted_summary"])

        self.op("context_reset")
        snap = self.request()
        self.assertEqual(snap["traces"], [])
        self.assertEqual(snap["context"]["compacted_summary"], "")
        self.assertEqual(snap["context"]["preset"], "coder")
        self.assertEqual(snap["context"]["memories"], ["常用 Python"])

        self.op("memory_clear")
        self.assertEqual(self.request()["context"]["memories"], [])

    def test_context_and_harness_child_bridge(self):
        self.enterContext(patch.object(web, "HERE", self.root))
        self.enterContext(
            patch.dict(os.environ, {"RV_DELEGATE_API_KEY": "sk-secret-must-strip"})
        )
        run = self.root / "Start.command"
        run.write_text(
            "#!"
            + sys.executable
            + "\n"
            + """
import json, os, sys
def say(event, **kw):
    print(os.environ["RV_EVENT_PREFIX"] + json.dumps(dict(event=event, **kw), ensure_ascii=False), flush=True)
assert "RV_DELEGATE_API_KEY" not in os.environ
cfg = json.loads(os.environ["RV_CONTEXT_CONFIG"])
assert cfg["preset"] == "english"
say("ready", route="virtual audio")
say("harness", snapshot=dict(state="listening", trace_id="tr-1", turns=1, tool_calls_total=2, interruptions=0, compactions=0, errors=0))
say("context", snapshot=dict(context_tokens=4500, static_prefix_tokens=800, dynamic_context_tokens=400, compactions=1, prefix_cache_status="hit", compacted_summary="摘要内容", rendered_static_prompt="STATIC", rendered_dynamic_context="DYNAMIC"))
say("trace", span=dict(turn_id=1, at="12:00:01", ttfa_ms=145.2, context_tokens=4500, spoken="Hello there", tool_calls=[dict(name="weather", status="success", elapsed_ms=120)]))
for line in sys.stdin:
    line = line.strip()
    if line.startswith("/context-config "):
        payload = json.loads(line.split(" ", 1)[1])
        say("notice", text="cfg:" + payload["preset"] + ":" + str(len(payload["memories"])))
    elif line == "/compact":
        say("notice", text="compacted")
    elif line == "/reset":
        say("notice", text="reset-done")
"""
        )
        run.chmod(0o700)
        self.op("context_update", preset="english")
        self.op("start", aec=False)
        s = self.wait_for(lambda st: len(st["traces"]) == 1)
        self.assertEqual(s["context"]["context_tokens"], 4500)
        self.assertEqual(s["context"]["prefix_cache_status"], "hit")
        self.assertEqual(s["context"]["compactions"], 1)
        self.assertEqual(s["context"]["preset"], "english")
        self.assertEqual(s["harness"]["state"], "listening")
        self.assertEqual(s["harness"]["tool_calls_total"], 2)
        self.assertEqual(s["traces"][0]["spoken"], "Hello there")

        self.op("memory_add", text="prefers English")
        s = self.wait_for(lambda st: st["notice"] == "cfg:english:1")
        self.assertEqual(s["context"]["memories"], ["prefers English"])

        self.op("context_update", preset="concise")
        self.wait_for(lambda st: st["notice"] == "cfg:concise:1")

        self.op("context_compact")
        self.wait_for(lambda st: st["notice"] == "compacted")

        self.op("context_reset")
        s = self.wait_for(lambda st: st["notice"] == "reset-done")
        self.assertEqual(s["traces"], [])

        self.op("stop")
        s = self.wait_for(lambda st: not st["running"])
        self.assertEqual(s["harness"]["state"], "idle")
        self.assertEqual(s["context"]["context_tokens"], 0)

    def test_harness_run_api(self):
        self.op("harness_run", 400, suite="invalid_suite")
        gate = threading.Event()
        fake_report = {
            "suite": "turns",
            "passed": 2,
            "failed": 0,
            "total": 2,
            "duration_ms": 42,
            "ok": True,
            "results": [
                {
                    "id": "eager_accept",
                    "title": "Eager accept",
                    "category": "turns",
                    "ok": True,
                    "duration_ms": 20,
                    "metrics": {},
                    "error": "",
                },
                {
                    "id": "barge_in",
                    "title": "Barge in",
                    "category": "turns",
                    "ok": True,
                    "duration_ms": 22,
                    "metrics": {},
                    "error": "",
                },
            ],
        }

        def slow_suite(suite="all", *, live_metal=False):
            gate.wait(timeout=3)
            return {**fake_report, "suite": suite}

        fake_mod = NS(run_suite=slow_suite)
        with patch.dict(sys.modules, {"harness_eval": fake_mod}):
            res = self.op("harness_run", suite="turns")
            self.assertEqual(res["phase"], "running")
            # Reject concurrent run while in progress.
            self.op("harness_run", 400, suite="turns")
            gate.set()
            s = self.wait_for(lambda st: st["harness_eval"]["phase"] == "ready")
            self.assertEqual(s["harness_eval"]["report"]["passed"], 2)
            self.assertIn("通过 2/2", s["harness_eval"]["text"])

    def test_delegate_api_masking_and_tool_registration(self):
        # Initially unconfigured -> ask_expert is registered as off.
        snap = self.request()
        self.assertFalse(snap["delegate"]["configured"])
        expert = next(t for t in snap["tools"] if t["name"] == "ask_expert")
        self.assertEqual(expert["policy"], "off")

        secret = "sk-test-secret-key-9876543210"
        self.op(
            "delegate_update",
            enabled=True,
            base_url="https://example.invalid",
            api_key=secret,
            model="deepseek-flash",
            protocol="openai",
            max_tokens=2048,
        )
        snap = self.request()
        serialized = json.dumps(snap, ensure_ascii=False)
        self.assertNotIn(secret, serialized)
        self.assertTrue(snap["delegate"]["configured"])
        self.assertTrue(snap["delegate"]["has_api_key"])
        self.assertEqual(snap["delegate"]["api_key_masked"], "sk-test...3210")
        expert = next(t for t in snap["tools"] if t["name"] == "ask_expert")
        self.assertEqual(expert["policy"], "auto")

        # Updating model without api_key preserves existing secret.
        self.op("delegate_update", model="deepseek-reasoner")
        snap = self.request()
        self.assertEqual(snap["delegate"]["model"], "deepseek-reasoner")
        self.assertTrue(snap["delegate"]["has_api_key"])
        self.assertTrue(snap["delegate"]["configured"])

        # Model discovery endpoint works via authenticated API (including overrides).
        mock_list = AsyncMock(return_value=["deepseek-flash", "deepseek-reasoner"])
        with patch.object(self.s.studio.delegate, "list_models", new=mock_list):
            res = self.op(
                "delegate_models",
                base_url="https://alt.invalid",
                protocol="openai",
            )
            self.assertEqual(res["models"], ["deepseek-flash", "deepseek-reasoner"])
            mock_list.assert_awaited_once_with(
                base_url="https://alt.invalid", protocol="openai"
            )

        # Clearing key disables ask_expert cleanly.
        self.op("delegate_update", clear_api_key=True)
        snap = self.request()
        self.assertFalse(snap["delegate"]["has_api_key"])
        self.assertFalse(snap["delegate"]["configured"])
        expert = next(t for t in snap["tools"] if t["name"] == "ask_expert")
        self.assertEqual(expert["policy"], "off")

    def test_persistence_with_explicit_paths(self):
        ctx_path = self.root / "context_profile.local.json"
        del_path = self.root / "delegate.local.json"
        studio = web.Studio(context_path=ctx_path, delegate_path=del_path)
        self.addCleanup(studio.manager.close)
        studio.action(dict(op="context_update", preset="coder"))
        studio.action(dict(op="memory_add", text="持久测试"))
        studio.action(
            dict(
                op="delegate_update",
                enabled=True,
                base_url="https://example.invalid",
                api_key="sk-persist-1234567890",
                model="deepseek-flash",
            )
        )
        self.assertTrue(ctx_path.is_file())
        self.assertTrue(del_path.is_file())
        self.assertEqual(del_path.stat().st_mode & 0o777, 0o600)

        reloaded = web.Studio(context_path=ctx_path, delegate_path=del_path)
        self.addCleanup(reloaded.manager.close)
        self.assertEqual(reloaded.context.config.preset, "coder")
        self.assertEqual(reloaded.context.config.memories, ["持久测试"])
        self.assertTrue(reloaded.delegate.config.configured())

    def test_main_harness_cli_exit_codes(self):
        ok_report = {
            "suite": "all",
            "passed": 1,
            "failed": 0,
            "total": 1,
            "duration_ms": 10,
            "ok": True,
            "results": [
                {
                    "id": "s1",
                    "title": "Scenario 1",
                    "category": "turns",
                    "ok": True,
                    "duration_ms": 10,
                    "metrics": {},
                    "error": "",
                }
            ],
        }
        fail_report = {**ok_report, "passed": 0, "failed": 1, "ok": False}
        for report, expected_code in ((ok_report, 0), (fail_report, 1)):
            fake_mod = NS(run_suite=lambda suite="all": report)
            buf = io.StringIO()
            with (
                patch.dict(sys.modules, {"harness_eval": fake_mod}),
                patch.object(sys, "argv", ["console_server.py", "--harness"]),
                patch("sys.stdout", buf),
                self.assertRaises(SystemExit) as ctx,
            ):
                web.main()
            self.assertEqual(ctx.exception.code, expected_code)
            self.assertIn("Harness (all)", buf.getvalue())

    def test_nanami_delegate_style_forwarding_and_preview_context(self):
        try:
            import httpx2 as http
        except ImportError:
            import httpx as http

        # Default preset must not inject a persona style hint.
        default_ctx = self.s.studio._delegate_context_provider()
        self.assertNotIn("回复口吻要求：", default_ctx)

        # Switch to nanami preset and add a memory; verify snapshot & context forwarding.
        self.op("context_update", preset="nanami")
        self.op("memory_add", text="用户喜欢吃火锅")
        ctx_snap = self.request()["context"]
        self.assertEqual(ctx_snap["preset"], "nanami")
        self.assertEqual(ctx_snap["tts_instruct"], PRESETS["nanami"]["tts_instruct"])

        nanami_ctx = self.s.studio._delegate_context_provider()
        self.assertIn("回复口吻要求：", nanami_ctx)
        self.assertIn(PRESETS["nanami"]["title"], nanami_ctx)
        self.assertIn(PRESETS["nanami"]["prompt"], nanami_ctx)
        self.assertIn("用户喜欢吃火锅", nanami_ctx)

        # End-to-end ask_expert receives the nanami style hint in its system prompt.
        captured = {}

        def handler(request: http.Request) -> http.Response:
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return http.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "诶这波简单嘛，直接去吃铜锅涮肉呀。",
                            },
                        }
                    ]
                },
            )

        self.s.studio.delegate._transport = http.MockTransport(handler)
        self.op(
            "delegate_update",
            enabled=True,
            base_url="https://example.invalid",
            api_key="sk-style-forward-test-1234",
            model="deepseek-flash",
            protocol="openai",
        )
        self.op("tool_run", name="ask_expert", args={"question": "晚上吃什么好？"})
        s = self.wait_for(
            lambda st: st["jobs"] and st["jobs"][0]["status"] == "success"
        )
        self.assertIn("铜锅涮肉", s["jobs"][0]["result"]["answer"])
        sys_msg = captured["body"]["messages"][0]["content"]
        self.assertIn("回复口吻要求：", sys_msg)
        self.assertIn(PRESETS["nanami"]["title"], sys_msg)
        self.assertIn(PRESETS["nanami"]["prompt"], sys_msg)
        self.assertIn("用户喜欢吃火锅", sys_msg)

        # Preview mode passes RV_CONTEXT_CONFIG with the active nanami preset.
        self.enterContext(patch.object(web, "HERE", self.root))
        run = self.root / "Start.command"
        run.write_text(
            "#!"
            + sys.executable
            + "\n"
            + """
import json, os, sys
assert "--preview-voice" in sys.argv
cfg = json.loads(os.environ["RV_CONTEXT_CONFIG"])
assert cfg["preset"] == "nanami", cfg
sys.exit(0)
"""
        )
        run.chmod(0o700)
        self.op("preview", name="off")
        s = self.wait_for(lambda st: not st["running"])
        self.assertEqual(s["error"], "")
        self.assertEqual(s["notice"], "试听结束")

        # Other non-default presets forward their own style; default clears it.
        self.op("context_update", preset="coder")
        coder_ctx = self.s.studio._delegate_context_provider()
        self.assertIn(PRESETS["coder"]["title"], coder_ctx)
        self.assertNotIn(PRESETS["nanami"]["title"], coder_ctx)

        self.op("context_update", preset="default")
        self.assertNotIn("回复口吻要求：", self.s.studio._delegate_context_provider())
