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
from unittest.mock import patch

import console_server as web
import voice_library as library
from voice_controls import VoiceControls
from test_voices import wav


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(library, "ROOT", self.root / "voices"))
        self.s = web.server(0)
        self.addCleanup(self.s.server_close)
        thread = threading.Thread(
            target=self.s.serve_forever, args=(0.03,), daemon=True
        )
        thread.start()
        self.addCleanup(self.s.shutdown)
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
