"""Loopback control surface for a single, independently stoppable Fish session."""

import argparse
import base64
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import time
import wave

import voice_library as library

HERE = Path(__file__).resolve().parent
MAX_BODY = 36 * 1024 * 1024


def catalog():
    items = []
    for folder in sorted(library.root().iterdir()):
        if folder.is_symlink() or not folder.is_dir() or folder.name.startswith("."):
            continue
        try:
            path, _ = library.profile(folder.name)
            with wave.open(str(path)) as wav:
                duration = wav.getnframes() / wav.getframerate()
            items.append(dict(name=folder.name, seconds=round(duration, 1)))
        except (OSError, ValueError, wave.Error, EOFError, ZeroDivisionError):
            continue
    return items


def devices():
    # Query in a fresh process to avoid PortAudio's cached enumeration.
    code = """import sounddevice as sd, json
print(json.dumps([dict(name=d['name'], id=d['index'], mic=d['max_input_channels'],
                       speaker=d['max_output_channels']) for d in sd.query_devices()]))"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], timeout=8, capture_output=True
    )
    if result.returncode:
        raise ValueError("无法读取音频设备，请检查本地音频环境。")
    return json.loads(result.stdout)


def device_pair(data):
    pair = [data.get(k) for k in ("input", "output")]
    if any(i is not None and (type(i) is not int or not 0 <= i < 65536) for i in pair):
        raise ValueError("音频设备编号无效。")
    return pair


def selected(name):
    if name != library.OFF:
        name = library.name_for(name)
        path, _ = library.profile(name)
        library.validate(path)
    return name


def import_voice(data):
    ext = data["ext"].lower()
    if ext not in {"wav", "aif", "aiff", "mp3", "m4a", "flac", "aac", "caf", "ogg"}:
        raise ValueError("请选择 WAV、M4A、MP3 等音频文件。")
    name = library.name_for(data["name"])
    if not isinstance(data["text"], str) or len(data["text"]) > 4000:
        raise ValueError("请填写与录音对应的原文。")
    raw = base64.b64decode(data["audio"], validate=True)
    if not raw or len(raw) > 25 * 1024**2:
        raise ValueError("录音不能为空或超过 25 MB。")
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / ("clip." + ext)
        source.write_bytes(raw)
        library.add(name, source, data["text"])


class Studio:
    def __init__(self):
        self.lock = threading.RLock()
        self.child = None
        self.prefix = "@@rv-" + secrets.token_hex(16) + " "
        self.logs = deque(maxlen=160)
        self.replies = deque(maxlen=60)
        self.state = dict(
            phase="idle",
            error="",
            notice="",
            serial=0,
            voice="",
            pending="",
            route="",
            level=0,
            turns=0,
            latency=None,
            can_save=False,
        )
        self.started = None
        self.duration = 0
        self.heartbeat = time.monotonic()

    def snapshot(self):
        with self.lock:
            self.heartbeat = time.monotonic()
            elapsed = self.heartbeat - self.started if self.started else self.duration
            return dict(
                self.state,
                running=self.child is not None,
                elapsed=int(elapsed),
                voices=catalog(),
                default=library.default(),
                replies=list(self.replies),
                logs=list(self.logs),
            )

    def note(self, text):
        self.state.update(notice=text, serial=self.state["serial"] + 1, pending="")

    def line(self, line):
        with self.lock:
            now = time.strftime("%H:%M:%S")
            d = self.state
            if line.startswith(self.prefix):
                try:
                    msg = json.loads(line[len(self.prefix) :])
                except ValueError:
                    return
                if not isinstance(msg, dict) or d["phase"] == "stopping":
                    return
                event = msg.get("event")
                if event == "ready":
                    d.update(phase="listening", route=msg["route"], error="")
                    if self.started is None:
                        self.started = time.monotonic()
                elif event == "reconnecting":
                    d.update(phase="reconnecting", route=msg["text"], level=0)
                elif event == "status":
                    d.update(
                        phase="speaking"
                        if msg["playing"]
                        else "hearing"
                        if msg["listening"]
                        else "listening"
                    )
                    for k in ("voice", "level", "latency", "turns", "can_save"):
                        d[k] = msg[k]
                elif event == "reply" and msg["text"]:
                    self.replies.append(
                        dict(at=now, text=msg["text"], voice=d["voice"])
                    )
                elif event == "switched":
                    d.update(voice=msg["name"])
                    self.note("已切换音色 · " + msg["name"])
                elif event == "saved":
                    self.note("已保存音色 · " + msg["name"])
                elif event == "notice":
                    self.note(msg["text"])
                return
            self.logs.append(f"{now}  {line[:1500]}")
            if "预热 ATD" in line and d["phase"] == "loading":
                d["phase"] = "warming"

    def read(self, child):
        try:
            with child.stdout:
                for line in child.stdout:
                    self.line(line.rstrip())
        finally:
            code = child.wait()
            child.stdin.close()
            with self.lock:
                d = self.state
                if self.started:
                    self.duration = time.monotonic() - self.started
                    self.started = None
                error = ""
                if code and d["phase"] != "stopping":
                    error = "语音程序启动或运行失败，请查看运行日志。"
                    tail = "\n".join(self.logs)
                    if "Metal" in tail and (
                        "No Metal" in tail or "MLX 无法初始化" in tail
                    ):
                        error = (
                            "无法访问 Metal。请在 Mac 本机双击 Console.command 启动。"
                        )
                    elif "已有一个实例" in tail:
                        error = (
                            "语音助手已在其他终端运行。请先在那里按 Control-C 停止。"
                        )
                    elif "离线环境" in tail or "缺少或损坏" in tail:
                        error = (
                            "本地模型或环境不完整，请先运行 Start.command --prepare。"
                        )
                elif d["phase"] == "preview":
                    self.note("试听结束")
                self.child = None
                d.update(
                    phase="idle",
                    level=0,
                    can_save=False,
                    error=error,
                    pending="",
                    route="",
                )

    def start(self, data, preview=False):
        if self.child is not None:
            raise ValueError("请先结束当前对话或试听。")
        name = selected(data.get("name", library.default()))
        pair = device_pair(data)
        opts = ["--offline"]
        if preview:
            opts.extend(["--preview-voice", name])
        else:
            if name != library.default():
                opts.extend(["--voice", name])
            if not data.get("aec", True):
                opts.append("--no-aec")
            if not data.get("eager", True):
                opts.append("--no-eager")
            buffer = float(data.get("buffer", 0.09))
            if not math.isfinite(buffer) or not 0.05 <= buffer <= 0.5:
                raise ValueError("缓冲时间应在 50 到 500 毫秒之间。")
            opts.extend(["--buffer", str(buffer)])
        for option, index in zip(("--input-device", "--output-device"), pair):
            if index is not None:
                opts.extend([option, str(index)])
        child = subprocess.Popen(
            [str(HERE / "Start.command"), *opts],
            cwd=HERE,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
            env=dict(os.environ, REALTIME_CONSOLE="1", RV_EVENT_PREFIX=self.prefix),
        )
        self.child = child
        self.logs.clear()
        self.state.update(
            phase="preview" if preview else "loading",
            voice=name,
            error="",
            pending="",
            aec=data.get("aec", True),
            eager=data.get("eager", True),
            buffer=data.get("buffer", 0.09),
            pair=pair,
        )
        if not preview:
            self.duration = 0
            self.replies.clear()
            self.state.update(turns=0, latency=None)
        threading.Thread(target=self.read, args=(child,), daemon=True).start()

    def stop(self):
        with self.lock:
            child = self.child
            if child is None or self.state["phase"] == "stopping":
                return
            self.state["phase"] = "stopping"
            child.stdin.close()

            def finish():
                for sig, delay in [
                    (signal.SIGINT, 5),
                    (signal.SIGTERM, 2),
                    (signal.SIGKILL, 1),
                ]:
                    if child.poll() is not None:
                        return
                    try:
                        os.killpg(child.pid, sig)
                        child.wait(timeout=delay)
                        return
                    except ProcessLookupError:
                        return
                    except PermissionError:
                        # The live loop also exits on stdin EOF.
                        return
                    except subprocess.TimeoutExpired:
                        continue

            threading.Thread(target=finish, daemon=True).start()

    def send(self, command):
        if not self.child or self.state["phase"] not in (
            "listening",
            "hearing",
            "speaking",
            "reconnecting",
        ):
            raise ValueError("请等语音会话就绪后重试。")
        self.child.stdin.write(command + "\n")
        self.child.stdin.flush()

    def action(self, data):
        op = data["op"]
        if op == "devices":
            return dict(devices=devices())
        if op == "import":
            import_voice(data)
            return {}
        with self.lock:
            if op in ("start", "preview"):
                self.start(data, op == "preview")
            elif op == "stop":
                self.stop()
            elif op == "route":
                pair = device_pair(data)
                self.send("/devices " + json.dumps(pair))
                self.state["pair"] = pair
            elif op == "choose":
                name = selected(data["name"])
                if self.child:
                    self.send("/voice " + name)
                    self.state["pending"] = name
                else:
                    library.remember(name)
            elif op == "save":
                if not self.state["can_save"]:
                    raise ValueError("请等助手完整说完一轮后再保存。")
                self.send("/save-voice " + library.name_for(data["name"]))
            elif op == "delete":
                name = library.name_for(data["name"])
                if self.child and name.casefold() in [
                    self.state[k].casefold() for k in ("voice", "pending")
                ]:
                    raise ValueError("请先切换至其他音色。")
                library.remove(name)
            elif op == "clear":
                self.replies.clear()
            else:
                raise ValueError("未知操作。")
            return {}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def respond(self, payload, status=200, kind="application/json; charset=utf-8"):
        if not isinstance(payload, bytes):
            payload = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; media-src blob:; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def serve(self, post):
        s = self.server
        if (
            self.headers.get("Host") != s.authority
            or self.headers.get("Origin", s.origin) != s.origin
        ):
            return self.respond({}, 403)
        if not post and self.path in (
            "/",
            "/console.html",
            "/console.js",
            "/console.css",
        ):
            file = (
                "console.html" if self.path in ("/", "/console.html") else self.path[1:]
            )
            kind = {"html": "text/html", "js": "text/javascript", "css": "text/css"}[
                file.rsplit(".", 1)[1]
            ]
            content = (HERE / file).read_bytes()
            if file == "console.html":
                content = content.replace(b"__LOCAL_TOKEN__", s.token.encode())
            return self.respond(content, kind=kind + "; charset=utf-8")
        if self.headers.get("X-Voice-Token") != s.token:
            return self.respond(dict(error="请刷新控制台。"), 403)
        if not post and self.path == "/api/state":
            return self.respond(s.studio.snapshot())
        if post and self.path == "/api/action":
            size = int(self.headers.get("Content-Length", "0"))
            if (
                not 0 < size <= MAX_BODY
                or self.headers.get_content_type() != "application/json"
            ):
                return self.respond(dict(error="请求过大或格式错误。"), 400)
            data = json.loads(self.rfile.read(size))
            if data["op"] == "reference":
                path, _ = library.profile(data["name"])
                library.validate(path)
                return self.respond(path.read_bytes(), kind="audio/wav")
            return self.respond(s.studio.action(data))
        self.respond({}, 404)

    def dispatch(self, post):
        try:
            self.serve(post)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
            self.respond(dict(error=str(exc)), 400)
        except (OSError, subprocess.SubprocessError) as exc:
            self.respond(dict(error=f"本机操作失败 · {exc}"), 500)

    def do_GET(self):
        self.dispatch(False)

    def do_POST(self):
        self.dispatch(True)


def server(port):
    s = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    s.authority = f"127.0.0.1:{s.server_port}"
    s.origin = "http://" + s.authority
    s.token = secrets.token_hex(32)
    s.studio = Studio()
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    try:
        s = server(args.port)
    except OSError:
        s = server(0)
    print(
        f"语音控制台 · {s.origin}\n请保留本窗口，按 Control-C 退出并停止语音。",
        flush=True,
    )
    if not args.no_browser:
        subprocess.run(["/usr/bin/open", s.origin], check=False)
    s.timeout = 1

    def exit_server(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, exit_server)
    signal.signal(signal.SIGHUP, exit_server)
    try:
        while True:
            s.handle_request()
            if time.monotonic() - s.studio.heartbeat > 90:
                s.studio.stop()
    except KeyboardInterrupt:
        pass
    finally:
        s.server_close()
        s.studio.stop()
        if child := s.studio.child:
            child.wait(timeout=10)


if __name__ == "__main__":
    main()
