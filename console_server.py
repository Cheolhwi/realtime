"""Loopback control surface for a single, independently stoppable Fish session."""

import argparse
import asyncio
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
import weakref

import audio.voice_library as library
from agent.context import ContextConfig, ContextManager, DEFAULT_PROFILE_NAME, PRESETS
from agent.memory import DEFAULT_MEMORY_DB_NAME, MemoryStore
from tools.builtin import builtins
from tools.delegate import DEFAULT_DELEGATE_NAME, DelegateClient, DelegateConfig
from tools.manager import ToolError, ToolManager
from tools.mcp import discover
from agent.voice_tools import build_tool_instructions

HERE = Path(__file__).resolve().parent
MAX_BODY = 36 * 1024 * 1024
LIVE_CONTEXT_FIELDS = (
    "context_tokens",
    "static_prefix_tokens",
    "dynamic_context_tokens",
    "usage_ratio",
    "warn",
    "needs_compaction",
    "compactions",
    "turns_recorded",
    "prefix_cache_status",
    "compacted_summary",
    "recent_turns",
    "tool_scratchpad",
    "rendered_static_prompt",
    "rendered_dynamic_context",
)
HARNESS_SUITES = ("all", "turns", "tools", "context", "stress")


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
    _DELEGATE_ONLY_TOOLS = frozenset({"web_search", "news", "news_search"})

    def __init__(
        self,
        policy_path=None,
        context_path=None,
        delegate_path=None,
        memory_path=None,
    ):
        self.lock = threading.RLock()
        self.child = None
        self.manager = ToolManager()
        self.policy_path = policy_path
        self.context_path = context_path
        self.delegate_path = delegate_path
        self.context = ContextManager(
            ContextConfig.load(context_path), profile_path=context_path
        )
        self.delegate = DelegateClient(
            DelegateConfig.load(delegate_path), config_path=delegate_path
        )
        memory_enabled_by_default = True
        if memory_path is not None:
            resolved_memory_path = memory_path
        elif context_path is not None:
            resolved_memory_path = Path(context_path).parent / DEFAULT_MEMORY_DB_NAME
        elif policy_path is not None:
            resolved_memory_path = Path(policy_path).parent / DEFAULT_MEMORY_DB_NAME
        elif delegate_path is not None:
            resolved_memory_path = Path(delegate_path).parent / DEFAULT_MEMORY_DB_NAME
        else:
            # Bare Studio() without persistence paths (used by isolated unit tests):
            # keep SQLite strictly in-memory so tests never touch the workspace DB,
            # and default memory tools to "off" (matching ask_expert when unconfigured)
            # to preserve default builtin-policy assertions in existing tests.
            resolved_memory_path = ":memory:"
            memory_enabled_by_default = False
        self.memory_path = (
            Path(resolved_memory_path)
            if resolved_memory_path is not None
            and str(resolved_memory_path) != ":memory:"
            else None
        )
        self.memory = MemoryStore(resolved_memory_path)
        self._memory_finalizer = weakref.finalize(self, self.memory.close)
        self.live_context = None
        self.traces = deque(maxlen=40)
        self.harness_state = self._default_harness_state()
        self.harness_eval = dict(phase="idle", text="未运行", report=None)
        self.saved_policies = {}
        if policy_path is not None and policy_path.exists():
            try:
                raw = json.loads(policy_path.read_text())
                if not isinstance(raw, dict):
                    raise ValueError
                self.saved_policies = {
                    k: v
                    for k, v in raw.items()
                    if isinstance(k, str) and v in ("auto", "ask", "off")
                }
            except (OSError, ValueError):
                print("工具权限文件无法读取，已使用默认权限。", flush=True)
        for tool in builtins():
            self.manager.register(tool)
            policy = self.saved_policies.get(tool.name)
            if policy in ("auto", "ask", "off"):
                self.manager.configure(tool.name, policy)
        for tool in self.memory.make_tools():
            self.manager.register(tool)
            policy = self.saved_policies.get(tool.name)
            if policy in ("auto", "ask", "off"):
                self.manager.configure(tool.name, policy)
            elif not memory_enabled_by_default:
                self.manager.configure(tool.name, "off")
        self._register_delegate_tool()
        self.voice_job = None
        self.mcp = dict(phase="idle", text="未连接")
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

    @staticmethod
    def _default_harness_state():
        return dict(
            state="idle",
            trace_id="",
            turns=0,
            tool_calls_total=0,
            interruptions=0,
            compactions=0,
            errors=0,
        )

    def close(self):
        try:
            self.manager.close()
        finally:
            self.memory.close()

    def _delegate_meta(self):
        cfg = self.delegate.config
        return dict(
            routing_mode=cfg.routing_mode,
            enable_tools=bool(cfg.enable_tools),
            filler_enabled=bool(cfg.filler_enabled),
            filler_text=cfg.filler_text,
        )

    def _thinker_schemas(self):
        schemas = self.manager.schemas()
        cfg = self.delegate.config
        if (
            cfg.configured()
            and cfg.routing_mode == "prefer_expert"
            and cfg.enable_tools
            and self.manager.policies.get("ask_expert") != "off"
        ):
            return [
                s
                for s in schemas
                if not (
                    isinstance(s, dict)
                    and isinstance(s.get("function"), dict)
                    and s["function"].get("name") in self._DELEGATE_ONLY_TOOLS
                )
            ]
        return schemas

    def _context_snapshot(self):
        schemas = self._thinker_schemas()
        names = [
            s["function"]["name"]
            for s in schemas
            if isinstance(s, dict) and isinstance(s.get("function"), dict)
        ]
        meta = self._delegate_meta()
        tool_inst = (
            build_tool_instructions(
                names,
                routing_mode=meta["routing_mode"],
                expert_has_tools=meta["enable_tools"],
            )
            if schemas
            else ""
        )
        try:
            mem_stats = self.memory.stats()
        except Exception:
            mem_stats = {}
        snap = self.context.snapshot(
            tools=schemas,
            tool_instructions=tool_inst,
            voice=self.state["voice"],
            memory_stats=mem_stats,
        )
        if isinstance(self.live_context, dict):
            for key in LIVE_CONTEXT_FIELDS:
                if key in self.live_context:
                    snap[key] = self.live_context[key]
            max_tokens = max(1, int(snap.get("max_context_tokens") or 1))
            tokens = int(snap.get("context_tokens") or 0)
            snap["usage_ratio"] = round(tokens / max_tokens, 4)
            warn_threshold = getattr(self.context.config, "warn_threshold", 0.60)
            compact_threshold = float(snap.get("compact_threshold") or 0.75)
            snap["warn"] = tokens >= int(max_tokens * warn_threshold)
            snap["needs_compaction"] = tokens >= int(max_tokens * compact_threshold)
        return snap

    def _delegate_context_provider(self):
        with self.lock:
            snap = self._context_snapshot()
            sections = []
            dynamic = (snap.get("rendered_dynamic_context", "") or "").strip()
            if dynamic:
                sections.append(dynamic)

            try:
                facts = self.memory.list_facts(limit=10)
            except Exception:
                facts = []
            if facts:
                fact_lines = []
                for item in facts:
                    content = str(item.get("content") or "").strip()
                    kind = str(item.get("kind") or "preference").strip()
                    if content:
                        fact_lines.append(f"- [{kind}] {content}")
                if fact_lines:
                    sections.append("本地记忆偏好与约束：\n" + "\n".join(fact_lines))

            try:
                episodes = self.memory.recent_episodes(limit=2)
            except Exception:
                episodes = []
            if episodes:
                ep_lines = []
                for ep in episodes:
                    topic = str(ep.get("active_topic") or "").strip()
                    summary = " ".join(str(ep.get("summary") or "").split()).strip()
                    headline = topic or summary[:120]
                    if topic and summary and topic not in summary:
                        headline = f"{topic} — {summary[:100]}"
                    if headline:
                        ep_lines.append(f"- {headline[:160]}")
                if ep_lines:
                    sections.append("近期归档话题：\n" + "\n".join(ep_lines))

            preset_id = self.context.config.preset
            if preset_id != "default" and preset_id in PRESETS:
                preset = PRESETS[preset_id]
                preset_title = preset.get("title") or preset_id
                preset_prompt = preset.get("prompt") or ""
                style_hint = (
                    f"回复口吻要求：请保持「{preset_title}」风格（{preset_prompt}），"
                    "回答会直接送去语音播报，控制在两到四句自然简短口语，严禁使用 Markdown、网址链接或括号舞台动作。"
                )
                sections.append(style_hint)
            return "\n\n".join(sections)

    def _delegate_tools_provider(self):
        return [
            s
            for s in self.manager.schemas()
            if isinstance(s, dict)
            and isinstance(s.get("function"), dict)
            and s["function"].get("name") != "ask_expert"
        ]

    async def _delegate_tool_executor(self, name, args):
        if name == "ask_expert":
            raise ToolError("禁止递归调用深度推理工具。")
        loop = asyncio.get_running_loop()
        done = loop.create_future()

        def on_complete(job):
            if not done.done():
                loop.call_soon_threadsafe(done.set_result, job)

        job_id = self.manager.submit(name, args, origin="delegate", callback=on_complete)
        try:
            job = await done
        except asyncio.CancelledError:
            try:
                self.manager.decide(job_id, "cancel")
            except ToolError:
                pass
            raise
        result = job.get("result")
        return result if isinstance(result, dict) else {"text": str(result)}

    def _register_delegate_tool(self):
        tool = self.delegate.make_tool(
            context_provider=self._delegate_context_provider,
            tools_provider=self._delegate_tools_provider,
            tool_executor=self._delegate_tool_executor,
        )
        self.manager.replace_prefix(tool.name, [tool], front=True)
        if self.delegate.config.configured():
            policy = self.saved_policies.get(tool.name, "auto")
            if policy not in ("auto", "ask", "off"):
                policy = "auto"
        else:
            policy = "off"
        self.manager.configure(tool.name, policy)

    def fetch_delegate_models(self, data):
        overrides = {}
        for key in ("base_url", "protocol", "api_key"):
            if key in data and data[key] is not None:
                if not isinstance(data[key], str):
                    raise ValueError(f"参数 {key} 必须为文本。")
                if key == "api_key" and not data[key].strip():
                    continue
                overrides[key] = data[key]
        return asyncio.run(self.delegate.list_models(**overrides))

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
                mcp=self.mcp,
                context=self._context_snapshot(),
                delegate=self.delegate.public(),
                harness=dict(self.harness_state),
                traces=list(self.traces),
                harness_eval=dict(self.harness_eval),
                **self.manager.snapshot(),
            )

    def configure_tool(self, name, policy):
        with self.lock:
            if name not in self.manager.tools or policy not in ("auto", "ask", "off"):
                raise ToolError("该工具不支持此权限。")
            updated = {**self.saved_policies, name: policy}
            if self.policy_path is not None:
                with tempfile.TemporaryDirectory(dir=self.policy_path.parent) as tmp:
                    path = Path(tmp) / "policies.json"
                    path.write_text(
                        json.dumps(updated, indent=2, sort_keys=True) + "\n"
                    )
                    path.replace(self.policy_path)
            self.saved_policies = updated
            self.manager.configure(name, policy)
            self._forward_delegate_meta()

    def cancel_voice_tool(self):
        if self.voice_job:
            _, job_id = self.voice_job
            self.voice_job = None
            try:
                self.manager.decide(job_id, "cancel")
            except ToolError:
                pass  # Finished concurrently. Its callback will discard the result.

    def tool_call(self, msg):
        request = msg["request"]
        self.cancel_voice_tool()

        def completed(job):
            with self.lock:
                if self.voice_job != (request, job["id"]):
                    return
                self.voice_job = None
                try:
                    self.tool_result(request, job["result"], job["name"])
                except (OSError, ValueError):
                    pass  # The child has stopped.

        try:
            job_id = self.manager.submit(
                msg["name"], msg["args"], origin="voice", callback=completed
            )
            self.voice_job = (request, job_id)
        except ToolError as exc:
            self.tool_result(request, {"error": str(exc)})

    def tool_result(self, request, result, name=None):
        # Keep source links and technical diagnostics in the UI. Keep TTS natural and bounded.
        data = dict(result)
        raw_err = data.get("error")
        if isinstance(raw_err, str) and raw_err:
            user_action_errors = (
                "已拒绝，未执行。",
                "已取消等待。",
                "等待审批超时，未执行。",
                "工具不可用或已停用。",
                "工具繁忙，请稍后再试。",
            )
            if name == "weather" and raw_err.startswith(("城市定位", "天气预报查询")):
                data["error"] = "暂时没查到天气，请稍后再试。"
            elif raw_err not in user_action_errors:
                if name == "web_search":
                    data["error"] = "暂时没搜到相关内容，换个关键词再试试吧。"
                elif name == "news_search":
                    data["error"] = "暂时没查到相关新闻，请稍后再试。"
                elif name == "ask_expert":
                    data["error"] = "深度推理暂时没连上，请稍后再试。"
                elif any(
                    tok in raw_err
                    for tok in (
                        "DuckDuckGo",
                        "Bing",
                        "HTTP ",
                        "Error:",
                        "Exception",
                        "Traceback",
                    )
                ):
                    data["error"] = "工具暂时没执行成功，可以在控制台查看详情。"
        if name in ("news_search", "web_search") and "items" in data:
            data.pop("fallback", None)
            data["items"] = [
                {k: v for k, v in item.items() if k != "url"}
                for item in data["items"][:3]
            ]
        if name == "ask_expert":
            data.pop("usage", None)
            if isinstance(raw_err, str) and raw_err:
                data.pop("direct_speech", None)
            if isinstance(data.get("answer"), str):
                data["answer"] = data["answer"][:1800]
            if isinstance(data.get("spoken_answer"), str):
                data["spoken_answer"] = data["spoken_answer"][:1800]
            if "answer" in data and "text" in data:
                data.pop("text", None)
        if isinstance(data.get("text"), str):
            data["text"] = data["text"][:1800]
        self.send(
            "/tool-result "
            + json.dumps(dict(request=request, result=data), ensure_ascii=False)
        )

    async def connect_mcp(self):
        try:
            async with asyncio.timeout(30):
                tools = await discover(HERE / "mcp.local.json")
            with self.lock:
                self.manager.replace_prefix("mcp_", tools)
                for tool in tools:
                    policy = self.saved_policies.get(tool.name)
                    if policy in ("auto", "ask", "off"):
                        self.manager.configure(tool.name, policy)
                self.mcp = dict(phase="ready", text=f"已连接 · {len(tools)} 个工具")
        except ToolError as exc:
            with self.lock:
                self.mcp = dict(phase="error", text=str(exc))
        except Exception as exc:
            detail = " ".join(str(exc).split())
            msg = f"连接失败（{type(exc).__name__}" + (
                f": {detail}" if detail else ""
            ) + "）"
            with self.lock:
                self.mcp = dict(phase="error", text=msg[:200])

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
                if event == "tool_call" and d["phase"] in (
                    "listening",
                    "hearing",
                    "speaking",
                ):
                    self.tool_call(msg)
                elif event == "tool_cancel":
                    if self.voice_job and self.voice_job[0] == msg["request"]:
                        self.cancel_voice_tool()
                elif event == "ready":
                    d.update(phase="listening", route=msg["route"], error="")
                    if self.started is None:
                        self.started = time.monotonic()
                elif event == "reconnecting":
                    self.cancel_voice_tool()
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
                elif event == "context" and isinstance(msg.get("snapshot"), dict):
                    self.live_context = dict(msg["snapshot"])
                elif event == "trace" and isinstance(msg.get("span"), dict):
                    span = dict(msg["span"])
                    span.setdefault("at", now)
                    self.traces.append(span)
                elif event == "harness" and isinstance(msg.get("snapshot"), dict):
                    self.harness_state = {
                        **self._default_harness_state(),
                        **msg["snapshot"],
                    }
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
                self.cancel_voice_tool()
                self.child = None
                self.live_context = None
                self.harness_state = {**self.harness_state, "state": "idle"}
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
        if self.mcp["phase"] == "connecting":
            raise ValueError("请等 MCP 工具连接完成。")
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
        env = dict(
            os.environ,
            REALTIME_CONSOLE="1",
            RV_EVENT_PREFIX=self.prefix,
            RV_TOOL_SCHEMAS=json.dumps(
                [] if preview else self._thinker_schemas(), ensure_ascii=False
            ),
            RV_CONTEXT_CONFIG=json.dumps(
                self.context.config.to_dict(), ensure_ascii=False
            ),
            RV_DELEGATE_META=json.dumps(self._delegate_meta(), ensure_ascii=False),
        )
        mem_path = (
            self.memory_path
            or getattr(self.memory, "db_path", None)
            or getattr(self.memory, "_path", None)
        )
        if not preview and mem_path is not None and str(mem_path) != ":memory:":
            env["RV_MEMORY_PATH"] = str(mem_path)
        else:
            env.pop("RV_MEMORY_PATH", None)
        env.pop("BRAVE_SEARCH_API_KEY", None)
        env.pop("RV_DELEGATE_API_KEY", None)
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
            env=env,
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
            self.traces.clear()
            self.live_context = None
            self.harness_state = self._default_harness_state()
            self.state.update(turns=0, latency=None)
        threading.Thread(target=self.read, args=(child,), daemon=True).start()

    def stop(self):
        with self.lock:
            child = self.child
            if child is None or self.state["phase"] == "stopping":
                return
            self.cancel_voice_tool()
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

    def _child_ready(self):
        return self.child is not None and self.state["phase"] in (
            "listening",
            "hearing",
            "speaking",
            "reconnecting",
        )

    def _forward_context_config(self):
        if not self._child_ready():
            return False
        payload = json.dumps(self.context.config.to_dict(), ensure_ascii=False)
        try:
            self.send("/context-config " + payload)
            return True
        except (OSError, ValueError):
            return False

    def _forward_delegate_meta(self):
        if not self._child_ready():
            return False
        payload = json.dumps(
            {**self._delegate_meta(), "tools": self._thinker_schemas()},
            ensure_ascii=False,
        )
        try:
            self.send("/delegate-meta " + payload)
            return True
        except (OSError, ValueError):
            return False

    def _run_harness_eval(self, suite):
        try:
            import harness_eval

            report = harness_eval.run_suite(suite)
        except Exception as exc:
            detail = " ".join(str(exc).split())
            msg = f"评测执行失败（{type(exc).__name__}" + (
                f": {detail}" if detail else ""
            ) + "）"
            with self.lock:
                self.harness_eval = dict(
                    phase="error",
                    suite=suite,
                    text=msg[:240],
                    report=None,
                )
            return
        passed = int(report.get("passed", 0))
        total = int(report.get("total", 0))
        failed = int(report.get("failed", max(0, total - passed)))
        duration_ms = report.get("duration_ms", 0)
        ok = bool(report.get("ok"))
        summary = (
            f"通过 {passed}/{total} 项 · {duration_ms} ms"
            if ok
            else f"失败 {failed}/{total} 项 · {duration_ms} ms"
        )
        with self.lock:
            self.harness_eval = dict(
                phase="ready" if ok else "failed",
                suite=suite,
                text=summary,
                report=report,
            )

    def send(self, command):
        if not self._child_ready():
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
        if op == "delegate_models":
            return dict(models=self.fetch_delegate_models(data))
        with self.lock:
            if op in ("start", "preview"):
                self.start(data, op == "preview")
            elif op == "stop":
                self.stop()
            elif op == "route":
                pair = device_pair(data)
                self.send("/devices " + json.dumps(pair))
                self.cancel_voice_tool()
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
            elif op == "tool_run":
                return dict(id=self.manager.submit(data["name"], data["args"]))
            elif op == "tool_decide":
                self.manager.decide(data["id"], data["decision"])
            elif op == "tool_policy":
                self.configure_tool(data["name"], data["policy"])
            elif op == "tool_clear":
                self.manager.clear()
            elif op == "mcp_connect":
                if self.child or self.mcp["phase"] == "connecting":
                    raise ValueError("请在待机且未在连接时操作 MCP。")
                self.mcp = dict(phase="connecting", text="正在发现工具…")
                self.manager.schedule(self.connect_mcp)
            elif op == "clear":
                self.replies.clear()
            elif op == "context_update":
                allowed = (
                    "preset",
                    "custom_instructions",
                    "max_context_tokens",
                    "compact_threshold",
                    "max_tool_steps",
                    "trace_enabled",
                )
                updates = {}
                for key in allowed:
                    if key not in data or data[key] is None:
                        continue
                    val = data[key]
                    if key in ("max_context_tokens", "max_tool_steps"):
                        if type(val) is not int:
                            raise ValueError(f"参数 {key} 必须为整数。")
                    elif key == "compact_threshold":
                        if isinstance(val, bool) or not isinstance(val, (int, float)):
                            raise ValueError("自动压缩阈值必须为数值。")
                        val = float(val)
                        if not math.isfinite(val):
                            raise ValueError("自动压缩阈值无效。")
                    elif key == "trace_enabled":
                        if type(val) is not bool:
                            raise ValueError("Trace 开关必须为布尔值。")
                    elif key in ("preset", "custom_instructions"):
                        if not isinstance(val, str):
                            raise ValueError(f"参数 {key} 必须为文本。")
                    updates[key] = val
                if not updates:
                    raise ValueError("请提供需要更新的上下文配置。")
                self.context.update_config(**updates)
                self._forward_context_config()
            elif op == "memory_add":
                text = data.get("text")
                if not isinstance(text, str):
                    raise ValueError("记忆内容必须为文本。")
                memories = self.context.add_memory(text)
                self._forward_context_config()
                return dict(memories=memories)
            elif op == "memory_delete":
                index = data.get("index")
                if type(index) is not int:
                    raise ValueError("记忆索引无效。")
                memories = self.context.delete_memory(index)
                self._forward_context_config()
                return dict(memories=memories)
            elif op == "memory_clear":
                memories = self.context.clear_memories()
                self._forward_context_config()
                return dict(memories=memories)
            elif op == "context_compact":
                if self._child_ready():
                    self.send("/compact")
                    return dict(queued=True)
                try:
                    summary = self.context.compact(memory_store=self.memory)
                except Exception:
                    summary = self.context.compact()
                return dict(summary=summary)
            elif op == "context_reset":
                if self._child_ready():
                    self.send("/reset")
                    self.traces.clear()
                    return dict(queued=True)
                self.context.reset_session()
                self.traces.clear()
                self.live_context = None
                return {}
            elif op == "harness_run":
                suite = data.get("suite", "all")
                if suite not in HARNESS_SUITES:
                    raise ValueError("不支持的评测套件。")
                if self.harness_eval["phase"] == "running":
                    raise ValueError("Harness 评测正在运行中，请稍候。")
                self.harness_eval = dict(
                    phase="running",
                    suite=suite,
                    text=f"正在运行离线评测（{suite}）…",
                    report=self.harness_eval.get("report"),
                )
                threading.Thread(
                    target=self._run_harness_eval, args=(suite,), daemon=True
                ).start()
                return dict(suite=suite, phase="running")
            elif op == "delegate_update":
                allowed = (
                    "enabled",
                    "base_url",
                    "api_key",
                    "clear_api_key",
                    "model",
                    "protocol",
                    "timeout",
                    "max_tokens",
                    "temperature",
                    "system_prompt",
                    "enable_tools",
                    "max_agent_steps",
                    "routing_mode",
                    "filler_enabled",
                    "filler_text",
                )
                updates = {}
                for key in allowed:
                    if key not in data or data[key] is None:
                        continue
                    val = data[key]
                    if key in ("enabled", "clear_api_key", "enable_tools", "filler_enabled"):
                        if type(val) is not bool:
                            raise ValueError(f"参数 {key} 必须为布尔值。")
                    elif key in ("max_tokens", "max_agent_steps"):
                        if type(val) is not int:
                            raise ValueError(f"参数 {key} 必须为整数。")
                    elif key in ("timeout", "temperature"):
                        if isinstance(val, bool) or not isinstance(val, (int, float)):
                            raise ValueError(f"参数 {key} 必须为数值。")
                        val = float(val)
                        if not math.isfinite(val):
                            raise ValueError(f"参数 {key} 无效。")
                    elif key in (
                        "base_url",
                        "api_key",
                        "model",
                        "protocol",
                        "system_prompt",
                        "routing_mode",
                        "filler_text",
                    ):
                        if not isinstance(val, str):
                            raise ValueError(f"参数 {key} 必须为文本。")
                    updates[key] = val
                if not updates:
                    raise ValueError("请提供需要更新的深度推理配置。")
                self.delegate.update(**updates)
                self._register_delegate_tool()
                self._forward_delegate_meta()
                return dict(delegate=self.delegate.public())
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
            content = (HERE / "web" / file).read_bytes()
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


def server(
    port, *, policy_path=None, context_path=None, delegate_path=None, memory_path=None
):
    s = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    s.authority = f"127.0.0.1:{s.server_port}"
    s.origin = "http://" + s.authority
    s.token = secrets.token_hex(32)
    s.studio = Studio(
        policy_path=policy_path,
        context_path=context_path,
        delegate_path=delegate_path,
        memory_path=memory_path,
    )
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument(
        "--check-tools",
        action="store_true",
        help="用固定查询检查联网工具，只读检查 Mac 应用与音量",
    )
    ap.add_argument(
        "--harness",
        action="store_true",
        help="运行离线 Voice Agent Harness 评测套件并退出",
    )
    args = ap.parse_args()
    if args.check_tools:
        from tools.builtin import check_tools

        raise SystemExit(0 if asyncio.run(check_tools()) else 1)
    if args.harness:
        import harness_eval

        report = harness_eval.run_suite("all")
        for row in report.get("results", []):
            mark = "PASS" if row.get("ok") else "FAIL"
            line = (
                f"[{mark}] {row.get('category', '')}/{row.get('id', '')} "
                f"({row.get('duration_ms', 0)} ms)"
            )
            if row.get("error"):
                line += f" — {row['error']}"
            print(line, flush=True)
        print(
            f"Harness ({report.get('suite', 'all')}): "
            f"{report.get('passed', 0)}/{report.get('total', 0)} passed "
            f"in {report.get('duration_ms', 0)} ms",
            flush=True,
        )
        raise SystemExit(0 if report.get("ok") else 1)
    policies = HERE / "tool_policies.local.json"
    context_profile = HERE / DEFAULT_PROFILE_NAME
    delegate_profile = HERE / DEFAULT_DELEGATE_NAME
    memory_db = HERE / DEFAULT_MEMORY_DB_NAME
    try:
        s = server(
            args.port,
            policy_path=policies,
            context_path=context_profile,
            delegate_path=delegate_profile,
            memory_path=memory_db,
        )
    except OSError:
        s = server(
            0,
            policy_path=policies,
            context_path=context_profile,
            delegate_path=delegate_profile,
            memory_path=memory_db,
        )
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
        s.studio.close()
        if child := s.studio.child:
            child.wait(timeout=10)


if __name__ == "__main__":
    main()
