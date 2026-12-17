"""S2 voice selection, context controls, and typed commands on the MLX owner thread."""

from collections import OrderedDict
from contextlib import closing
import inspect
import json
import os
from pathlib import Path
import select
import sys
import wave

import numpy as np

import audio.voice_library as library
from audio.runtime import PhraseCache, as_pcm

_CONTEXT_CONFIG_FIELDS = frozenset(
    {
        "preset",
        "custom_instructions",
        "memories",
        "max_context_tokens",
        "compact_threshold",
        "warn_threshold",
        "max_recent_turns",
        "max_tool_steps",
        "trace_enabled",
    }
)
_REBUILD_TRIGGER_FIELDS = frozenset({"preset", "custom_instructions", "memories"})


def console_event(kind, **fields):
    if os.environ.get("REALTIME_CONSOLE") == "1":
        print(
            os.environ.get("RV_EVENT_PREFIX", "@@rv ")
            + json.dumps(dict(event=kind, **fields), ensure_ascii=False),
            flush=True,
        )


def encode(tts, path, text):
    from mlx_audio.utils import load_audio
    import mlx.core as mx

    clip = load_audio(str(path), sample_rate=tts.sample_rate)
    prompt = tts.prepare_reference_prompt(clip, text)
    mx.eval(*prompt[1])
    return prompt


DEFAULT_PREVIEW_TEXT = "你好，很高兴认识你。这是我的声音，听起来怎么样？"


def _tts_accepts_instruct(fn) -> bool:
    if not callable(fn):
        return False
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return False
    params = sig.parameters
    return "instruct" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _preview_context(args):
    from agent.context import (
        ContextConfig,
        ContextManager,
        DEFAULT_PROFILE_NAME,
        PRESETS,
    )

    env_raw = os.environ.get("RV_CONTEXT_CONFIG", "").strip()
    cfg = None
    if env_raw:
        try:
            cfg = ContextConfig.from_dict(json.loads(env_raw))
        except (ValueError, TypeError):
            cfg = None
    if cfg is None:
        cfg = ContextConfig.load(Path(__file__).resolve().parent.parent / DEFAULT_PROFILE_NAME)
    preset_override = getattr(args, "preset", None)
    if isinstance(preset_override, str) and preset_override in PRESETS:
        overrides = cfg.to_dict()
        overrides["preset"] = preset_override
        cfg = ContextConfig.from_dict(overrides)
    ctx = ContextManager(cfg)
    preview_getter = getattr(ctx, "preview_text", None)
    text = (
        preview_getter()
        if callable(preview_getter)
        else PRESETS.get(cfg.preset, {}).get("preview_text", DEFAULT_PREVIEW_TEXT)
    )
    if not isinstance(text, str) or not text.strip():
        text = DEFAULT_PREVIEW_TEXT
    inst_getter = getattr(ctx, "tts_instruct", None)
    inst = (
        inst_getter()
        if callable(inst_getter)
        else PRESETS.get(cfg.preset, {}).get("tts_instruct", "")
    )
    inst = inst.strip() if isinstance(inst, str) else ""
    return text.strip(), inst


def preview(tts, args):
    import sounddevice as sd

    prompt = encode(tts, args.ref_audio, args.ref_text) if args.ref_audio else None
    text, tts_instruct = _preview_context(args)
    gen_kw = dict(
        text=text,
        reference_prompt=prompt,
        stream=True,
        streaming_interval=0.1,
        verbose=False,
    )
    if tts_instruct and _tts_accepts_instruct(tts.generate):
        gen_kw["instruct"] = tts_instruct
    blocks = tts.generate(**gen_kw)
    with closing(blocks):
        chunks = [as_pcm(b.audio) for b in blocks]
    if not chunks or not any(chunk.size for chunk in chunks):
        raise library.VoiceError("试听没有生成有效音频。")
    pcm = np.concatenate(chunks)
    if not np.isfinite(pcm).all() or np.max(np.abs(pcm)) < 1e-5:
        raise library.VoiceError("试听音频无效。")
    sd.play(
        pcm.clip(-1, 1),
        samplerate=tts.sample_rate,
        device=args.output_device,
        blocking=True,
    )


class VoiceControls:
    def __init__(self, name):
        self.name = name
        self.pending = None
        self.pending_compact = False
        self.pending_reset = False
        self.pending_rebuild = False
        self.prompts = OrderedDict()
        self.candidate = self.last = None
        self.console = os.environ.get("REALTIME_CONSOLE") == "1"
        self.terminal = (
            sys.stdin if sys.stdin and (self.console or sys.stdin.isatty()) else None
        )
        self.devices = None
        self.command_buffer = b""

    def capture(self, text, stream):
        # Only the assistant's output. Drafts are not exposed until playback drains.
        frames = []
        count = 0
        with closing(stream):
            for item in stream:
                pcm = as_pcm(item.audio)
                count += pcm.size
                if count <= library.MAX_SECONDS * library.RATE:
                    frames.append(pcm.copy())
                else:
                    frames.clear()
                if item.is_final_chunk:
                    self.candidate = (text, frames) if frames and count else None
                yield item

    def finish(self, completed):
        if completed:
            self.last = self.candidate
        self.candidate = None

    def save(self, name):
        if not self.last:
            raise library.VoiceError("还没有可保存的完整短句，请等助手说完后重试。")
        text, frames = self.last
        pcm = np.concatenate(frames)
        with library.create(name, text) as path:
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, library.RATE, 0, "NONE", "NONE"))
                wav.writeframes(
                    (pcm.clip(-1, 1) * 32767).round().astype("<i2").tobytes()
                )

    def switch(self, session, name):
        prompt = None
        path = text = None
        if name != library.OFF:
            path, text = library.profile(name)
            stat = path.stat()
            key = (name, stat.st_ino, stat.st_mtime_ns, stat.st_size, text)
            if key not in self.prompts:
                library.validate(path)
                self.prompts[key] = encode(session.tts, path, text)
                if len(self.prompts) > 4:
                    self.prompts.popitem(last=False)
            self.prompts.move_to_end(key)
            prompt = self.prompts[key]
        # Commit only after successful encoding and durable selection.
        library.remember(name)
        session.reference = prompt
        if hasattr(session, "_voice_cache_args"):
            session._voice_cache_args = (path, text)
        maker = getattr(session, "make_phrase_cache", None)
        session.phrases_lru = maker(path, text) if maker is not None else PhraseCache()
        self.name = name
        if hasattr(session, "_voice_name"):
            session._voice_name = name
        console_event("switched", name=name)
        print(f"已切换音色 · {name}，下次启动沿用。")

    @staticmethod
    def _is_idle(session):
        return (
            getattr(session, "reply", None) is None
            and not getattr(session, "listening", False)
            and not getattr(session, "playing", False)
        )

    def _emit_context(self, session):
        if hasattr(session, "context_snapshot"):
            snap = session.context_snapshot()
        elif getattr(session, "context", None) is not None:
            snap = session.context.snapshot(voice=self.name or "")
        else:
            return None
        console_event("context", snapshot=snap)
        return snap

    @staticmethod
    def _emit_harness(session):
        harness = getattr(session, "harness", None)
        if harness is None:
            return None
        snap = harness.snapshot()
        console_event("harness", snapshot=snap)
        return snap

    def _apply_pending_context(self, session):
        if not self._is_idle(session):
            return
        if self.pending_reset:
            self.pending_reset = self.pending_compact = self.pending_rebuild = False
            try:
                if hasattr(session, "reset_context"):
                    session.reset_context()
                elif getattr(session, "context", None) is not None:
                    session.context.reset_session()
                    self._emit_context(session)
                console_event("notice", text="已重置会话上下文。")
                print("已重置会话上下文（保留人设与长期记忆）。")
            except (OSError, ValueError, RuntimeError) as exc:
                console_event("notice", text=f"重置上下文失败 · {exc}")
                print(f"重置上下文失败 · {exc}")
            return
        if self.pending_compact:
            self.pending_compact = self.pending_rebuild = False
            try:
                if hasattr(session, "compact_context"):
                    session.compact_context(force=True)
                elif getattr(session, "context", None) is not None:
                    session.context.compact()
                    self._emit_context(session)
                console_event("notice", text="已完成上下文压缩。")
                print("已完成上下文压缩。")
            except (OSError, ValueError, RuntimeError) as exc:
                console_event("notice", text=f"上下文压缩失败 · {exc}")
                print(f"上下文压缩失败 · {exc}")
            return
        if self.pending_rebuild:
            self.pending_rebuild = False
            try:
                if hasattr(session, "rebuild_input"):
                    session.rebuild_input()
                else:
                    self._emit_context(session)
            except (OSError, ValueError, RuntimeError) as exc:
                console_event("notice", text=f"更新上下文失败 · {exc}")
                print(f"更新上下文失败 · {exc}")

    def command(self, session, line):
        parts = line.strip().split(maxsplit=1)
        if not parts:
            return
        cmd = parts[0]
        if parts == ["/voices"] or parts == ["/voice"]:
            print(f"当前音色 · {self.name or '临时参考'}")
            library.listing()
        elif len(parts) == 2 and cmd == "/save-voice":
            if session.playing:
                console_event("notice", text="请等当前回复播放完毕后再保存。")
                print("请等当前回复播放完毕后再保存。")
                return
            self.save(parts[1])
            console_event("saved", name=parts[1])
        elif len(parts) == 2 and self.console and cmd == "/tool-result":
            from agent.voice_tools import ToolReply

            if isinstance(session.reply, ToolReply):
                data = json.loads(parts[1])
                session.reply.receive(data["request"], data["result"])
        elif len(parts) == 2 and self.console and cmd == "/devices":
            self.devices = json.loads(parts[1])
        elif len(parts) == 2 and cmd == "/voice":
            self.pending = parts[1]
            if session.reply is not None or session.listening:
                print("当前轮结束后切换音色。")
        elif cmd == "/context":
            ctx = getattr(session, "context", None)
            if ctx is None:
                print("当前会话未启用上下文管理。")
                return
            snap = self._emit_context(session)
            pct = snap["usage_ratio"] * 100.0
            print(
                f"上下文 · 预设 {snap['preset']} · "
                f"{snap['context_tokens']}/{snap['max_context_tokens']} tokens ({pct:.1f}%) · "
                f"压缩 {snap['compactions']} 次 · 记忆 {len(snap['memories'])} 条 · "
                f"前缀缓存 {snap['prefix_cache_status']}"
            )
        elif cmd == "/compact":
            if getattr(session, "context", None) is None:
                print("当前会话未启用上下文管理。")
                return
            self.pending_compact = True
            if self._is_idle(session):
                self._apply_pending_context(session)
            else:
                print("当前轮结束后压缩上下文。")
        elif cmd == "/reset":
            if getattr(session, "context", None) is None:
                print("当前会话未启用上下文管理。")
                return
            self.pending_reset = True
            if self._is_idle(session):
                self._apply_pending_context(session)
            else:
                print("当前轮结束后重置会话上下文。")
        elif cmd == "/preset":
            ctx = getattr(session, "context", None)
            if ctx is None:
                print("当前会话未启用上下文管理。")
                return
            if len(parts) == 1:
                snap = self._emit_context(session)
                names = "、".join(p["id"] for p in snap.get("presets", []))
                print(f"当前预设 · {snap['preset']} · 可选：{names}")
                return
            name = parts[1].strip()
            ctx.update_config(preset=name)
            self.pending_rebuild = True
            if self._is_idle(session):
                self._apply_pending_context(session)
            else:
                self._emit_context(session)
                print(f"当前轮结束后应用预设 · {name}")
            console_event("notice", text=f"已切换人设预设 · {name}")
            print(f"已切换人设预设 · {name}")
        elif cmd == "/prompt":
            ctx = getattr(session, "context", None)
            if ctx is None:
                print("当前会话未启用上下文管理。")
                return
            if len(parts) == 1:
                cur = ctx.config.custom_instructions
                print(f"当前自定义提示词 · {cur or '（未设置）'}")
                return
            text = parts[1].strip()
            if text == "--clear":
                text = ""
            ctx.update_config(custom_instructions=text)
            self.pending_rebuild = True
            if self._is_idle(session):
                self._apply_pending_context(session)
            else:
                self._emit_context(session)
                print("当前轮结束后更新自定义提示词。")
            console_event("notice", text="已更新自定义提示词。")
            print("已更新自定义提示词。")
        elif cmd == "/memory":
            ctx = getattr(session, "context", None)
            if ctx is None:
                print("当前会话未启用上下文管理。")
                return
            if len(parts) == 1:
                if not ctx.config.memories:
                    print("当前没有长期记忆。")
                else:
                    for idx, item in enumerate(ctx.config.memories):
                        print(f"[{idx}] {item}")
                self._emit_context(session)
                return
            sub = parts[1].strip().split(maxsplit=1)
            action = sub[0].lower()
            if action == "add" and len(sub) == 2:
                ctx.add_memory(sub[1])
                self.pending_rebuild = True
                if self._is_idle(session):
                    self._apply_pending_context(session)
                else:
                    self._emit_context(session)
                console_event("notice", text="已添加长期记忆。")
                print(f"已添加长期记忆（共 {len(ctx.config.memories)} 条）。")
            elif action in ("del", "delete", "rm") and len(sub) == 2:
                idx = int(sub[1].strip())
                ctx.delete_memory(idx)
                self.pending_rebuild = True
                if self._is_idle(session):
                    self._apply_pending_context(session)
                else:
                    self._emit_context(session)
                console_event("notice", text="已删除长期记忆。")
                print(f"已删除第 {idx} 条长期记忆。")
            elif action == "clear":
                ctx.clear_memories()
                self.pending_rebuild = True
                if self._is_idle(session):
                    self._apply_pending_context(session)
                else:
                    self._emit_context(session)
                console_event("notice", text="已清空长期记忆。")
                print("已清空长期记忆。")
            else:
                print("用法 · /memory · /memory add 内容 · /memory del 序号 · /memory clear")
        elif len(parts) == 2 and cmd == "/delegate-meta":
            updater = getattr(session, "update_delegate_meta", None)
            if callable(updater):
                data = json.loads(parts[1])
                if not isinstance(data, dict):
                    raise ValueError("delegate-meta payload must be a JSON object")
                if updater(data):
                    self.pending_rebuild = True
                    if self._is_idle(session):
                        self._apply_pending_context(session)
                    else:
                        self._emit_context(session)
        elif len(parts) == 2 and cmd == "/context-config":
            ctx = getattr(session, "context", None)
            if ctx is None:
                return
            data = json.loads(parts[1])
            if not isinstance(data, dict):
                raise ValueError("context-config payload must be a JSON object")
            before = ctx.config.to_dict()
            filtered = {k: v for k, v in data.items() if k in _CONTEXT_CONFIG_FIELDS}
            if filtered:
                ctx.update_config(**filtered)
            after = ctx.config.to_dict()
            needs_rebuild = any(
                before.get(k) != after.get(k) for k in _REBUILD_TRIGGER_FIELDS
            )
            if needs_rebuild:
                self.pending_rebuild = True
                if self._is_idle(session):
                    self._apply_pending_context(session)
                else:
                    self._emit_context(session)
            else:
                self._emit_context(session)
        elif cmd == "/harness-status":
            ctx_snap = self._emit_context(session)
            h_snap = self._emit_harness(session)
            if not self.console and h_snap is not None:
                print(
                    f"Harness · 状态 {h_snap['state']} · 轮次 {h_snap['turns']} · "
                    f"工具 {h_snap['tool_calls_total']} · 打断 {h_snap['interruptions']} · "
                    f"压缩 {h_snap['compactions']} · 错误 {h_snap['errors']}"
                )
            elif not self.console and ctx_snap is not None:
                print(f"上下文 · {ctx_snap['context_tokens']}/{ctx_snap['max_context_tokens']} tokens")
        else:
            print(
                "可用命令 · /voices、/voice 名称、/voice off、/save-voice 名称、"
                "/context、/compact、/reset、/preset、/prompt、/memory、/harness-status"
            )

    def poll(self, session):
        if self.terminal is not None:
            try:
                if self.console:
                    # TextIOWrapper can read ahead and hide queued commands from select.
                    while (
                        b"\n" not in self.command_buffer
                        and len(self.command_buffer) < 512 * 1024
                        and select.select([self.terminal], [], [], 0)[0]
                    ):
                        chunk = os.read(self.terminal.fileno(), 16384)
                        if not chunk:
                            raise KeyboardInterrupt
                        self.command_buffer += chunk
                    if b"\n" in self.command_buffer:
                        line, self.command_buffer = self.command_buffer.split(b"\n", 1)
                        self.command(session, line.decode("utf-8"))
                elif select.select([self.terminal], [], [], 0)[0]:
                    line = self.terminal.readline()
                    if not line:
                        self.terminal = None
                    else:
                        self.command(session, line)
            except (OSError, ValueError) as exc:
                console_event("notice", text=str(exc))
                print(f"命令未完成 · {exc}")
        if self.pending is not None and session.reply is None and not session.listening:
            name, self.pending = self.pending, None
            try:
                self.switch(session, name)
            except (OSError, ValueError, RuntimeError) as exc:
                console_event("notice", text=f"切换失败，已保留当前音色 · {exc}")
                print(f"音色切换失败，保留当前声音 · {exc}")
        if self.pending_reset or self.pending_compact or self.pending_rebuild:
            self._apply_pending_context(session)
