"""S2 voice selection and typed commands, called on the MLX owner thread."""

from collections import OrderedDict
from contextlib import closing
import json
import os
import select
import sys
import wave

import numpy as np

import voice_library as library
from runtime import PhraseCache, as_pcm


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


def preview(tts, args):
    import sounddevice as sd

    prompt = encode(tts, args.ref_audio, args.ref_text) if args.ref_audio else None
    blocks = tts.generate(
        text="你好，很高兴认识你。这是我的声音，听起来怎么样？",
        reference_prompt=prompt,
        stream=True,
        streaming_interval=0.1,
        verbose=False,
    )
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
        maker = getattr(session, "make_phrase_cache", None)
        session.phrases_lru = maker(path, text) if maker is not None else PhraseCache()
        self.name = name
        console_event("switched", name=name)
        print(f"已切换音色 · {name}，下次启动沿用。")

    def command(self, session, line):
        parts = line.strip().split(maxsplit=1)
        if not parts:
            return
        if parts == ["/voices"] or parts == ["/voice"]:
            print(f"当前音色 · {self.name or '临时参考'}")
            library.listing()
        elif len(parts) == 2 and parts[0] == "/save-voice":
            if session.playing:
                console_event("notice", text="请等当前回复播放完毕后再保存。")
                print("请等当前回复播放完毕后再保存。")
                return
            self.save(parts[1])
            console_event("saved", name=parts[1])
        elif len(parts) == 2 and self.console and parts[0] == "/devices":
            self.devices = json.loads(parts[1])
        elif len(parts) == 2 and parts[0] == "/voice":
            self.pending = parts[1]
            if session.reply is not None or session.listening:
                print("当前轮结束后切换音色。")
        else:
            print("可用命令 · /voices、/voice 名称、/voice off、/save-voice 名称")

    def poll(self, session):
        if self.terminal is not None:
            try:
                if self.console:
                    # TextIOWrapper can read ahead and hide queued commands from select.
                    if select.select([self.terminal], [], [], 0)[0]:
                        chunk = os.read(self.terminal.fileno(), 4096)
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
                print(f"音色命令未完成 · {exc}")
        if self.pending is not None and session.reply is None and not session.listening:
            name, self.pending = self.pending, None
            try:
                self.switch(session, name)
            except (OSError, ValueError, RuntimeError) as exc:
                console_event("notice", text=f"切换失败，已保留当前音色 · {exc}")
                print(f"音色切换失败，保留当前声音 · {exc}")
