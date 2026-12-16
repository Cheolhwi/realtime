"""Fish Realtime1-Mini local voice loop. Model calls stay on one MLX owner thread."""

from __future__ import annotations
import gc
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import voice_library

from assets import ROOT, GIB, read_json, write_json, stamp
from bootstrap import args_for

CACHE = ROOT.parent / "cache"
PROMPT = (
    "你是一个实时语音助手。默认使用普通话，用户使用英语时可以用英语回答。"
    "先直接回答问题，第一句尽量简短。用自然口语，数字写成读音，不用 Markdown。"
)


def check():
    try:
        import mlx.core as mx
    except ImportError as e:
        raise RuntimeError(
            "MLX 无法初始化，请在本机 arm64 终端检查 Metal 设备。"
        ) from e

    if not mx.metal.is_available():
        raise RuntimeError("未检测到可用的 Metal，请从 Mac 的本地终端启动。")
    from importlib import import_module

    for name in (
        "sounddevice",
        "mlx_audio.stt.models.fish_omni",
        "mlx_audio.vad.models.fish_atd",
        "mlx_audio.tts.models.fish_qwen3_omni",
    ):
        import_module(name)
    adapter = import_module("mlx_audio.sts.fish_realtime")
    if not all(hasattr(adapter, k) for k in ("FishSession", "load_components")):
        raise RuntimeError("当前 MLX-Audio 缺少 Fish 语音适配器。")

    mx.eval(mx.ones(32).sum())
    print(f"Metal 就绪 · MLX {version('mlx')} · MLX-Audio {version('mlx-audio')}")


def key_for(src):
    identity = (
        read_json(src.parent / "ready.json")["revisions"]["thinker"],
        version("mlx-audio"),
        version("mlx"),
        version("mlx-lm"),
        "affine:4:g64:v1",
    )
    return hashlib.sha256(repr(identity).encode()).hexdigest()


def usable(path, key):
    try:
        receipt = read_json(path / "complete.json")
        if not receipt or receipt["key"] != key or not receipt["files"]:
            return False
        return all(
            Path(f).name == f and stamp(path / f) == v
            for f, v in receipt["files"].items()
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def save_packed(model, src, target, key):
    from mlx_audio.lm.convert import save_model, save_config

    if target.exists() or shutil.disk_usage(CACHE).free < 40 * GIB:
        print("跳过 SSD 副本，保留系统空余空间或已有缓存。")
        return
    print("正在分片保存 4 位权重，后续可省去重复量化。")
    # A single committed generation. Temporary partial shards cannot be opened as a model.
    with tempfile.TemporaryDirectory(dir=CACHE, prefix=".building-") as tmp:
        path = Path(tmp) / "packed"
        path.mkdir()
        for f in src.iterdir():
            if (
                f.is_file()
                and (
                    f.name in ("LICENSE", "NOTICE", "README.md")
                    or f.suffix in (".jinja", ".model", ".txt", ".json")
                )
                and f.name not in ("model.safetensors.index.json", "config.json")
            ):
                shutil.copyfile(f, path / f.name)
        config = read_json(src / "config.json")
        config["quantization"] = {"bits": 4, "group_size": 64, "mode": "affine"}
        for name, layer in model.named_modules():
            if hasattr(layer, "scales") and hasattr(layer, "bits"):
                if layer.bits != 4 or layer.group_size != 64:
                    config["quantization"][name] = {
                        "bits": layer.bits,
                        "group_size": layer.group_size,
                        "mode": getattr(layer, "mode", "affine"),
                    }
        save_model(path, model)
        save_config(config, path / "config.json")
        receipt = dict(key=key, files={f.name: stamp(f) for f in path.iterdir()})
        write_json(path / "complete.json", receipt)
        path.rename(target)


def compact_model(src):
    info = read_json(src.parent / "revisions.json").get("thinker", {})
    if not info.get("local_conversion"):
        return False
    q = read_json(src / "config.json").get("quantization", {})
    if (
        info["local_conversion"] != "mlx-affine-4-g64"
        or q.get("bits") != 4
        or q.get("group_size") != 64
    ):
        raise RuntimeError("量化格式校验失败")
    return True


def _load_thinker(src, args, key):
    from mlx_audio import stt
    import mlx.core as mx

    path = CACHE / "thinker-q4"
    thinker = None
    if compact_model(src):
        print("正在直接加载已量化的本地 Thinker…")
        thinker = stt.load(str(src), strict=True)
    elif (
        not args.no_ssd and usable(path, key) and not (CACHE / ("skip-" + key)).exists()
    ):
        print("命中本地量化缓存，严格加载 Thinker…")
        try:
            thinker = stt.load(str(path), strict=True)
        except (
            ValueError,
            KeyError,
            TypeError,
            OSError,
            RuntimeError,
            AttributeError,
        ) as exc:
            print(f"缓存加载失败，改用原始权重。{exc}")
            (CACHE / ("skip-" + key)).touch()
    if thinker is None:
        from mlx import nn
        from mlx_audio.convert import build_quant_predicate

        gc.collect()
        mx.clear_cache()
        print("开始逐层量化 Thinker 4 位…")
        thinker = stt.load(str(src), strict=True, lazy=True)
        nn.quantize(
            thinker,
            group_size=64,
            bits=4,
            class_predicate=build_quant_predicate(thinker),
        )
        for layer in thinker.language_model.model.layers:
            mx.eval(layer.parameters())
            mx.clear_cache()
        mx.eval(thinker.parameters())
        mx.clear_cache()
        if not args.no_ssd:
            try:
                CACHE.mkdir(mode=0o700, exist_ok=True)
                save_packed(thinker, src, path, key)
            except Exception as exc:
                print(f"未保存可选量化缓存，已加载的模型仍可使用。{exc}")
    return thinker


def load_all(args):
    import mlx.core as mx
    import atd_engine
    import s2_engine
    import thinker_engine

    wired = mx.device_info().get("max_recommended_working_set_size", 0)
    if wired:
        mx.set_wired_limit(wired)
    mx.set_cache_limit(2 * GIB)
    src, atd_dir, s2_dir = (ROOT / k for k in ("thinker", "atd", "s2"))
    revs = read_json(ROOT / "ready.json").get("revisions", {})
    key = key_for(src)
    cache_dir = None if args.no_ssd else CACHE
    if cache_dir is not None:
        cache_dir.mkdir(mode=0o700, exist_ok=True)

    started = time.monotonic()
    thinker = thinker_engine.optimize_thinker(
        _load_thinker(src, args, key),
        audio_encoder_bits=4,
        mtp_cache_dir=cache_dir,
    )
    atd = atd_engine.load_and_optimize_atd(
        atd_dir,
        cache_dir=cache_dir,
        use_ssd=not args.no_ssd,
        revision=revs.get("atd", ""),
    )
    s2 = s2_engine.load_s2_optimized(
        s2_dir,
        cache_dir=cache_dir,
        slow_bits=4,
        fast_bits=4,
    )
    mx.synchronize()
    mx.clear_cache()
    print(
        f"加载耗时 {time.monotonic() - started:.1f} 秒，MLX 活跃内存 {mx.get_active_memory() / GIB:.1f} GiB"
    )
    return (thinker, atd, s2)


def session_for(models, out, args):
    from mlx_audio.sts.fish_realtime import FishSession
    from runtime import PhraseCache, as_pcm, first_phrase
    import mlx.core as mx
    import numpy as np

    class LocalSession(FishSession):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.controls = None
            self.last_atd_sec = None
            raw_step = self.atd.step

            def timed_step(*step_args, **step_kwargs):
                t0 = time.monotonic()
                res = raw_step(*step_args, **step_kwargs)
                self.last_atd_sec = time.monotonic() - t0
                return res

            self.atd.step = timed_step

        def _synthesize(self, text):
            if getattr(self, "phrases_lru", None) is None:
                return super()._synthesize(text)
            stream = self.phrases_lru.play(text, super()._synthesize)
            if self.controls is None:
                return stream
            return self.controls.capture(text, stream)

        def _stop(self, interrupted=False):
            completed = self.playing and not interrupted
            if completed and self.controls is not None and self.controls.console:
                from voice_controls import console_event
                console_event("reply", text="".join(t for _, t in self.phrases).strip())
            super()._stop(interrupted=interrupted)
            if self.controls is not None:
                self.controls.finish(completed)

        def warmup(self):
            import atd_engine

            atd_engine.warm_preroll(self.atd.model)
            detector = self.atd.model.create_streaming_session()
            detector.step(np.zeros(detector.samples_needed, np.float32))
            session = self.input.model.create_streaming_session(enable_thinking=False)
            session.feed(np.zeros(16320, np.float32))
            reply = session.draft()
            reply.step(max_decode_tokens=2)
            reply.cancel()
            stream = self._synthesize("你好。")
            try:
                mx.eval(next(stream).audio)
            finally:
                stream.close()
            codec = getattr(getattr(self, "tts", None), "codec", None)
            if codec is not None and hasattr(codec, "streaming_step"):
                n_cb = (
                    getattr(getattr(self.tts, "_s2_engine", None), "num_codebooks", None)
                    or getattr(getattr(self.tts, "model", None), "num_codebooks", 10)
                )
                for t_len in (2, 4):
                    codec.reset_streaming_state()
                    mx.eval(
                        codec.streaming_step(mx.zeros((1, n_cb, t_len), dtype=mx.int32))
                    )
                codec.reset_streaming_state()
            detector.step(np.zeros(detector.samples_needed, np.float32))
            if self.seed is not None:
                mx.random.seed(self.seed)

        def advance(self):
            if self.reply is None:
                if (
                    not self.listening
                    and not self.playing
                    and hasattr(self.input, "prefill_pending")
                ):
                    return bool(self.input.prefill_pending())
                return False
            if self.speech is not None and self.output.buffered:
                cap = 512 if self.playing else 192
                if not self.reply.done and len(self.text) < cap:
                    self.text += "".join(self.reply.step(max_decode_tokens=2))
                    return True
                return False
            if not self.output.sealed and self.speech is None and not self.phrases:
                phrase = first_phrase(self.text, self.reply.done)
                if phrase:
                    self.text = self.text[len(phrase) :]
                    if phrase.strip():
                        self.current_phrase = phrase
                        self.speech = self._synthesize(phrase.strip())
                    return True
                if self.reply.done:
                    self.output.seal()
                    return True
                self.text += "".join(self.reply.step(max_decode_tokens=2))
                return True
            return super().advance()

    ref_audio = args.ref_audio
    if isinstance(ref_audio, str):
        from mlx_audio.utils import load_audio

        ref_audio = load_audio(ref_audio, sample_rate=models[2].sample_rate)

    session = LocalSession(
        *models,
        out,
        system_prompt=PROMPT,
        ref_audio=ref_audio,
        ref_text=args.ref_text,
        eager=not args.no_eager,
        max_tokens=192,
        temperature=0.0,
    )
    print("预热 ATD、Thinker、S2 Pro…")
    session.warmup()
    session.controls = None

    def _make_phrase_cache(voice_audio=None, voice_text=None):
        if args.no_ssd:
            return PhraseCache()
        s2_key = getattr(models[2], "_s2_cache_key", None)
        if s2_key is None:
            import s2_engine

            s2_key = s2_engine.s2_cache_key(ROOT / "s2", slow_bits=4, fast_bits=4)
        if voice_audio is None:
            ref_voice_key = "default"
        else:
            if isinstance(voice_audio, (str, Path)):
                from mlx_audio.utils import load_audio

                voice_audio = load_audio(str(voice_audio), sample_rate=models[2].sample_rate)
            ref_voice_key = hashlib.sha256(
                as_pcm(voice_audio).tobytes() + b"\0" + (voice_text or "").encode("utf-8")
            ).hexdigest()
        phrase_ns = hashlib.sha256(
            json.dumps(
                [s2_key, ref_voice_key, models[2].sample_rate, "f32v1"],
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        return PhraseCache(
            directory=CACHE / "phrases",
            disk_budget=64 * 1024**2,
            namespace=phrase_ns,
        )

    session.make_phrase_cache = _make_phrase_cache
    session.phrases_lru = _make_phrase_cache(ref_audio, args.ref_text)
    if not args.no_ssd:
        try:
            from prefix import prime

            result = prime(session.input, CACHE / "prefix", key_for(ROOT / "thinker"))
            print("系统提示缓存", result)
        except Exception as exc:
            print("跳过系统提示缓存，使用原生预填充。", exc)
    return session


def native(args):
    opts = [
        sys.executable,
        "-m",
        "mlx_audio.sts.live",
        "--model",
        str(ROOT / "thinker"),
        *([] if compact_model(ROOT / "thinker") else ["--thinker-bits", "4"]),
        "--vad-model",
        str(ROOT / "atd"),
        "--tts-model",
        str(ROOT / "s2"),
        "--system-prompt",
        PROMPT,
        "--playback-buffer",
        str(args.buffer),
    ]
    if args.no_eager:
        opts += ["--no-eager"]
    for k in ("ref_audio", "ref_text", "input_device", "output_device"):
        if getattr(args, k) is not None:
            opts += ["--" + k.replace("_", "-"), str(getattr(args, k))]
    os.execv(sys.executable, opts)


def test_question(session):
    """Use macOS speech, falling back to an in-memory independent S2 prompt."""
    import numpy as np
    import wave
    from runtime import IN_RATE, OUT_RATE, as_pcm

    try:
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "question.aiff"
            wav = Path(tmp) / "question.wav"
            subprocess.run(
                ["/usr/bin/say", "-o", str(clip), "What is two plus two?"],
                check=True,
                timeout=20,
            )
            subprocess.run(
                [
                    "/usr/bin/afconvert",
                    "-f",
                    "WAVE",
                    "-d",
                    "LEI16@16000",
                    "-c",
                    "1",
                    str(clip),
                    str(wav),
                ],
                check=True,
                timeout=15,
            )
            with wave.open(str(wav)) as f:
                if (f.getsampwidth(), f.getnchannels(), f.getframerate()) == (
                    2,
                    1,
                    IN_RATE,
                ):
                    data = (
                        np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(
                            np.float32
                        )
                        / 32768
                    )
                    if data.size and np.max(abs(data)) > 1e-5:
                        return data
    except (OSError, EOFError, wave.Error, subprocess.SubprocessError) as exc:
        print(f"系统测试语音不可用。{exc}")
    from scipy.signal import resample_poly

    print("系统测试语音为空或不可用，改用本地 S2 Pro 合成提问。")
    parts = [
        as_pcm(item.audio)
        for item in session.tts.generate(
            text="请告诉我，二加二等于几？", stream=False, verbose=False
        )
    ]
    if not parts:
        raise RuntimeError("S2 Pro 没有生成测试语音")
    data = resample_poly(np.concatenate(parts), IN_RATE, OUT_RATE).astype(np.float32)
    if not data.size or not np.isfinite(data).all() or np.max(abs(data)) < 1e-5:
        raise RuntimeError("S2 Pro 生成的测试语音无效")
    return data


def smoke(session, out, policy, *, samples=None, timeout=45):
    """Exercise real endpoints and capture output in RAM only, without opening any device."""
    import numpy as np
    from runtime import IN_RATE, OUT_RATE

    pcm = test_question(session) if samples is None else samples
    pcm = np.pad(pcm, (IN_RATE, IN_RATE * 8))
    dest = np.empty(OUT_RATE // 100, np.float32)
    peak = 0
    count = 0
    i = 0
    start = time.monotonic()
    tick = 0
    while time.monotonic() - start < timeout:
        elapsed = time.monotonic() - start
        n = session.atd.samples_needed
        if i + n <= pcm.size and (i + n) / IN_RATE <= elapsed:
            policy.feed(session, pcm[i : i + n])
            i += n
        elif tick <= elapsed:
            count += out.pull(dest)
            peak = max(peak, float(np.max(np.abs(dest))))
            tick += 0.01
            policy.sample(out)
        elif not session.advance():
            time.sleep(0.002)
        if policy.commits and not session.playing and session.reply is None:
            break
        if i + n > pcm.size and not policy.commits:
            break
    if (
        not policy.commits
        or not policy.ttfa
        or count < OUT_RATE // 10
        or peak < 1e-5
        or session.playing
        or session.reply is not None
    ):
        raise RuntimeError("实测未取得有效语音，检查 ATD 识别、语言和模型版本。")
    print(f"整链路自测产生 {count / OUT_RATE:.2f} 秒非静音回复，未保存或播放。")


def live(session, out, policy, args):
    if not args.no_aec:
        from fish_aec import live as live_with_aec

        return live_with_aec(session, out, policy, args)

    from audio_devices import live as live_without_aec

    return live_without_aec(session, out, policy, args)


def main():
    if sys.argv[1:] == ["--check"]:
        check()
        return
    args = args_for(sys.argv[1:])
    if voice_library.manage(args):
        return
    try:
        selected = voice_library.select_voice(args)
    except (ValueError, OSError) as exc:
        raise SystemExit(f"无法加载音色 · {exc}") from exc
    print(f"当前音色 · {selected or '临时参考'}")
    if args.native:
        native(args)
    import mlx.core as mx
    from runtime import AudioOut, Policy, OUT_RATE

    if args.preview_voice is not None:
        from s2_engine import load_s2_optimized
        from voice_controls import preview

        tts = load_s2_optimized(ROOT / "s2", cache_dir=None if args.no_ssd else CACHE)
        preview(tts, args)
        return
    models = load_all(args)
    if models[2].sample_rate != OUT_RATE:
        raise RuntimeError("S2 Pro 采样率与预期 44100 Hz 不一致")
    policy = Policy(not args.no_eager)
    out = AudioOut(args.buffer)
    session = session_for(models, out, args)
    try:
        if args.prepare:
            print("三模型加载、预热成功。下次可用 --offline。")
        elif args.smoke:
            smoke(session, out, policy)
        else:
            from voice_controls import VoiceControls

            if args.voice is not None:
                voice_library.remember(selected)
            if sys.stdin and (sys.stdin.isatty() or os.environ.get("REALTIME_CONSOLE") == "1"):
                session.controls = VoiceControls(selected)
                print("终端命令 · /voices 列表 · /voice 名称 切换 · /save-voice 名称 保存上一句")
            live(session, out, policy, args)
    except KeyboardInterrupt:
        print("\n停止聆听。")
    finally:
        session.close()
        mx.synchronize()
        mx.set_wired_limit(0)
        cache = session.phrases_lru
        summary = {
            "turns": policy.commits,
            "drafts": policy.proposed,
            "accepted": policy.accepted,
            "discarded": policy.discarded,
            "interruptions": policy.interrupts,
            "cache_hits": cache.hits,
            "ssd_cache_hits": cache.ssd_hits,
            "cache_misses": cache.misses,
            "underflows": out.underflows,
            "peak_gib": round(mx.get_peak_memory() / GIB, 2),
            "confirmed_to_output_ms": list(policy.ttfa),
        }
        print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
