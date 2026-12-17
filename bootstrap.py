"""Local deployment for Fish Realtime1-Mini. Only the setup stage needs network."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from audio import voice_library

SOURCE = Path(__file__).resolve().parent
TARGET = Path.home() / "Documents" / "realtime_voice"
FILES = (
    # Launchers & entrypoints
    "Start.command",
    "Console.command",
    "bootstrap.py",
    "console_server.py",
    "voice.py",
    "harness_eval.py",
    # Web Console frontend
    "web/console.html",
    "web/console.css",
    "web/console.js",
    # Inference engines, weights & caches
    "engines/__init__.py",
    "engines/assets.py",
    "engines/staging.py",
    "engines/atd.py",
    "engines/thinker.py",
    "engines/thinker_audio.py",
    "engines/thinker_penalties.py",
    "engines/s2.py",
    "engines/dac.py",
    "engines/mtp_weights.py",
    "engines/prefix_cache.py",
    # Audio runtime, devices, voice library & AEC3
    "audio/__init__.py",
    "audio/runtime.py",
    "audio/devices.py",
    "audio/voice_library.py",
    "audio/fish_aec/__init__.py",
    "audio/fish_aec/LICENSE",
    "audio/fish_aec/NOTICE",
    "audio/fish_aec/webrtc.LICENSE",
    "audio/fish_aec/pywebrtc_audio/__init__.py",
    "audio/fish_aec/pywebrtc_audio/_webrtc_audio.cpython-312-darwin.so",
    "audio/fish_aec/pywebrtc_audio/_webrtc_audio.pyi",
    "audio/fish_aec/pywebrtc_audio/py.typed",
    # Voice agent context, memory, harness & controls
    "agent/__init__.py",
    "agent/session.py",
    "agent/context.py",
    "agent/memory.py",
    "agent/harness.py",
    "agent/controls.py",
    "agent/voice_tools.py",
    "agent/scenarios.py",
    # Tool registry, built-ins, MCP & remote expert delegate
    "tools/__init__.py",
    "tools/manager.py",
    "tools/builtin.py",
    "tools/mcp.py",
    "tools/delegate.py",
    # Tests
    "tests/__init__.py",
    "tests/test_local.py",
    "tests/test_audio_devices.py",
    "tests/test_echo.py",
    "tests/test_voices.py",
    "tests/test_console.py",
    "tests/test_tools.py",
    "tests/test_delegate.py",
    "tests/test_harness.py",
    "tests/test_memory.py",
    # Metadata & licenses
    "README.md",
    "README.en.md",
    "docs/guide.md",
    "docs/assets/realtime.webp",
    "requirements.txt",
    "weights.json",
    "LICENSE-Realtime1.md",
    "LICENSE-S2.md",
    "NOTICE.txt",
    "NOTICE-ATD.txt",
)
BANNER = "Built with Fish Audio · Realtime1-Mini / MLX"


def stage(src, dst):
    """Do not replace unrelated files. Repeated starts are idempotent."""
    if dst.is_symlink():
        raise RuntimeError("目标目录是符号链接，未修改。")
    dst.mkdir(parents=True, exist_ok=True)
    if src.samefile(dst):
        return
    for name in FILES:
        to = dst / name
        if any(parent.is_symlink() for parent in to.parents if parent.is_relative_to(dst)) or to.is_symlink() or (
            to.exists()
            and (not to.is_file() or to.read_bytes() != (src / name).read_bytes())
        ):
            raise RuntimeError(f"保留目标中已有的不同文件 {to}。请先备份或移走该文件。")
    for name in FILES:
        to = dst / name
        if not to.exists():
            to.parent.mkdir(parents=True, exist_ok=True)
            with to.open("xb") as out:
                out.write((src / name).read_bytes())
        if name.endswith(".command"):
            to.chmod(0o700)


def run(*cmd, **kw):
    subprocess.run([str(a) for a in cmd], check=True, **kw)


def args_for(argv):
    ap = argparse.ArgumentParser(description=BANNER, allow_abbrev=False)
    modes = ap.add_mutually_exclusive_group()
    for k, help_text in [
        ("diagnose", "只检查当前环境，无需联网或麦克风"),
        ("stage-only", "只复制项目，不安装依赖"),
        ("env-only", "只安装 Python 依赖，不下载模型"),
        ("devices", "列出设备，不下载权重"),
        ("prepare", "下载并预热三模型，不打开麦克风"),
        ("smoke", "用 macOS 合成的语音做无麦克风、无扬声器的整链路测试"),
        ("native", "用 MLX-Audio 原生 live 会话运行"),
    ]:
        modes.add_argument("--" + k, action="store_true", help=help_text)
    modes.add_argument(
        "--harness",
        nargs="?",
        const="all",
        default=None,
        help="运行离线语音代理 Harness 评测套件 (all|turns|tools|context|stress)",
    )
    ap.add_argument(
        "--offline", action="store_true", help="严禁联网，只用已经准备好的环境和模型"
    )
    ap.add_argument("--preset", default=None, help="上下文人设预设 (default|coder|english|concise)")
    ap.add_argument(
        "--max-context-tokens",
        type=int,
        default=None,
        help="上下文窗口预算 token 数 (2048–65536)",
    )
    ap.add_argument("--no-trace", action="store_true", help="关闭会话 JSONL 追踪日志")
    ap.add_argument("--no-ssd", action="store_true", help="不用持久化的 4 位副本")
    ap.add_argument(
        "--no-aec", action="store_true", help="关闭默认回声消除，建议戴耳机"
    )
    ap.add_argument("--no-eager", action="store_true", help="关闭提前生成")
    ap.add_argument(
        "--buffer", type=float, default=0.09, help="播放预缓冲秒数，0.05–0.5"
    )
    ap.add_argument("--input-device", type=int)
    ap.add_argument("--output-device", type=int)
    ap.add_argument(
        "--ref-audio", type=lambda x: str(Path(x).expanduser().resolve(strict=True))
    )
    ap.add_argument("--ref-text")
    voice_library.arguments(ap, modes)
    a = ap.parse_args(argv)
    if not 0.05 <= a.buffer <= 0.5:
        ap.error("--buffer 必须在 0.05 和 0.5 之间")
    voice_library.check_args(ap, a)
    return a


def ensure_env(root, offline):
    venv = root / ".venv"
    py = venv / "bin/python"
    flag = venv / ".fish-voice"
    stamp = hashlib.sha256((root / "requirements.txt").read_bytes()).hexdigest()
    if py.is_file() and flag.is_file() and flag.read_text().strip() == stamp:
        return py
    uv_cache = SOURCE.parent / "uv"
    if not uv_cache.is_dir():
        uv_cache = SOURCE.parent.parent / "work" / "uv"
    cached = uv_cache.is_dir() and (SOURCE / ".prepared").is_file()
    if cached:
        os.environ["UV_CACHE_DIR"] = str(uv_cache)
        os.environ["UV_OFFLINE"] = "1"
    if offline and not cached:
        raise RuntimeError("尚没有完整离线环境。请先联网运行 Start.command --prepare。")
    if venv.exists() and not (root / ".managed-env").is_file():
        raise RuntimeError("发现已有 .venv，不会修改其他项目环境。")
    (root / ".managed-env").touch(mode=0o600)
    if not py.exists():
        run("uv", "venv", "--python", "3.12", venv)
    print("在本项目的 Python 3.12 环境安装 MLX-Audio…")
    run("uv", "pip", "install", "--python", py, "-r", root / "requirements.txt")
    run("uv", "pip", "check", "--python", py)

    with (venv / "resolved.txt").open("w") as f:
        run("uv", "pip", "freeze", "--python", py, stdout=f)
    flag.write_text(stamp)
    return py


def main(argv):
    a = args_for(argv)
    # Keep clones and ZIP installs self-contained. --stage-only still exports a copy.
    target = TARGET if a.stage_only else SOURCE
    print(BANNER)
    if a.diagnose:
        print(f"{platform.system()} {platform.machine()} · {SOURCE}")
        print(
            f"目标 {target} · 可写 {os.access(target if target.exists() else target.parent, os.W_OK)}"
        )
        print(
            f"空闲 {shutil.disk_usage(SOURCE).free / 2**30:.1f} GiB · uv {shutil.which('uv')}"
        )
        print(
            "环境就绪",
            (target / ".venv/.fish-voice").exists(),
            "模型清单",
            (target / "models/ready.json").exists(),
        )
        if (target / ".venv/.fish-voice").is_file():
            run(target / ".venv/bin/python", "-B", target / "voice.py", "--check")
        return
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("请在 Apple Silicon Mac 上使用原生 arm64 终端运行。")
    stage(SOURCE, target)
    print("项目位置", target)
    if a.stage_only:
        return
    for name in (".venv", ".managed-env", ".run.lock", "models", "cache"):
        if (target / name).is_symlink():
            raise RuntimeError(f"目标已有符号链接 {name}，已停止。")
    voice_library.ROOT = target / "voices"
    if voice_library.manage(a):
        return
    if not a.env_only and not a.devices and not a.ref_audio and a.harness is None:
        voice_library.select_voice(a)
    os.chdir(target)
    os.environ.update(
        HF_HUB_DISABLE_TELEMETRY="1",
        DO_NOT_TRACK="1",
        HF_XET_CHUNK_CACHE_SIZE_BYTES="0",
        HF_XET_SHARD_CACHE_SIZE_LIMIT="536870912",
        HF_HUB_DOWNLOAD_TIMEOUT="180",
        TOKENIZERS_PARALLELISM="false",
    )
    with (target / ".run.lock").open("a") as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("已有一个实例在运行，避免重复加载三套权重。") from exc
        if not a.env_only and not a.devices and a.harness is None:
            from engines.staging import reuse_local

            reuse_local(SOURCE, target)
        py = ensure_env(target, a.offline)
        if a.env_only:
            return
        private = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        if a.harness is not None:
            os.set_inheritable(fd.fileno(), True)
            os.execve(py, [str(py), "-B", "voice.py", "--harness", a.harness], private)
        run(py, "-B", "voice.py", "--check", env=private)
        if a.devices:
            run(
                py,
                "-c",
                "import sounddevice as d; print(d.query_devices())",
                env=private,
            )
            return
        if a.preview_voice is None:
            run(py, "-B", "-m", "engines.assets", *(["--offline"] if a.offline else []))
        elif not (target / "models/s2/config.json").is_file():
            raise RuntimeError("本地缺少 S2 Pro，请先运行 --prepare。")
        opts = list(argv)
        if a.ref_audio or a.ref_text_file:
            for k, s in enumerate(opts):
                if s == "--ref-text-file":
                    opts[k + 1] = str(a.ref_text_file)
                elif s.startswith("--ref-text-file="):
                    opts[k] = "--ref-text-file=" + str(a.ref_text_file)
                elif s == "--ref-audio":
                    opts[k + 1] = a.ref_audio
                elif s.startswith("--ref-audio="):
                    opts[k] = "--ref-audio=" + a.ref_audio
        # Replace the bootstrap and retain the exclusive lock across exec.
        os.set_inheritable(fd.fileno(), True)
        os.execve(py, [str(py), "-B", "voice.py", *opts], private)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except KeyboardInterrupt:
        print("\n已停止。下次运行可继续下载。")
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"启动未完成。{exc}", file=sys.stderr)
        sys.exit(1)
