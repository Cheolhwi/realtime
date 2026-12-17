"""Local voice profiles. Management runs without importing MLX or opening a mic."""

from array import array
from contextlib import contextmanager
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unicodedata
import wave

ROOT = Path(__file__).resolve().parent.parent / "voices"
OFF = "off"
RATE = 44100
MAX_SECONDS = 30


class VoiceError(ValueError):
    pass


def name_for(value):
    name = unicodedata.normalize("NFC", value.strip())
    if not re.fullmatch(r"\w[\w-]{0,63}", name) or name.casefold() == OFF:
        raise VoiceError(
            "音色名请用中文、字母、数字、下划线或短横线，off 保留给无参考模式。"
        )
    return name


def root():
    if ROOT.is_symlink():
        raise VoiceError("音色库不能是符号链接。")
    ROOT.mkdir(mode=0o700, exist_ok=True)
    return ROOT


def profile(name):
    folder = root() / name_for(name)
    if folder.is_symlink() or not folder.is_dir():
        raise VoiceError(f"找不到音色 {name}，用 --list-voices 查看。")
    path = folder / "reference.wav"
    transcript = folder / "reference.txt"
    if any(p.is_symlink() or not p.is_file() for p in (path, transcript)):
        raise VoiceError(f"音色 {name} 缺少有效的 reference.wav 或 reference.txt。")
    text = transcript.read_text(encoding="utf-8-sig").strip()
    if not text:
        raise VoiceError("参考原文不能为空。")
    return path, text


def default():
    path = root() / ".default"
    if path.is_symlink():
        raise VoiceError("无效的音色设置文件。")
    return name_for(path.read_text(encoding="utf-8")) if path.exists() else OFF


def remember(name):
    path = root() / ".default"
    if name == OFF:
        path.unlink(missing_ok=True)
        return
    wav, _ = profile(name)
    validate(wav)
    with tempfile.TemporaryDirectory(dir=root()) as tmp:
        staged = Path(tmp) / "selection"
        staged.write_text(name_for(name), encoding="utf-8")
        staged.chmod(0o600)
        staged.replace(path)


def listing():
    chosen = default()
    print(f"默认音色 · {chosen}")
    count = 0
    for folder in sorted(root().iterdir()):
        if not folder.is_dir() or folder.name.startswith(".") or folder.is_symlink():
            continue
        try:
            path, _ = profile(folder.name)
            with wave.open(str(path)) as audio:
                duration = audio.getnframes() / audio.getframerate()
            print(f"  {folder.name} · {duration:.1f} 秒")
            count += 1
        except (OSError, ValueError, wave.Error, EOFError, ZeroDivisionError):
            print(f"  {folder.name} · 文件无效")
    if not count:
        print("音色库为空。可用 --add-voice 导入，或在对话终端输入 /save-voice 名称。")


def validate(path):
    try:
        with wave.open(str(path), "rb") as audio:
            count = audio.getnframes()
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (
                1,
                2,
                RATE,
            ):
                raise VoiceError("参考录音转换失败。")
            if not 0 < count <= RATE * MAX_SECONDS:
                raise VoiceError(
                    f"请提供不超过 {MAX_SECONDS} 秒的有效录音，并附上对应原文。"
                )
            pcm = array("h", audio.readframes(count))
            if len(pcm) != count or max(pcm) - min(pcm) < 4:
                raise VoiceError("录音损坏或没有可听声音。")
    except (wave.Error, EOFError) as exc:
        raise VoiceError("不是有效的 WAV 录音。") from exc


@contextmanager
def create(name, text):
    folder = root() / name_for(name)
    if folder.exists() or folder.is_symlink():
        raise VoiceError(f"音色 {name} 已存在，请换个名称。")
    if not text.strip():
        raise VoiceError("参考原文不能为空。")
    with tempfile.TemporaryDirectory(dir=root()) as tmp:
        stage = Path(tmp) / "voice"
        stage.mkdir(mode=0o700)
        path = stage / "reference.wav"
        yield path
        validate(path)
        transcript = stage / "reference.txt"
        transcript.write_text(text.strip() + "\n", encoding="utf-8")
        for item in (path, transcript):
            item.chmod(0o600)
        stage.rename(folder)
    print(f"已保存音色 {name}。用 --voice {name} 启用，或在对话中输入 /voice {name}。")


def add(name, source, text):
    source = Path(source).expanduser().resolve(strict=True)
    if not source.is_file():
        raise VoiceError("请指定录音文件。")
    with create(name, text) as path:
        cmd = [
            "/usr/bin/afconvert",
            "-f",
            "WAVE",
            "-d",
            f"LEI16@{RATE}",
            "-c",
            "1",
            str(source),
            str(path),
        ]
        if subprocess.run(cmd, stderr=subprocess.PIPE).returncode:
            # Some macOS sessions cannot load the AAC/MP3 AudioToolbox codecs.
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                raise VoiceError("系统无法解码，请先转成 PCM WAV 或安装 ffmpeg。")
            path.unlink(missing_ok=True)
            result = subprocess.run(
                [
                    ffmpeg,
                    "-nostdin",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file",
                    "-format_whitelist",
                    "mov,mp3,wav,flac,aiff,aac,ogg,caf",
                    "-i",
                    str(source),
                    "-map",
                    "0:a:0",
                    "-map_metadata",
                    "-1",
                    "-t",
                    str(MAX_SECONDS + 1),
                    "-ac",
                    "1",
                    "-ar",
                    str(RATE),
                    "-c:a",
                    "pcm_s16le",
                    str(path),
                ]
            )
            if result.returncode:
                raise VoiceError("无法转换录音，请检查文件或使用 PCM WAV 格式。")


def remove(name):
    folder = root() / name_for(name)
    if folder.is_symlink() or not folder.is_dir():
        raise VoiceError(f"找不到音色 {name}。")
    files = list(folder.iterdir())
    if {p.name for p in files} != {"reference.txt", "reference.wav"} or any(
        p.is_symlink() or not p.is_file() for p in files
    ):
        raise VoiceError("目录含其他文件、链接或缺少文件，已保留原目录。")
    chosen = default()
    if (
        chosen != OFF
        and (root() / chosen).exists()
        and folder.samefile(root() / chosen)
    ):
        remember(OFF)
    for item in files:
        item.unlink()
    folder.rmdir()
    print(f"已删除库中音色 {name}。")


def arguments(ap, modes):
    modes.add_argument("--list-voices", action="store_true", help="查看音色库")
    for flag, help_text in (
        ("add-voice", "配合 --ref-audio 和 --ref-text 或 --ref-text-file 导入"),
        ("delete-voice", "删除音色库中的录音和原文"),
        ("set-default-voice", "设置默认音色，off 恢复无参考模式"),
        ("play-reference", "播放原始参考录音"),
        ("preview-voice", "用 S2 Pro 合成试听，不开麦"),
    ):
        modes.add_argument("--" + flag, metavar="NAME", help=help_text)
    ap.add_argument(
        "--voice", metavar="NAME", help="使用并记住音色，off 恢复无参考模式"
    )
    ap.add_argument(
        "--ref-text-file",
        type=lambda x: Path(x).expanduser().resolve(strict=True),
        help="UTF-8 参考原文文件",
    )


def check_args(ap, a):
    if a.ref_text_file is not None:
        if a.ref_text is not None:
            ap.error("--ref-text 和 --ref-text-file 只能选一个")
        try:
            a.ref_text = a.ref_text_file.read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeError) as exc:
            ap.error(str(exc))
    if (a.ref_audio is not None) != (a.ref_text is not None) or (
        a.ref_text is not None and not a.ref_text.strip()
    ):
        ap.error("请同时传入 --ref-audio 和非空的 --ref-text 或 --ref-text-file")
    if a.add_voice is not None and not a.ref_audio:
        ap.error("添加音色需要 --ref-audio 和对应原文")
    management = a.list_voices or any(
        v is not None
        for v in (
            a.add_voice,
            a.delete_voice,
            a.set_default_voice,
            a.play_reference,
            a.preview_voice,
        )
    )
    if management and (a.voice is not None or (a.ref_audio and a.add_voice is None)):
        ap.error("音色管理命令不能与其他音色选择参数混用")
    if a.voice is not None and a.ref_audio:
        ap.error("--voice 和临时参考录音只能选一个")


def manage(a):
    if a.list_voices:
        listing()
    elif a.add_voice is not None:
        add(a.add_voice, a.ref_audio, a.ref_text)
    elif a.delete_voice is not None:
        remove(a.delete_voice)
    elif a.set_default_voice is not None:
        remember(a.set_default_voice)
        print(f"默认音色 · {default()}")
    elif a.play_reference is not None:
        path, _ = profile(a.play_reference)
        subprocess.run(["/usr/bin/afplay", str(path)], check=True)
    else:
        return False
    return True


def select_voice(args):
    if args.ref_audio:
        return None
    name = args.preview_voice if args.preview_voice is not None else args.voice
    if name is None:
        name = default()
    if name != OFF:
        path, args.ref_text = profile(name)
        args.ref_audio = str(path)
        validate(path)
    return name
