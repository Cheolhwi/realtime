"""Bounded, process-local audio buffers and speculative turn scheduling."""

from collections import OrderedDict, deque
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from threading import Event, Lock
from types import SimpleNamespace
import time

import numpy as np

IN_RATE = 16000
OUT_RATE = 44100
_SENTENCE_END = re.compile(r"[。！？\n]|[.!?](?=\s|$)")
_CLAUSE_END = re.compile(r"[，、；：]|[,;:](?=\s|$)")
_HEX64_NPY = re.compile(r"^[0-9a-f]{64}\.npy$")


def first_phrase(text, final, min_clause=6):
    sent = _SENTENCE_END.search(text)
    sent_end = sent.end() if sent else None
    for match in _CLAUSE_END.finditer(text):
        if sent_end is not None and match.end() > sent_end:
            break
        if len(text[: match.end()].strip()) >= min_clause:
            return text[: match.end()]
    if sent is not None:
        return text[: sent.end()]
    if len(text) >= 120:
        space = text.rfind(" ", 0, 120)
        return text[: space if space > 0 else 120]
    return text if final else ""


def as_pcm(audio):
    if "bfloat16" in str(getattr(audio, "dtype", "")):
        import mlx.core as mx

        audio = audio.astype(mx.float32)
    return np.asarray(audio, dtype=np.float32).reshape(-1)


class AudioOut:
    """Single producer, one CoreAudio consumer. Decisions are made on the MLX thread."""

    def __init__(self, buffer, rate=OUT_RATE):
        self.lock = Lock()
        self.rate = rate
        self.floor = self.target = float(buffer)
        self.first = None
        self.underflows = 0
        self.stable = 0
        self.in_flight = deque()
        self.start_underruns = 0
        self.reset()

    def _dac_progress(self):
        if not self.in_flight:
            return
        now = time.monotonic()
        while self.in_flight and self.in_flight[0][0] <= now:
            due, played = self.in_flight.popleft()
            self.played = played
            if due > self.last_audio_end_mono:
                self.last_audio_end_mono = due

    def reset(self):
        with self.lock:
            # Keep incomplete phrases out of the next turn, even with Bluetooth latency.
            self._dac_progress()
            played = getattr(self, "played", 0)
            self.in_flight.clear()
            if played and self.start_underruns == self.underflows:
                self.stable += 1
                if self.stable >= 4:
                    self.target = max(self.floor, self.target - 0.025)
                    self.stable = 0
            elif played:
                self.stable = 0
            self.start_underruns = self.underflows
            self.chunks = deque()
            self.offset = self.pending = self.written = self.played = 0
            self.sealed = self.committed = self.started = self.waiting_tool = False
            self.waiting_flush = False
            self.first = None
            self.last_audio_end_mono = 0.0
            self.has_dac_clock = False
            return played

    def set_waiting_tool(self, waiting: bool, *, flush: bool = False) -> None:
        with self.lock:
            self.waiting_tool = bool(waiting)
            self.waiting_flush = bool(waiting and flush)

    @property
    def has_audio_in_flight(self) -> bool:
        with self.lock:
            self._dac_progress()
            return self.pending > 0 or bool(self.in_flight)

    @property
    def drained(self):
        with self.lock:
            self._dac_progress()
            return self.sealed and self.pending == 0 and not self.in_flight

    @property
    def buffered(self):
        with self.lock:
            limit = self.target + 0.35 if self.committed else min(self.target, 0.30)
            return self.pending >= self.rate * limit

    def commit(self):
        with self.lock:
            self.committed = True

    def seal(self):
        with self.lock:
            self.sealed = True

    def enqueue(self, pcm):
        data = as_pcm(pcm)
        if not data.size:
            return
        if not np.isfinite(data).all():
            raise ValueError("语音输出出现非有限值")
        data = data.clip(-1, 1)
        with self.lock:
            if self.sealed or self.pending + data.size > 6 * self.rate:
                raise BufferError("播放积压，请检查输出设备")
            self.pending += data.size
            self.written += data.size
            self.chunks.append(data)

    def pull(self, out, delay=None, underflow=False):
        out.fill(0)
        with self.lock:
            if not self.committed:
                return 0
            if (
                not self.started
                and not self.sealed
                and not (self.waiting_tool and self.waiting_flush and self.pending > 0)
                and self.pending < self.rate * self.target
            ):
                return 0
            n = 0
            while self.chunks and n < out.size:
                head = self.chunks[0]
                take = min(head.size - self.offset, out.size - n)
                out[n : n + take] = head[self.offset : self.offset + take]
                self.offset += take
                n += take
                if self.offset == head.size:
                    self.chunks.popleft()
                    self.offset = 0
            if n:
                if self.first is None:
                    self.first = time.monotonic()
                self.started = True
                self.pending -= n
                if delay is None:
                    self.played += n
                    now = time.monotonic()
                    if now > self.last_audio_end_mono:
                        self.last_audio_end_mono = now
                else:
                    self.has_dac_clock = True
                    self._dac_progress()
                    due = time.monotonic() + max(0, delay) + n / self.rate
                    self.in_flight.append((due, self.written - self.pending))
                    if due > self.last_audio_end_mono:
                        self.last_audio_end_mono = due
            elif delay is not None:
                self._dac_progress()
            if (underflow or n < out.size) and self.started and not self.sealed:
                if self.waiting_tool and not underflow:
                    self.started = False
                else:
                    self.underflows += 1
                    self.started = False
                    self.target = min(0.50, self.target + 0.05)
            return n


class Mic:
    def __init__(self):
        self.lock = Lock()
        self.ready = Event()
        self.frames = deque()
        self.size = 0
        self.lost = False

    def receive(self, data, frames, clock, status):
        with self.lock:
            if status.input_overflow or self.size + frames > 4 * IN_RATE:
                self.lost = True
                self.ready.set()
                return
            self.frames.append(data[:, 0].copy())
            self.size += frames
        self.ready.set()

    def wait(self, timeout=0.003):
        self.ready.wait(timeout)
        self.ready.clear()

    def take(self, count):
        with self.lock:
            if self.lost:
                raise BufferError("麦克风输入积压。请关闭占用 GPU 的其他任务后重启。")
            if self.size < count:
                return None
            out = np.empty(count, dtype=np.float32)
            index = 0
            while index < count:
                data = self.frames.popleft()
                n = min(count - index, data.size)
                out[index : index + n] = data[:n]
                if n < data.size:
                    self.frames.appendleft(data[n:])
                index += n
            self.size -= count
            return out


class PhraseCache:
    def __init__(
        self,
        budget=24 * 1024**2,
        *,
        directory=None,
        disk_budget=64 * 1024**2,
        namespace="",
        chunk_samples=8192,
    ):
        self.limit = budget
        self.disk_limit = disk_budget
        self.namespace = namespace
        self.chunk_samples = max(1, int(chunk_samples))
        self.size = self.hits = self.ssd_hits = self.misses = 0
        self.values = OrderedDict()
        self.directory = None
        if directory is not None:
            root = Path(directory)
            if not root.is_symlink():
                try:
                    root.mkdir(mode=0o700, parents=True, exist_ok=True)
                    if root.is_dir():
                        self.directory = root
                        self._cleanup_temps()
                except OSError:
                    self.directory = None

    def _cleanup_temps(self):
        try:
            with os.scandir(self.directory) as entries:
                for entry in entries:
                    if entry.name.startswith(".tmp-") and entry.name.endswith(".npy"):
                        try:
                            os.unlink(entry.path)
                        except OSError:
                            pass
        except OSError:
            pass

    def _disk_path(self, text):
        payload = json.dumps(
            [self.namespace, text], ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        return self.directory / f"{hashlib.sha256(payload).hexdigest()}.npy"

    def _store_ram(self, text, frames, size):
        while self.values and self.size + size > self.limit:
            _, old = self.values.popitem(last=False)
            self.size -= sum(x.nbytes for x in old)
        self.values[text] = frames
        self.size += size

    def _load_disk(self, text):
        if self.directory is None:
            return None
        path = self._disk_path(text)
        try:
            if path.is_symlink() or not path.is_file():
                return None
            if path.stat().st_size > self.disk_limit + 4096:
                path.unlink(missing_ok=True)
                return None
            pcm = np.load(path, allow_pickle=False)
            if (
                not isinstance(pcm, np.ndarray)
                or pcm.dtype != np.float32
                or pcm.ndim != 1
                or pcm.size == 0
                or pcm.nbytes > self.limit
                or not np.isfinite(pcm).all()
            ):
                path.unlink(missing_ok=True)
                return None
            try:
                os.utime(path, None)
            except OSError:
                pass
            pcm.flags.writeable = False
            frames = tuple(
                pcm[i : i + self.chunk_samples]
                for i in range(0, pcm.size, self.chunk_samples)
            )
            self._store_ram(text, frames, pcm.nbytes)
            return frames
        except (OSError, ValueError, EOFError):
            try:
                if not path.is_symlink():
                    path.unlink(missing_ok=True)
            except OSError:
                pass
            return None

    def _evict_disk(self, keep):
        try:
            entries = []
            total = 0
            with os.scandir(self.directory) as it:
                for entry in it:
                    if not _HEX64_NPY.match(entry.name):
                        continue
                    try:
                        if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                            continue
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    total += st.st_size
                    entries.append((st.st_mtime_ns, st.st_size, entry.name, entry.path))
            if total <= self.disk_limit:
                return
            entries.sort(key=lambda item: item[0])
            for _, fsize, name, fpath in entries:
                if total <= self.disk_limit:
                    break
                if name == keep:
                    continue
                try:
                    os.unlink(fpath)
                    total -= fsize
                except OSError:
                    pass
        except OSError:
            pass

    def _save_disk(self, text, frames, size):
        if self.directory is None or size > self.disk_limit:
            return
        tmp_name = None
        try:
            if shutil.disk_usage(self.directory).free < (1 << 30):
                return
            flat = frames[0] if len(frames) == 1 else np.concatenate(frames)
            target = self._disk_path(text)
            with tempfile.NamedTemporaryFile(
                dir=self.directory, prefix=".tmp-", suffix=".npy", delete=False
            ) as handle:
                tmp_name = handle.name
                np.save(handle, flat, allow_pickle=False)
            os.replace(tmp_name, target)
            tmp_name = None
            self._evict_disk(keep=target.name)
        except OSError:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    def play(self, text, factory):
        if not text.strip() or len(text) > 64:
            yield from factory(text)
            return
        if text in self.values:
            self.hits += 1
            self.values.move_to_end(text)
            frames = self.values[text]
            for pos, chunk in enumerate(frames):
                yield SimpleNamespace(
                    audio=chunk, is_final_chunk=pos == len(frames) - 1
                )
            return
        frames = self._load_disk(text)
        if frames is not None:
            self.hits += 1
            self.ssd_hits += 1
            for pos, chunk in enumerate(frames):
                yield SimpleNamespace(
                    audio=chunk, is_final_chunk=pos == len(frames) - 1
                )
            return
        self.misses += 1
        frames = []
        size = 0
        stream = factory(text)
        try:
            for item in stream:
                chunk = as_pcm(item.audio).copy()
                size += chunk.nbytes
                if size <= self.limit:
                    if chunk.size:
                        chunk.flags.writeable = False
                        frames.append(chunk)
                    if item.is_final_chunk and frames:
                        frozen = tuple(frames)
                        self._store_ram(text, frozen, size)
                        self._save_disk(text, frozen, size)
                yield SimpleNamespace(audio=chunk, is_final_chunk=item.is_final_chunk)
                if item.is_final_chunk:
                    return
        finally:
            stream.close()


class Policy:
    """Suppress eager work temporarily after frequent rollbacks or slow ATD steps."""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.cooldown = 0
        self.results = deque(maxlen=6)
        self.proposed = self.accepted = self.discarded = self.interrupts = 0
        self.commits = 0
        self.last_commit = None
        self.ttfa = deque(maxlen=256)

    def feed(self, session, packet):
        old_reply = session.reply
        was_playing = session.playing
        session.eager = self.enabled and not self.cooldown
        if hasattr(session, "last_atd_sec"):
            session.last_atd_sec = None
        start = time.monotonic()
        session.feed(packet)
        if was_playing and not session.playing:
            self.interrupts += 1
        if old_reply is None and session.reply is not None and not session.playing:
            self.proposed += 1
        if not was_playing and old_reply is not None:
            if session.playing and old_reply is session.reply:
                self.accepted += 1
                self.results.append(True)
            elif session.reply is not old_reply:
                self.discarded += 1
                self.results.append(False)
        if session.playing and not was_playing:
            self.commits += 1
            self.last_commit = start
            self.cooldown = max(0, self.cooldown - 1)
        if self.results.count(False) >= 3:
            self.cooldown = 2
            self.results.clear()
        atd_sec = getattr(session, "last_atd_sec", None)
        elapsed = atd_sec if atd_sec is not None else (time.monotonic() - start)
        if elapsed > 0.32 and not session.playing:
            self.cooldown = max(1, self.cooldown)

    def sample(self, output):
        if self.last_commit is not None and output.first is not None:
            self.ttfa.append(round((output.first - self.last_commit) * 1000))
            self.last_commit = None
