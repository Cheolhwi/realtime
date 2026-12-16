"""Aligned full-duplex acoustic echo cancellation for the Fish voice loop."""

from queue import Queue, Empty, Full
from math import isfinite
from threading import Event
from types import SimpleNamespace

import numpy as np
from scipy.signal import firwin, upfirdn

from .pywebrtc_audio import EchoCanceller
from runtime import Mic, IN_RATE, OUT_RATE

BLOCK = OUT_RATE // 100  # 10 ms at 44.1 kHz
UP, DOWN = 160, 441
# A causal polyphase low-pass applied identically to reference and capture.
# One previous 10 ms block exceeds the filter support and keeps exact phase.
TAPS = (UP * firwin(20 * DOWN + 1, 1 / DOWN, window=("kaiser", 5))).astype("f")
OK = SimpleNamespace(input_overflow=False)


class EchoInput:
    def __init__(self, out):
        self.out = out
        self.mic = Mic()
        self.q = Queue(maxsize=400)
        self.ready = Event()
        self.lost = False
        self.audio = np.zeros((DOWN + BLOCK, 2), np.float32)
        self.processor = EchoCanceller(sample_rate=IN_RATE)
        self.delay = 0

    def callback(self, capture, playback, frames, clock, status):
        # Feed only the PCM actually submitted to the device, including silence,
        # underruns and the end of interrupted replies. Never use queued drafts.
        self.out.pull(
            playback[:, 0],
            delay=clock.outputBufferDacTime - clock.currentTime,
            underflow=status.output_underflow,
        )
        if frames != BLOCK or status.input_overflow or self.lost:
            self.lost = True
            return
        delay = (clock.outputBufferDacTime - clock.inputBufferAdcTime) * 1000
        try:
            self.q.put_nowait((capture[:, 0].copy(), playback[:, 0].copy(), delay))
        except Full:
            self.lost = True
        self.ready.set()

    def wait(self, timeout=0.003):
        self.ready.wait(timeout)
        self.ready.clear()

    def clean(self, capture, playback, delay):
        # Never perform DSP or model inference on the CoreAudio callback.
        if isfinite(delay) and 0 < delay <= 500 and abs(delay - self.delay) >= 5:
            self.delay = round(delay)
            self.processor.stream_delay_ms = self.delay
        self.audio[DOWN:, 0] = capture
        self.audio[DOWN:, 1] = playback
        pair = upfirdn(TAPS, self.audio, UP, DOWN, axis=0)[UP : 2 * UP]
        self.audio[:DOWN] = self.audio[-DOWN:]
        near, far = np.ascontiguousarray(pair.T)
        return self.processor.process(near, far)

    def take(self, count):
        while self.mic.size < count:
            if self.lost:
                raise BufferError("音频帧丢失或积压，请关闭其他高负载程序后重启。")
            try:
                packet = self.q.get_nowait()
            except Empty:
                return None
            clean = self.clean(*packet)
            self.mic.receive(clean[:, None], clean.size, None, OK)
        return self.mic.take(count)


def live(session, out, policy, args):
    from audio_devices import live as run_audio

    return run_audio(session, out, policy, args, echo_factory=EchoInput)
