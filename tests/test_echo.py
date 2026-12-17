"""Offline regression tests. No microphones, speakers or model weights."""

from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from scipy.signal import correlate, resample_poly
from audio.runtime import AudioOut, OUT_RATE, IN_RATE
from audio.fish_aec import EchoInput, BLOCK

clock = NS(outputBufferDacTime=1.03, inputBufferAdcTime=0.98, currentTime=1.0)
ok = NS(input_overflow=False, output_underflow=False)


class TestEcho(TestCase):
    def test_draft_and_interruption(self):
        out = AudioOut(0.05)
        mic = EchoInput(out)
        output = np.empty((BLOCK, 1), "f")
        capture = np.zeros_like(output)
        out.enqueue(np.ones(BLOCK * 6, "f") * 0.2)
        for act, expected in [(lambda: None, 0), (out.commit, 0.2), (out.reset, 0)]:
            act()
            mic.callback(capture, output, BLOCK, clock, ok)
            output.fill(1)
            _, ref, delay = mic.q.get_nowait()
            np.testing.assert_allclose(ref, expected)
            self.assertAlmostEqual(delay, 50)

    def test_mic_packets(self):
        mic = EchoInput(AudioOut(0.05))
        frame = np.zeros((BLOCK, 1), "f")
        for i in range(66):
            mic.callback(frame, frame.copy(), BLOCK, clock, ok)
        for n in (5360, 5120, 80):
            a = mic.take(n)
            self.assertEqual(a.shape, (n,))
            self.assertTrue(np.isfinite(a).all())
        self.assertIsNone(mic.take(1))
        self.assertEqual(mic.delay, 50)

    def test_driver_loss(self):
        mic = EchoInput(AudioOut(0.05))
        f = np.zeros((BLOCK, 1), "f")
        mic.callback(
            f, f.copy(), BLOCK, clock, NS(input_overflow=True, output_underflow=False)
        )
        with self.assertRaises(BufferError):
            mic.take(320)

    def test_bound(self):
        mic = EchoInput(AudioOut(0.05))
        f = np.zeros((BLOCK, 1), "f")
        for i in range(mic.q.maxsize + 1):
            mic.callback(f, f.copy(), BLOCK, clock, ok)
        self.assertEqual(mic.q.qsize(), mic.q.maxsize)
        with self.assertRaises(BufferError):
            mic.take(320)

    def test_echo_and_overlap(self):
        rng = np.random.default_rng(15)
        r = OUT_RATE

        def band_noise(t):
            x = rng.normal(0, 0.1, t * 8000).astype("f")
            # Vary the amplitude every 50 ms to represent syllables and pauses.
            envelope = np.interp(
                np.arange(len(x)), np.arange(t * 20) * 400, rng.uniform(0.01, 1, t * 20)
            )
            return resample_poly(x * envelope.astype("f"), 441, 80)

        ref = band_noise(6)

        def lag(k):
            return np.pad(ref, (k, 0))[: ref.size]

        echo = 0.40 * lag(2300) - 0.12 * lag(2930) + 0.07 * lag(4000)
        near = band_noise(1)
        received = echo.copy()
        received[4 * r : 5 * r] += near
        out = AudioOut(0.05)
        mic = EchoInput(out)
        out.commit()
        clean = []
        out.enqueue(ref)
        out.seal()
        for capture in received.reshape(-1, BLOCK):
            mic.callback(capture[:, None], np.empty((BLOCK, 1), "f"), BLOCK, clock, ok)
            clean.append(mic.take(160))
        y = np.concatenate(clean)
        i = IN_RATE
        erle = 20 * np.log10(echo[2 * r : 4 * r].std() / y[2 * i : 4 * i].std())
        self.assertGreater(erle, 15)
        test = resample_poly(near, 160, 441)
        seg = y[4 * i :]
        idx = correlate(seg, test, "valid").argmax()
        self.assertGreater(np.corrcoef(test, seg[idx : idx + i])[0, 1], 0.7)

    def test_launch_choice(self):
        import voice
        from bootstrap import args_for

        with patch("audio.fish_aec.live") as loop:
            args = args_for([])
            voice.live(None, None, None, args)
            loop.assert_called_once_with(None, None, None, args)
        self.assertTrue(args_for(["--no-aec"]).no_aec)
