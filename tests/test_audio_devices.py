"""Hardware-free audio route regression tests. No microphone or Metal needed."""

from contextlib import ExitStack
import sys
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import audio.devices as audio
import voice
from bootstrap import args_for
from audio.fish_aec import BLOCK, EchoInput
from audio.runtime import AudioOut, Policy


class DriverError(Exception):
    pass


def driver():
    return NS(
        _initialized=1,
        _initialize=Mock(),
        _terminate=Mock(),
        default=NS(device=[0, 0]),
        query_devices=Mock(
            return_value=[
                dict(name=name, max_input_channels=1, max_output_channels=2)
                for name in ("耳机", "内置音频")
            ]
        ),
        PortAudioError=DriverError,
        Stream=Mock(),
        InputStream=Mock(),
        OutputStream=Mock(),
    )


class Routes(TestCase):
    def setUp(self):
        self.sd = driver()
        self.out = AudioOut(0.1)
        self.policy = Policy()
        self.session = NS(
            atd=NS(reset=Mock(), samples_needed=320),
            preroll=[1],
            reply=None,
            playing=False,
            listening=True,
            advance=Mock(side_effect=KeyboardInterrupt),
            input=object(),
            tts=object(),
        )

    def run_live(self, routes, options=()):
        self.hal = Mock()
        self.hal.route.side_effect = routes
        self.sleep = Mock()
        with (
            patch.dict(sys.modules, {"sounddevice": self.sd}),
            patch.object(audio, "CoreAudio", return_value=self.hal),
            patch.object(audio.time, "sleep", self.sleep),
            patch("builtins.print"),
        ):
            voice.live(self.session, self.out, self.policy, args_for(options))

    def test_duplex_changes_on_each_side_and_rebuilds_echo(self):
        streams = [Mock(active=True) for _ in range(3)]
        history, tts = self.session.input, self.session.tts
        events = []
        self.sd._terminate.side_effect = lambda: events.append("refresh")
        for stream in streams:
            stream.abort.side_effect = lambda: events.append("abort")
            stream.close.side_effect = lambda: events.append("close")
        self.sd.Stream.side_effect = streams

        def routes():
            yield (5, 6)
            self.sd.default.device[1] = 1
            yield (5, 7)
            yield (5, 7)
            self.sd.default.device[0] = 1
            yield (8, 7)
            yield (8, 7)
            yield (8, 7)

        with self.assertRaises(KeyboardInterrupt):
            self.run_live(routes())
        self.assertEqual(events, ["refresh", "abort", "close"] * 3)
        calls = self.sd.Stream.call_args_list
        self.assertEqual([c.kwargs["device"] for c in calls], [(0, 0), (0, 1), (1, 1)])
        self.assertEqual([c.kwargs["blocksize"] for c in calls], [441, 441, 441])
        processors = [c.kwargs["callback"].__self__.mic.processor for c in calls]
        self.assertEqual(len(set(map(id, processors))), 3)
        self.assertIs(self.session.input, history)
        self.assertIs(self.session.tts, tts)
        self.assertEqual(self.session.atd.reset.call_count, 2)
        self.assertFalse(self.session.preroll)
        self.assertFalse(self.session.listening)
        self.session.advance.assert_called_once()

    def test_split_stream_cleanup_when_capture_fails_to_start(self):
        outputs = [Mock(active=True), Mock(active=True)]
        inputs = [Mock(active=True), Mock(active=True)]
        inputs[0].start.side_effect = DriverError("-50")
        self.sd.OutputStream.side_effect = outputs
        self.sd.InputStream.side_effect = inputs
        with self.assertRaises(KeyboardInterrupt):
            self.run_live([(1, 2)] * 3, ["--no-aec"])
        self.sd.Stream.assert_not_called()
        self.assertEqual(
            [c.kwargs["blocksize"] for c in self.sd.OutputStream.call_args_list],
            [441, 441],
        )
        self.assertEqual(
            [c.kwargs["blocksize"] for c in self.sd.InputStream.call_args_list],
            [160, 160],
        )
        for stream in outputs + inputs:
            stream.close.assert_called_once()
        for stream in outputs:
            stream.abort.assert_called_once()
        self.session.atd.reset.assert_not_called()
        self.sleep.assert_called_once_with(0.4)

    def test_wait_for_default_then_recover_from_inactive_stream(self):
        self.sd.Stream.side_effect = [Mock(active=False), Mock(active=True)]
        with self.assertRaises(KeyboardInterrupt):
            self.run_live([audio.AudioLost("missing")] * 6 + [(2, 3)] * 4)
        self.assertEqual(
            [c.args[0] for c in self.sleep.call_args_list],
            [0.4, 0.8, 1.6, 3.2, 5, 5, 5],
        )
        self.session.atd.reset.assert_called_once()
        self.session.advance.assert_called_once()

    def test_overflow_reopens_without_swallowing_model_errors(self):
        self.sd.Stream.side_effect = [Mock(active=True), Mock(active=True)]
        self.session.advance.side_effect = BufferError("model error")
        with patch.object(EchoInput, "take", side_effect=[BufferError(), None]):
            with self.assertRaisesRegex(BufferError, "model error"):
                self.run_live([(3, 4)] * 4)
        self.session.atd.reset.assert_called_once()
        self.assertEqual(self.sd.Stream.call_count, 2)

    def test_pinned_input_follows_name_only_not_index_or_system(self):
        args = args_for(["--input-device", "0"])
        hal = audio.CoreAudio.__new__(audio.CoreAudio)
        hal.default = Mock(return_value=10)
        self.assertEqual(hal.route(args), (None, 10))
        hal.default.assert_called_once_with(b"dOut")
        pins = {}
        self.assertEqual(audio.resolve(self.sd, args, pins)[0], (0, 0))
        devices = self.sd.query_devices.return_value
        devices.reverse()
        self.assertEqual(audio.resolve(self.sd, args, pins)[0], (1, 0))
        devices.pop()
        with self.assertRaises(audio.AudioLost):
            audio.resolve(self.sd, args, pins)
        with self.assertRaises(ValueError):
            audio.resolve(self.sd, args_for(["--input-device", "40"]), {})

    def test_watchdog_ignores_silence_and_detects_stalled_callbacks(self):
        io = audio.AudioIO(self.out, EchoInput)
        status = NS(input_underflow=False, input_overflow=False, output_underflow=False)
        clock = NS(inputBufferAdcTime=1.0, currentTime=1.0, outputBufferDacTime=1.02)
        zeros = np.zeros((BLOCK, 1), dtype="f")
        with ExitStack() as stack:
            io.open(self.sd, stack, (0, 0))
            for t in range(10):
                with patch.object(audio.time, "monotonic", return_value=t):
                    io.both(zeros, zeros.copy(), BLOCK, clock, status)
                io.check(t)
            status.input_underflow = True
            with patch.object(audio.time, "monotonic", return_value=12):
                io.both(zeros, zeros.copy(), BLOCK, clock, status)
            with self.assertRaisesRegex(audio.AudioLost, "麦克风"):
                io.check(12)
            io.last_in = 15
            with self.assertRaisesRegex(audio.AudioLost, "播放"):
                io.check(15)

    def test_real_fish_session_stops_at_last_played_phrase(self):
        # Use the installed session logic with GPU imports stubbed on headless hosts.
        from importlib.util import find_spec, module_from_spec, spec_from_file_location
        from pathlib import Path
        from types import ModuleType
        from unittest.mock import MagicMock

        source = Path(find_spec("mlx_audio").origin).parent / "sts/fish_realtime.py"
        spec = spec_from_file_location("fish_realtime", source)
        rt = module_from_spec(spec)
        with patch.dict(
            sys.modules,
            {
                "mlx": ModuleType("mlx"),
                "mlx.core": ModuleType("mlx.core"),
                "mlx_audio.vad.models.fish_atd.decode": MagicMock(),
            },
        ):
            spec.loader.exec_module(rt)
        session = rt.FishSession(Mock(), Mock(), Mock(), self.out)
        before = session.input
        draft = session.reply = Mock()
        session.listening = True
        audio.interrupt(session, self.out, self.policy)
        draft.cancel.assert_called_once()
        draft.next_turn.assert_not_called()
        self.assertIs(session.input, before)

        session.playing = True
        reply = session.reply = Mock()
        speech = session.speech = Mock()
        session.phrases.extend([(100, "已播放。"), (200, "未播放。")])
        self.out.enqueue(np.ones(200, "f"))
        self.out.commit()
        self.out.seal()
        self.out.pull(np.zeros(100, "f"))
        self.policy.last_commit = 123
        with patch("builtins.print"):
            audio.interrupt(session, self.out, self.policy)
        speech.close.assert_called_once()
        reply.cancel.assert_called_once()
        reply.next_turn.assert_called_once_with("已播放。")
        self.assertIs(session.input, reply.next_turn.return_value)
        self.assertEqual(self.out.pending, 0)
        self.assertIsNone(self.policy.last_commit)
        self.assertIsNone(session.reply)
        self.assertEqual(self.policy.interrupts, 1)
