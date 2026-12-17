"""Voice profile regression tests without a microphone, GPU or speaker."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

import bootstrap
import agent.controls as controls
import audio.voice_library as lib
from audio.runtime import PhraseCache


def wav(path, silent=False):
    data = np.zeros(16000, "<i2")
    if not silent:
        data[4000:5000] = np.random.default_rng(42).integers(-800, 800, 1000)
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        out.writeframes(data.tobytes())


def frames():
    yield NS(audio=np.array([0.0, 0.25, -0.4], np.float32), is_final_chunk=False)
    yield NS(audio=np.array([0.0, -0.15], np.float32), is_final_chunk=True)


class Voices(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.enterContext(patch.object(lib, "ROOT", self.folder / "voices"))
        self.enterContext(patch("builtins.print"))
        self.recording = self.folder / "sample test.wav"
        wav(self.recording)
        self.controls = controls.VoiceControls("off")
        self.controls.terminal = None
        self.session = NS(
            reply=None,
            playing=False,
            listening=False,
            reference=None,
            phrases_lru=PhraseCache(),
            tts=object(),
            input=object(),
        )

    def test_real_launcher_offline_crud(self):
        project = self.folder / 'isolated clone'
        bootstrap.stage(bootstrap.SOURCE, project)

        def start(*args, ok=True):
            result = subprocess.run(
                [str(project / "Start.command"), "--offline", *args],
                text=True,
                capture_output=True,
                env=dict(os.environ, HOME=str(self.folder)),
            )
            self.assertEqual(result.returncode == 0, ok, result.stderr)
            return result.stdout + result.stderr

        text = self.folder / "原文.txt"
        text.write_text("中文原文", encoding="utf-8-sig")
        params = (
            "--add-voice",
            "语音一",
            "--ref-audio",
            self.recording,
            "--ref-text-file",
            text,
        )
        start(*params)
        self.assertIn("已存在", start(*params, ok=False))
        start("--set-default-voice", "语音一")
        self.assertIn("默认音色 · 语音一", start("--list-voices"))
        folder = project / "voices/语音一"
        self.assertEqual((folder / "reference.txt").read_text().strip(), "中文原文")
        lib.validate(folder / "reference.wav")
        self.assertIn("找不到音色", start("--voice", "不存在", ok=False))
        start("--delete-voice", "语音一")
        self.assertIn("默认音色 · off", start("--list-voices"))
        self.assertTrue(self.recording.is_file())
        self.assertFalse(folder.exists())

    def test_legacy_override_and_preview_are_temporary(self):
        lib.add("one", self.recording, "A")
        lib.add("two", self.recording, "B")
        lib.remember("one")
        a = bootstrap.args_for([])
        self.assertEqual(lib.select_voice(a), "one")
        self.assertEqual(a.ref_text, "A")
        b = bootstrap.args_for(["--preview-voice", "two"])
        self.assertEqual(lib.select_voice(b), "two")
        self.assertEqual(b.ref_text, "B")
        c = bootstrap.args_for(["--ref-audio", str(self.recording), "--ref-text", "C"])
        self.assertIsNone(lib.select_voice(c))
        self.assertEqual(c.ref_text, "C")
        self.assertEqual(lib.default(), "one")

    def test_invalid_import_rolls_back_and_blocks_traversal(self):
        for bad in ["../models", "off", "x/y", "", ".", "-bad"]:
            with self.assertRaises(lib.VoiceError):
                lib.add(bad, self.recording, "text")
        wav(self.recording, silent=True)
        with self.assertRaises(lib.VoiceError):
            lib.add("empty", self.recording, "text")
        self.assertFalse(list(lib.root().iterdir()))
        (lib.root() / "linked").symlink_to(self.folder)
        with self.assertRaises(lib.VoiceError):
            lib.remove("linked")
        self.assertTrue(self.recording.exists())

    def test_delete_refuses_unrelated_files(self):
        lib.add("one", self.recording, "text")
        path, _ = lib.profile("one")
        path.with_name("other.txt").touch()
        with self.assertRaises(lib.VoiceError):
            lib.remove("one")
        self.assertTrue(path.is_file())

    def test_draft_and_interrupted_audio_never_saved(self):
        c = self.controls
        list(c.capture("draft", frames()))
        c.finish(False)
        with self.assertRaises(lib.VoiceError):
            c.save("draft")
        list(c.capture("spoken", frames()))
        c.finish(True)
        list(c.capture("cancelled", frames()))
        c.finish(False)
        c.command(self.session, "/save-voice 我的音色")
        path, text = lib.profile("我的音色")
        self.assertEqual(text, "spoken")
        with wave.open(str(path)) as f:
            self.assertEqual(f.getnframes(), 5)
        self.assertEqual(lib.default(), "off")

    def test_deferred_switch_and_prompt_cache(self):
        lib.add("one", self.recording, "text")
        c, s = self.controls, self.session
        history = s.input
        old = s.phrases_lru
        s.reply = object()
        with patch.object(controls, "encode", return_value=object()) as prepare:
            c.command(s, "/voice one")
            c.poll(s)
            prepare.assert_not_called()
            self.assertIs(s.phrases_lru, old)
            s.reply = None
            c.poll(s)
            self.assertIs(s.reference, prepare.return_value)
            self.assertIsNot(s.phrases_lru, old)
            self.assertEqual(lib.default(), "one")
            c.switch(s, "off")
            self.assertIsNone(s.reference)
            c.switch(s, "one")
            prepare.assert_called_once()
            self.assertIs(s.input, history)
            self.assertEqual(lib.default(), "one")

    def test_bad_switch_keeps_voice_and_cache(self):
        lib.add("broken", self.recording, "text")
        c, s = self.controls, self.session
        old = s.phrases_lru
        with patch.object(controls, "encode", side_effect=RuntimeError("codec")):
            c.command(s, "/voice broken")
            c.poll(s)
        self.assertIs(s.phrases_lru, old)
        self.assertIsNone(s.reference)
        self.assertEqual(lib.default(), "off")

    def test_synth_preview_uses_reference_and_selected_speaker(self):
        tts = Mock(sample_rate=44100)
        tts.generate.return_value = frames()
        sd = Mock()
        with (
            patch.dict(sys.modules, {"sounddevice": sd}),
            patch.object(controls, "encode") as encode,
        ):
            controls.preview(tts, NS(ref_audio="x", ref_text="y", output_device=7))
        self.assertIs(
            tts.generate.call_args.kwargs["reference_prompt"], encode.return_value
        )
        self.assertEqual(sd.play.call_args.kwargs["device"], 7)
        self.assertEqual(sd.play.call_args.args[0].size, 5)


if __name__ == "__main__":
    unittest.main()
