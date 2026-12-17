"""No microphone, model, Metal, network or access to the real target needed."""

from pathlib import Path
from types import SimpleNamespace
import hashlib
import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from engines import assets
import bootstrap
from audio.runtime import AudioOut, Mic, Policy, PhraseCache, first_phrase
from voice import usable


class SoundTests(unittest.TestCase):
    def test_draft_is_inaudible_and_rollback_discards(self):
        out = AudioOut(0.2, 100)
        out.enqueue(np.ones(26))
        self.assertTrue(out.buffered)
        frame = np.empty(10)
        self.assertEqual(out.pull(frame), 0)
        self.assertFalse(frame.any())
        self.assertEqual(out.reset(), 0)
        out.commit()
        out.enqueue(np.full(20, 0.25))
        self.assertEqual(out.pull(frame), 10)
        np.testing.assert_allclose(frame, 0.25)
        self.assertEqual(out.reset(), 10)
        self.assertEqual(out.pull(frame), 0)
        self.assertFalse(frame.any())

    def test_delayed_dac_interrupt(self):
        out = AudioOut(0.1, rate=100)
        with patch("time.monotonic", return_value=1.0) as now:
            out.commit()
            out.enqueue(np.ones(25))
            out.seal()
            out.pull(np.zeros(10), delay=0.15)
            out.pull(np.zeros(15), delay=0.25)
            self.assertFalse(out.drained)
            now.return_value = 1.3
            self.assertEqual(out.reset(), 10)
            self.assertFalse(out.in_flight)
            out.commit()
            out.enqueue(np.ones(5))
            out.seal()
            out.pull(np.zeros(5), delay=0.15)
            self.assertFalse(out.drained)
            now.return_value = 2
            self.assertTrue(out.drained)
            self.assertEqual(out.reset(), 5)

    def test_short_final_and_fifo(self):
        out = AudioOut(0.25, 100)
        out.enqueue([0.1, 0.2])
        out.commit()
        front = np.empty(3)
        self.assertEqual(out.pull(front), 0)
        out.enqueue([0.3, 0.4])
        out.seal()
        self.assertEqual(out.pull(front), 3)
        np.testing.assert_allclose(front, [0.1, 0.2, 0.3])
        self.assertFalse(out.drained)
        self.assertEqual(out.pull(front), 1)
        np.testing.assert_allclose(front, [0.4, 0, 0])
        self.assertTrue(out.drained)

    def test_starvation(self):
        out = AudioOut(0.1, 100)
        out.commit()
        out.enqueue([0.5] * 10)
        out.pull(np.zeros(12))
        self.assertEqual(out.underflows, 1)
        self.assertGreater(out.target, 0.1)
        out.reset()
        with self.assertRaises(BufferError):
            out.enqueue([0.2] * 601)

    def test_real_mic_chunk_boundaries(self):
        mic = Mic()
        status = SimpleNamespace(input_overflow=False)
        for n in range(33):
            mic.receive(
                np.arange(n * 320, (n + 1) * 320, dtype=np.float32)[:, None],
                320,
                None,
                status,
            )
        np.testing.assert_equal(mic.take(5360), np.arange(5360))
        np.testing.assert_equal(mic.take(5120), np.arange(5360, 10480))
        self.assertIsNone(mic.take(5120))
        status.input_overflow = True
        mic.receive(np.zeros((320, 1)), 320, None, status)
        with self.assertRaises(BufferError):
            mic.take(5120)

    def test_bad_samples(self):
        with self.assertRaises(ValueError):
            AudioOut(0.2).enqueue([float("nan")])

    def test_draft_accept_and_barge_in(self):
        class Stub:
            playing = False
            reply = None

            def feed(self, event):
                if event == "pause" and self.eager:
                    self.reply = object()
                if event == "finish":
                    self.playing = True
                if event == "resume":
                    self.reply = None
                    self.playing = False

        state = Stub()
        p = Policy()
        for word in ("pause", "finish", "resume"):
            p.feed(state, word)
        self.assertEqual((p.proposed, p.accepted, p.interrupts), (1, 1, 1))
        for _ in range(3):
            p.feed(state, "pause")
            p.feed(state, "resume")
        self.assertEqual((p.discarded, p.cooldown), (3, 2))
        p.feed(state, "pause")
        self.assertIsNone(state.reply)
        p.feed(state, "finish")
        self.assertEqual(p.cooldown, 1)

    def test_lru_and_cancel(self):
        made = []

        def synth(text):
            made.append(text)
            for last in (False, True):
                yield SimpleNamespace(audio=np.ones(2), is_final_chunk=last)

        cache = PhraseCache(32)
        draft = cache.play("不完整", synth)
        next(draft)
        draft.close()
        self.assertFalse(cache.values)
        for phrase in ("甲", "乙", "甲", "丙"):
            frames = list(cache.play(phrase, synth))
            self.assertTrue(frames[-1].is_final_chunk)
        self.assertEqual(list(cache.values), ["甲", "丙"])
        self.assertEqual(cache.size, 32)
        self.assertEqual(cache.hits, 1)
        self.assertEqual(made, ["不完整", "甲", "乙", "丙"])
        self.assertFalse(PhraseCache().values)

    def test_first_phrase_clause_and_sentence_edges(self):
        self.assertEqual(first_phrase("好的，", False), "")
        self.assertEqual(first_phrase("好的，没问题，我来帮你", False), "好的，没问题，")
        self.assertEqual(
            first_phrase("四十二。如果你还想知道更多，我可以补充。", False),
            "四十二。",
        )
        self.assertEqual(first_phrase("It is 1,000 today", False), "")
        self.assertEqual(first_phrase("Meet at 10:30 sharp", False), "")
        self.assertEqual(first_phrase("Actually, we can start now", False), "Actually,")
        self.assertEqual(first_phrase("短句没有标点", True), "短句没有标点")
        long_text = "word " * 30
        out = first_phrase(long_text, False)
        self.assertLessEqual(len(out), 120)
        self.assertTrue(out.startswith("word "))

    def test_ssd_phrase_cache_persistence_isolation_eviction_and_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "phrases"
            cache_dir.mkdir()
            stale = cache_dir / ".tmp-abandoned.npy"
            stale.write_bytes(b"stale")

            calls = []

            def synth(text):
                calls.append(text)
                yield SimpleNamespace(audio=np.arange(6, dtype=np.float32), is_final_chunk=False)
                yield SimpleNamespace(audio=np.arange(6, 10, dtype=np.float32), is_final_chunk=True)

            c1 = PhraseCache(
                24 * 1024**2,
                directory=cache_dir,
                disk_budget=64 * 1024**2,
                namespace="ns1",
                chunk_samples=4,
            )
            self.assertFalse(stale.exists())
            draft = c1.play("取消短句", synth)
            next(draft)
            draft.close()
            self.assertEqual(list(cache_dir.glob("*.npy")), [])

            out1 = list(c1.play("你好世界", synth))
            self.assertEqual(len(out1), 2)
            self.assertEqual(len(list(cache_dir.glob("*.npy"))), 1)

            c2 = PhraseCache(
                24 * 1024**2,
                directory=cache_dir,
                disk_budget=64 * 1024**2,
                namespace="ns1",
                chunk_samples=4,
            )
            out2 = list(c2.play("你好世界", synth))
            self.assertEqual(calls, ["取消短句", "你好世界"])
            self.assertEqual((c2.hits, c2.ssd_hits), (1, 1))
            self.assertEqual([x.audio.size for x in out2], [4, 4, 2])
            self.assertTrue(out2[-1].is_final_chunk)
            self.assertFalse(out2[0].audio.flags.writeable)
            np.testing.assert_equal(
                np.concatenate([x.audio for x in out2]),
                np.arange(10, dtype=np.float32),
            )

            c_other = PhraseCache(
                24 * 1024**2,
                directory=cache_dir,
                disk_budget=64 * 1024**2,
                namespace="ns2",
                chunk_samples=4,
            )
            list(c_other.play("你好世界", synth))
            self.assertEqual(c_other.ssd_hits, 0)
            self.assertEqual(len(calls), 3)

            target = c2._disk_path("你好世界")
            target.write_bytes(b"corrupt")
            c3 = PhraseCache(
                24 * 1024**2,
                directory=cache_dir,
                disk_budget=64 * 1024**2,
                namespace="ns1",
                chunk_samples=4,
            )
            list(c3.play("你好世界", synth))
            self.assertEqual(c3.ssd_hits, 0)
            self.assertEqual(len(calls), 4)
            self.assertTrue(target.is_file())

            evict_dir = root / "evict"
            c_small = PhraseCache(
                24 * 1024**2,
                directory=evict_dir,
                disk_budget=500,
                namespace="ev",
                chunk_samples=4,
            )
            def single_chunk(_text):
                yield SimpleNamespace(audio=np.ones(20, np.float32), is_final_chunk=True)

            list(c_small.play("一", single_chunk))
            p1 = c_small._disk_path("一")
            os.utime(p1, (100, 100))
            list(c_small.play("二", single_chunk))
            p2 = c_small._disk_path("二")
            os.utime(p2, (200, 200))
            list(c_small.play("三", single_chunk))
            self.assertFalse(p1.exists())
            self.assertTrue(c_small._disk_path("三").exists())

            link_dir = root / "link_phrases"
            link_dir.symlink_to(cache_dir)
            c_sym = PhraseCache(directory=link_dir, namespace="ns1")
            self.assertIsNone(c_sym.directory)

    def test_draft_buffer_reaches_target_and_atd_only_timer(self):
        out = AudioOut(0.25, 100)
        out.enqueue(np.ones(20))
        self.assertFalse(out.buffered)
        out.enqueue(np.ones(5))
        self.assertTrue(out.buffered)
        out.commit()
        frame = np.empty(10)
        self.assertEqual(out.pull(frame), 10)

        class SlowThinkerFastAtd:
            playing = False
            reply = None
            last_atd_sec = None

            def feed(self, _pkt):
                self.last_atd_sec = 0.02

        p = Policy(enabled=True)
        with patch("time.monotonic", side_effect=[1.0, 1.5]):
            p.feed(SlowThinkerFastAtd(), "x")
        self.assertEqual(p.cooldown, 0)

        class SkippedAtdStale:
            playing = False
            reply = None
            last_atd_sec = 0.01

            def feed(self, _pkt):
                pass

        with patch("time.monotonic", side_effect=[1.0, 1.5]):
            p.feed(SkippedAtdStale(), "x")
        self.assertEqual(p.cooldown, 1)

        class SlowAtd:
            playing = False
            reply = None
            last_atd_sec = None

            def feed(self, _pkt):
                self.last_atd_sec = 0.35

        p2 = Policy(enabled=True)
        with patch("time.monotonic", side_effect=[1.0, 1.05]):
            p2.feed(SlowAtd(), "x")
        self.assertEqual(p2.cooldown, 1)

    def test_mic_event_wakeup(self):
        mic = Mic()
        status = SimpleNamespace(input_overflow=False)
        self.assertFalse(mic.ready.is_set())
        mic.receive(np.zeros((16, 1), dtype=np.float32), 16, None, status)
        self.assertTrue(mic.ready.is_set())
        mic.wait(0.01)
        self.assertFalse(mic.ready.is_set())

    def test_engine_caches_and_slicing_cpu(self):
        try:
            import mlx.core as mx
            import mlx.nn as nn
            from engines import atd as atd_engine
            from engines import s2 as s2_engine
            from engines import thinker_audio
        except ImportError:
            self.skipTest("MLX unavailable in sandbox")

        with mx.stream(mx.cpu):
            fk = atd_engine.FixedKVCache(capacity=16, step=16)
            k = mx.ones((1, 2, 8, 4), dtype=mx.float32)
            v = mx.full((1, 2, 8, 4), 2.0, dtype=mx.float32)
            ko, vo = fk.update_and_fetch(k, v)
            self.assertEqual(ko.shape, (1, 2, 8, 4))
            self.assertEqual(fk.offset, 8)
            self.assertEqual(fk.keys.shape[2], 16)

            rc = thinker_audio.FastRotatingKVCache(max_size=12)
            for step in range(4):
                kc = mx.full((1, 1, 5, 4), float(step), dtype=mx.float32)
                ko, _ = rc.update_and_fetch(kc, kc)
            self.assertEqual(rc.offset, 20)
            self.assertEqual(ko.shape[2], 16)

            emb = nn.Embedding(32, 32)
            qemb = emb.to_quantized(group_size=32, bits=8, mode="affine")
            head = s2_engine.build_sliced_semantic_head(qemb, 3, 10, 17)
            x = mx.ones((1, 1, 32), dtype=mx.float32)
            full_logits = qemb.as_linear(x)
            sliced = head(x)
            expected = mx.concatenate(
                [full_logits[..., 3:4], full_logits[..., 10:18]], axis=-1
            )
            mx.eval(sliced, expected)
            self.assertAlmostEqual(
                float(mx.max(mx.abs(sliced - expected)).item()), 0.0, places=5
            )

            from mlx_audio.lm.models.cache import KVCache

            pc = s2_engine.S2PrefixKVCache(max_entries=2, max_bytes=1024 * 1024)
            prompt = np.arange(11 * 12, dtype=np.int32).reshape(11, 12)
            orig_cache = [KVCache()]
            orig_cache[0].update_and_fetch(
                mx.ones((1, 1, 12, 4), dtype=mx.float32),
                mx.full((1, 1, 12, 4), 3.0, dtype=mx.float32),
            )
            pc.store(prompt, orig_cache, 8)
            cloned, matched = pc.match_and_clone(prompt)
            self.assertEqual(matched, 8)
            cloned[0].update_and_fetch(
                mx.full((1, 1, 2, 4), 9.0, dtype=mx.float32),
                mx.full((1, 1, 2, 4), 9.0, dtype=mx.float32),
            )
            cloned2, matched2 = pc.match_and_clone(prompt)
            self.assertEqual(matched2, 8)
            mx.eval(cloned2[0].keys, cloned2[0].values)
            self.assertAlmostEqual(float(mx.max(cloned2[0].keys[:, :, :8, :]).item()), 1.0)

    def test_gdn_rollback_and_mtp_speculative_parity_cpu(self):
        try:
            import mlx.core as mx
            from mlx_audio.lm.models.qwen3_5 import TextModel, TextModelArgs
            from engines import mtp_weights
            from engines import thinker as thinker_engine
        except ImportError:
            self.skipTest("MLX unavailable in sandbox")

        with mx.stream(mx.cpu):
            mx.random.seed(42)
            args = TextModelArgs(
                model_type="qwen3_5",
                hidden_size=64,
                num_hidden_layers=4,
                intermediate_size=128,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=32,
                linear_num_value_heads=2,
                linear_num_key_heads=2,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
                linear_conv_kernel_dim=4,
                full_attention_interval=4,
                num_experts=4,
                num_experts_per_tok=2,
                moe_intermediate_size=32,
                shared_expert_intermediate_size=32,
                vocab_size=128,
                tie_word_embeddings=False,
            )
            lm = TextModel(args)
            mx.eval(lm.parameters())
            thinker_engine._optimize_language_model(lm)
            lm._eos_token_id = 127

            prompt = mx.array([1, 2, 3, 4, 5, 6], dtype=mx.int32)
            cand = mx.array([7, 8, 9, 10], dtype=mx.int32)
            T = int(cand.shape[0])
            verify_fn = thinker_engine._get_compiled_verify_step(lm, T)
            self.assertIsNotNone(verify_fn)

            for keep in (1, 2, 3, 4):
                rejected = T - keep
                c_ref = lm.make_cache()
                lm.model(prompt[None], cache=c_ref)
                lm.model(cand[:keep][None], cache=c_ref)
                mx.eval([c.state for c in c_ref])

                c_spec = lm.make_cache()
                lm.model(prompt[None], cache=c_spec)
                mx.eval([c.state for c in c_spec])
                h_ver, preds, eval_list = verify_fn(cand, c_spec)
                mx.eval(h_ver, preds, *eval_list)
                thinker_engine.finish_verification(
                    lm.layers, c_spec, keep=keep, rejected=rejected
                )

                for i, lyr in enumerate(lm.layers):
                    if lyr.is_linear:
                        self.assertIsNone(c_spec[i].conv_input)
                        self.assertIsNone(c_spec[i].gdn_inputs)
                        diff0 = float(mx.max(mx.abs(c_spec[i][0] - c_ref[i][0])).item())
                        diff1 = float(mx.max(mx.abs(c_spec[i][1] - c_ref[i][1])).item())
                        self.assertLessEqual(diff0, 1e-5, f"layer {i} keep={keep} conv_state")
                        self.assertLessEqual(diff1, 1e-5, f"layer {i} keep={keep} rec_state")
                    else:
                        self.assertEqual(c_spec[i].offset, c_ref[i].offset)
                        k_spec, v_spec = c_spec[i].state
                        k_ref, v_ref = c_ref[i].state
                        self.assertLessEqual(
                            float(mx.max(mx.abs(k_spec - k_ref)).item()), 1e-5
                        )
                        self.assertLessEqual(
                            float(mx.max(mx.abs(v_spec - v_ref)).item()), 1e-5
                        )

            mtp = thinker_engine.ThinkerMTP(args)
            mx.eval(mtp.parameters())
            thinker_engine._optimize_mtp_module(mtp)
            lm.mtp = mtp
            lm._mtp_draft_k = 3

            from mlx_audio.lm.models.cache import KVCache

            e_test = mx.random.normal((1, 2, args.hidden_size))
            h_test = mx.random.normal((1, 2, args.hidden_size))
            kc_full, kc_last = KVCache(), KVCache()
            out_full = mtp(e_test, h_test, kc_full, last_only=False)[:, -1:, :]
            out_last = mtp(e_test, h_test, kc_last, last_only=True)
            mx.eval(out_full, out_last, kc_full.state, kc_last.state)
            self.assertLessEqual(float(mx.max(mx.abs(out_full - out_last)).item()), 1e-5)
            self.assertEqual(kc_full.offset, kc_last.offset)
            self.assertLessEqual(
                float(mx.max(mx.abs(kc_full.state[0] - kc_last.state[0])).item()), 1e-5
            )
            self.assertLessEqual(
                float(mx.max(mx.abs(kc_full.state[1] - kc_last.state[1])).item()), 1e-5
            )

            ref_toks = [
                t
                for t, _ in thinker_engine.fast_generate_step(
                    prompt, lm, prompt_cache=lm.make_cache(), max_tokens=16
                )
            ]
            spec_toks = [
                t
                for t, _ in thinker_engine.speculative_generate_step(
                    prompt, lm, prompt_cache=lm.make_cache(), max_tokens=16, num_draft_tokens=3
                )
            ]
            self.assertEqual(spec_toks, ref_toks)
            self.assertGreater(lm._last_mtp_stats["verification_steps"], 0)

            raw = {f"mtp.{k}": mx.full((4,), -0.5, dtype=mx.bfloat16) for k in mtp_weights.MTP_NORM_KEYS}
            raw["mtp.fc.weight"] = mx.zeros((4, 8), dtype=mx.bfloat16)
            for idx in range(mtp_weights.EXPECTED_EXPERTS):
                raw[f"mtp.layers.0.mlp.experts.{idx}.gate_proj.weight"] = mx.full((2, 4), idx, dtype=mx.bfloat16)
                raw[f"mtp.layers.0.mlp.experts.{idx}.up_proj.weight"] = mx.full((2, 4), idx, dtype=mx.bfloat16)
                raw[f"mtp.layers.0.mlp.experts.{idx}.down_proj.weight"] = mx.full((4, 2), idx, dtype=mx.bfloat16)
            sanitized = mtp_weights.sanitize_mtp_weights(raw)
            mx.eval(sanitized)
            for k in mtp_weights.MTP_NORM_KEYS:
                self.assertAlmostEqual(float(sanitized[k][0].item()), 0.5, places=3)
            self.assertEqual(
                sanitized["layers.0.mlp.switch_mlp.gate_proj.weight"].shape, (256, 2, 4)
            )
            self.assertEqual(
                sanitized["layers.0.mlp.switch_mlp.down_proj.weight"].shape, (256, 4, 2)
            )

    def test_ref_audio_path_loaded_before_session(self):
        import sys
        import voice

        loaded = []

        class FakeSession:
            seed = None

            def __init__(self, *models, ref_audio=None, ref_text=None, **kw):
                loaded.append((ref_audio, ref_text))
                self.atd = SimpleNamespace(
                    step=lambda *a, **k: None,
                    model=SimpleNamespace(
                        create_streaming_session=lambda: SimpleNamespace(
                            samples_needed=4, step=lambda *a, **k: None
                        )
                    ),
                )
                self.input = SimpleNamespace(
                    model=SimpleNamespace(
                        create_streaming_session=lambda **k: SimpleNamespace(
                            feed=lambda *a: None,
                            draft=lambda: SimpleNamespace(
                                step=lambda **k: [], cancel=lambda: None
                            ),
                        )
                    )
                )

            def _synthesize(self, text):
                yield SimpleNamespace(audio=np.zeros(4, dtype=np.float32))

        fake_rt = SimpleNamespace(FishSession=FakeSession)
        fake_utils = SimpleNamespace(
            load_audio=lambda p, sample_rate: np.ones(sample_rate, dtype=np.float32)
        )
        fake_mx = SimpleNamespace(eval=lambda *a: None)
        fake_atd_eng = SimpleNamespace(warm_preroll=lambda m: None)
        args = SimpleNamespace(
            ref_audio="/tmp/fake.wav",
            ref_text="hi",
            no_eager=False,
            no_ssd=True,
        )
        models = (None, None, SimpleNamespace(sample_rate=44100))
        with patch.dict(
            sys.modules,
            {
                "mlx_audio.sts.fish_realtime": fake_rt,
                "mlx_audio.utils": fake_utils,
                "mlx.core": fake_mx,
                "engines.atd": fake_atd_eng,
            },
        ):
            voice.session_for(models, AudioOut(0.1), args)
        self.assertEqual(len(loaded), 1)
        self.assertIsInstance(loaded[0][0], np.ndarray)
        self.assertEqual(loaded[0][0].shape, (44100,))
        self.assertEqual(loaded[0][1], "hi")

    def test_local_session_first_phrase_only_on_phrase_zero(self):
        import sys
        import voice

        synth_calls = []
        super_calls = []

        class FakeSession:
            seed = None

            def __init__(self, *models, **kw):
                self.output = models[3]
                self.atd = SimpleNamespace(
                    step=lambda *a, **k: None,
                    model=SimpleNamespace(
                        create_streaming_session=lambda: SimpleNamespace(
                            samples_needed=4, step=lambda *a, **k: None
                        )
                    ),
                )
                self.input = SimpleNamespace(
                    model=SimpleNamespace(
                        create_streaming_session=lambda **k: SimpleNamespace(
                            feed=lambda *a: None,
                            draft=lambda: SimpleNamespace(
                                step=lambda **k: [], cancel=lambda: None
                            ),
                        )
                    )
                )
                self.reply = SimpleNamespace(done=False, step=lambda **k: [])
                self.speech = None
                self.phrases = []
                self.text = ""
                self.playing = False
                self.listening = False
                self.current_phrase = ""

            def _synthesize(self, text):
                synth_calls.append(text)
                yield SimpleNamespace(audio=np.ones(4, dtype=np.float32), is_final_chunk=True)

            def advance(self):
                super_calls.append(self.text)
                return False

        fake_rt = SimpleNamespace(FishSession=FakeSession)
        fake_mx = SimpleNamespace(eval=lambda *a: None)
        fake_atd_eng = SimpleNamespace(warm_preroll=lambda m: None)
        args = SimpleNamespace(ref_audio=None, ref_text=None, no_eager=False, no_ssd=True)
        models = (None, None, SimpleNamespace(sample_rate=44100))
        with patch.dict(
            sys.modules,
            {
                "mlx_audio.sts.fish_realtime": fake_rt,
                "mlx.core": fake_mx,
                "engines.atd": fake_atd_eng,
            },
        ):
            session = voice.session_for(models, AudioOut(0.09), args)

        synth_calls.clear()
        session.text = "故宫是皇家宫殿，也是木质古建筑，非常壮观。"
        self.assertTrue(session.advance())
        self.assertEqual(session.current_phrase, "故宫是皇家宫殿，")
        next(session.speech)
        self.assertEqual(synth_calls, ["故宫是皇家宫殿，"])
        self.assertEqual(session.text, "也是木质古建筑，非常壮观。")
        self.assertEqual(super_calls, [])

        session.speech.close()
        session.speech = None
        session.phrases.append((4, "故宫是皇家宫殿，"))
        self.assertFalse(session.advance())
        self.assertEqual(super_calls, ["也是木质古建筑，非常壮观。"])


class InstallTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

    def test_stage_twice_and_protect_edits(self):
        dst = self.base / "Documents/realtime_voice"
        bootstrap.stage(bootstrap.SOURCE, dst)
        bootstrap.stage(bootstrap.SOURCE, dst)
        self.assertTrue(os.access(dst / "Start.command", os.X_OK))
        (dst / "README.md").write_text("local")
        with self.assertRaises(RuntimeError):
            bootstrap.stage(bootstrap.SOURCE, dst)
        self.assertEqual((dst / "README.md").read_text(), "local")

    def test_preloaded_reuse_is_atomic(self):
        from engines.staging import install_tree

        source = self.base / "staged"
        source.mkdir()
        target = self.base / "Documents" / "realtime_voice" / "models"
        (source / "model.safetensors").write_bytes(b"abc")
        (source / "config.json").write_text("{}")
        recorded = {p.name: assets.stamp(p) for p in source.iterdir()}
        with self.assertRaises(ValueError):
            install_tree(source, target, dict(recorded, invalid=[3, 1]), [])
        self.assertFalse(target.exists())
        self.assertTrue(install_tree(source, target, recorded, []))
        self.assertTrue(
            (source / "model.safetensors").samefile(target / "model.safetensors")
        )
        self.assertFalse((source / "config.json").samefile(target / "config.json"))
        self.assertFalse(install_tree(source, target, recorded, []))
        (source / "model.safetensors").unlink()
        self.assertEqual((target / "model.safetensors").read_bytes(), b"abc")

    def test_symlink_protection(self):
        (self.base / "engines").mkdir()
        (self.base / "engines" / "assets.py").symlink_to(self.base / "missing")
        with self.assertRaises(RuntimeError):
            bootstrap.stage(bootstrap.SOURCE, self.base)

    def test_first_install_launcher(self):
        env = dict(os.environ, HOME=str(self.base))
        result = subprocess.run(
            ["/bin/zsh", str(bootstrap.SOURCE / "Start.command"), "--stage-only"],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        target = self.base / "Documents/realtime_voice"
        self.assertEqual({str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()}, set(bootstrap.FILES))
        offline = subprocess.run(
            [str(target / "Start.command"), "--offline"],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertNotEqual(offline.returncode, 0)
        self.assertIn("离线环境", offline.stderr)

    def test_compact_model_requires_correct_bits(self):
        from voice import compact_model

        src = self.base / "thinker"
        src.mkdir()
        self.assertFalse(compact_model(src))
        assets.write_json(
            self.base / "revisions.json",
            dict(thinker=dict(local_conversion="mlx-affine-4-g64")),
        )
        with self.assertRaises(RuntimeError):
            compact_model(src)
        assets.write_json(
            src / "config.json", dict(quantization=dict(bits=4, group_size=64))
        )
        self.assertTrue(compact_model(src))

    def test_cache_revision_and_damage(self):
        f = self.base / "model.safetensors"
        f.write_bytes(b"xyz")
        assets.write_json(
            self.base / "complete.json", dict(key="x", files={f.name: assets.stamp(f)})
        )
        self.assertTrue(usable(self.base, "x"))
        self.assertFalse(usable(self.base, "y"))
        f.write_bytes(b"")
        self.assertFalse(usable(self.base, "x"))

    def test_bundle_install_offline_and_repair(self):
        from engines.mtp_weights import mtp_cache_key, mtp_cache_usable
        root = self.base / "models"
        spec = [3, hashlib.sha256(b"abc").hexdigest()]
        files = {f"{name}/data": spec for name in (*assets.REPOS, "thinker-mtp")}
        assets.write_json(self.base / "weights.json", dict(repo=assets.BUNDLE, files=files))

        def fetch(repo, name, *, local_dir, revision, force_download):
            self.assertEqual(repo, assets.BUNDLE)
            self.assertIn(name.replace("--", "/"), files)
            local_dir.mkdir(exist_ok=True)
            dest = local_dir / name
            dest.write_bytes(b"abc")
            return dest

        free = SimpleNamespace(free=100 * assets.GIB)
        with patch("huggingface_hub.hf_hub_download", side_effect=fetch) as download, patch(
            "shutil.disk_usage", return_value=free
        ):
            assets.prepare(root)
            assets.prepare(root, offline=True)
            self.assertEqual(download.call_count, 4)
            self.assertTrue(mtp_cache_usable(root / "thinker-mtp", mtp_cache_key()))
            damaged = root / "s2/data"
            damaged.write_bytes(b"bad")
            os.utime(damaged, (1, 1))
            with self.assertRaises(RuntimeError):
                assets.prepare(root, offline=True)
            assets.prepare(root)
            self.assertEqual(download.call_count, 5)
            self.assertEqual(damaged.read_bytes(), b"abc")

    def test_offline_integrity(self):
        with self.assertRaises(RuntimeError):
            assets.prepare(root=self.base, offline=True)
        plan = {}
        sha = hashlib.sha256(b"123").hexdigest()
        for name, (repo, rev) in assets.REPOS.items():
            (self.base / name).mkdir()
            (self.base / name / "model.safetensors").write_bytes(b"123")
            plan[name] = dict(
                repo=repo, rev=rev or "mock", files={"model.safetensors": [3, sha]}
            )
        assets.write_json(self.base / "revisions.json", plan)
        assets.prepare(root=self.base, offline=True)
        assets.prepare(root=self.base, offline=True)
        f = self.base / "s2/model.safetensors"
        f.write_bytes(b"012")
        os.utime(f, (1, 1))
        with self.assertRaises(RuntimeError):
            assets.prepare(root=self.base, offline=True)

    def test_hub_keep_only_data_and_guard_free_space(self):
        def info(repo, revision, files_metadata):
            def entry(name):
                return SimpleNamespace(
                    rfilename=name, size=20, lfs=SimpleNamespace(sha256="test")
                )

            return SimpleNamespace(
                sha=revision or "pinned",
                siblings=[
                    entry(x)
                    for x in (
                        "README.md",
                        "config.json",
                        "model.safetensors",
                        "codec.safetensors",
                        "unsafe.py",
                        "../other.json",
                        "model.bin",
                    )
                ],
            )

        plan = assets.manifest(SimpleNamespace(model_info=info))
        self.assertEqual(
            set(plan["s2"]["files"]),
            {"README.md", "config.json", "model.safetensors", "codec.safetensors"},
        )
        assets.write_json(self.base / "revisions.json", plan)
        with patch("shutil.disk_usage", return_value=SimpleNamespace(free=10)):
            with self.assertRaisesRegex(RuntimeError, "磁盘空间不足"):
                assets.prepare(root=self.base)


class IntegrationTests(unittest.TestCase):
    def test_automatic_test_question_fallback(self):
        import voice

        fake = SimpleNamespace(
            tts=SimpleNamespace(
                generate=lambda **kwargs: [
                    SimpleNamespace(audio=np.full(44100, 0.2, dtype=np.float32))
                ]
            )
        )
        with patch("subprocess.run", side_effect=OSError("mock speech unavailable")):
            audio = voice.test_question(fake)
        self.assertEqual(audio.shape, (16000,))
        self.assertAlmostEqual(float(np.mean(audio)), 0.2, places=3)

    def test_virtual_full_turn(self):
        from voice import smoke

        class Clock:
            now = 0.0

            def read(self):
                self.now += 0.002
                return self.now

        out = AudioOut(0.1)

        class Stub:
            atd = SimpleNamespace(samples_needed=5120)
            reply = None
            playing = False
            answered = False

            def feed(self, pcm):
                if not self.answered and pcm.any():
                    self.answered = True
                    self.reply = object()
                    self.playing = True
                    out.commit()
                    out.enqueue(np.full(22050, 0.1))
                    out.seal()

            def advance(self):
                if self.playing and out.drained:
                    self.playing = False
                    self.reply = None
                return False

        p = Policy()
        with (
            patch("voice.test_question", return_value=np.full(16000, 0.2)),
            patch("time.monotonic", side_effect=Clock().read),
            patch("time.sleep"),
        ):
            smoke(Stub(), out, p)
        self.assertEqual(p.commits, 1)
        self.assertEqual(len(p.ttfa), 1)
        self.assertEqual(out.played, 22050)

    def test_single_weight_repair(self):
        # A mock Hub tests local download, SHA256 and selective repair, with no external traffic.
        import sys

        fetched = []

        def download(repo, name, revision, local_dir, force_download):
            fetched.append((repo, force_download))
            local_dir.mkdir(exist_ok=True)
            (local_dir / name).write_bytes(b"abc")

        hub = SimpleNamespace(hf_hub_download=download)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {"huggingface_hub": hub}),
        ):
            root = Path(tmp)
            plan = {
                k: dict(
                    repo=repo,
                    rev=rev or "local",
                    files={
                        "model.safetensors": [3, hashlib.sha256(b"abc").hexdigest()]
                    },
                )
                for k, (repo, rev) in assets.REPOS.items()
            }
            assets.write_json(root / "revisions.json", plan)
            with patch(
                "shutil.disk_usage", return_value=SimpleNamespace(free=200 * assets.GIB)
            ):
                assets.prepare(root)
                (root / "s2" / "model.safetensors").write_bytes(b"x")
                assets.prepare(root)
            self.assertEqual(len(fetched), 4)
            self.assertEqual(fetched[-1], (assets.REPOS["s2"][0], True))
            assets.prepare(root, offline=True)


if __name__ == "__main__":
    unittest.main()
