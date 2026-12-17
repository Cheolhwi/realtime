"""Regression tests for MemoryStore, spoken compaction hygiene, and MTP repeat penalties."""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import stat
import tempfile
import threading
import unittest
from unittest.mock import patch

from agent.context import (
    SPOKEN_COMPACTION_INSTRUCTION,
    ContextConfig,
    ContextManager,
    parse_spoken_summary,
)
from agent.memory import DEFAULT_MEMORY_DB_NAME, MemoryStore
from tools.manager import ToolError, ToolManager


class MemoryStoreTests(unittest.TestCase):
    def test_wal_permissions_symlink_guard_and_crud(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_path = root / "nested" / DEFAULT_MEMORY_DB_NAME

            store = MemoryStore(db_path)
            self.addCleanup(store.close)

            # Parent directory 0o700, SQLite file 0o600, journal_mode WAL.
            self.assertTrue(db_path.is_file())
            self.assertEqual(stat.S_IMODE(db_path.parent.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(db_path.stat().st_mode), 0o600)
            journal = store._conn.execute("PRAGMA journal_mode;").fetchone()[0]
            self.assertEqual(str(journal).lower(), "wal")

            # Empty record_turn / archive_episode are skipped cleanly.
            self.assertIsNone(store.record_turn("   ", tool_calls=[]))
            self.assertIsNone(store.archive_episode("   ", active_topic="", archived_topics="", facts=[]))

            # Turns CRUD + control/special token sanitization.
            turn_id = store.record_turn(
                "推荐去深水埗合益泰肠粉<|im_end|>，非常地道。",
                session_id="sess-01",
                turn_id=3,
                interrupted=False,
                tool_calls=[
                    {"name": "web_search", "status": "success", "digest": "合益泰肠粉推荐"},
                    {"name": ""},  # ignored
                ],
            )
            self.assertIsInstance(turn_id, int)
            self.assertGreater(turn_id, 0)

            # Episodes CRUD + fact deduplication + fallback summary.
            ep1 = store.archive_episode(
                "聊了北京国家版本馆预约流程与交通方式。",
                active_topic="北京国家版本馆",
                archived_topics="故宫午门路线",
                facts=["偏好公共交通", "偏好公共交通", "提前七天预约"],
                session_id="sess-01",
                turn_count=4,
            )
            ep2 = store.archive_episode(
                "",
                active_topic="香港美食",
                archived_topics="九龙城豆花",
                facts=[],
                session_id="sess-02",
                turn_count=6,
            )
            self.assertIsInstance(ep1, int)
            self.assertIsInstance(ep2, int)
            recent = store.recent_episodes(limit=5)
            self.assertEqual([e["id"] for e in recent], [ep2, ep1])
            self.assertEqual(recent[0]["summary"], "香港美食；九龙城豆花")
            self.assertEqual(recent[1]["facts"], ["偏好公共交通", "提前七天预约"])
            self.assertEqual(recent[1]["turn_count"], 4)

            # Facts CRUD: insert, upsert on conflict, list, dismiss by id and substring.
            f1 = store.save_fact("喜欢喝美式咖啡", kind="preference")
            self.assertEqual(f1["kind"], "preference")
            self.assertEqual(f1["status"], "active")
            f1_upd = store.save_fact("喜欢喝美式咖啡", kind="fact")
            self.assertEqual(f1_upd["id"], f1["id"])
            self.assertEqual(f1_upd["kind"], "fact")

            f2 = store.save_fact("不要再提哎哟喂", kind="dismissed_topic")
            f3 = store.save_fact("回答控制在两句话以内", kind="constraint")

            with self.assertRaises(ValueError):
                store.save_fact("bad kind", kind="unknown")
            with self.assertRaises(ValueError):
                store.save_fact("bad status", status="deleted")
            with self.assertRaises(ValueError):
                store.save_fact("   ")

            self.assertEqual(len(store.list_facts(status="active")), 3)
            self.assertEqual(store.dismiss_fact(f2["id"]), 1)
            self.assertEqual(store.dismiss_fact(f2["id"]), 0)
            self.assertEqual(store.dismiss_fact("美式咖啡"), 1)
            active = store.list_facts(status="active")
            self.assertEqual([f["id"] for f in active], [f3["id"]])
            dismissed = store.list_facts(status="dismissed")
            self.assertEqual({f["id"] for f in dismissed}, {f1["id"], f2["id"]})
            self.assertEqual(len(store.list_facts(status="all")), 3)

            # Sidecar WAL/SHM files (if present) also enforce 0o600.
            for sidecar in (Path(f"{db_path}-wal"), Path(f"{db_path}-shm")):
                if sidecar.exists():
                    self.assertEqual(stat.S_IMODE(sidecar.stat().st_mode), 0o600)

            st = store.stats()
            self.assertEqual(st["episodes"], 2)
            self.assertEqual(st["turns"], 1)
            self.assertEqual(st["active_facts"], 1)
            self.assertEqual(st["db_path"], DEFAULT_MEMORY_DB_NAME)

            # Symlink guard refuses symlinked DB targets and WAL/SHM sidecars.
            link = root / "link.sqlite"
            link.symlink_to(db_path)
            with self.assertRaises(ValueError):
                MemoryStore(link)

            sidecar_db = root / "sidecar_guard.sqlite"
            wal_link = Path(f"{sidecar_db}-wal")
            wal_link.symlink_to(db_path)
            with self.assertRaises(ValueError):
                MemoryStore(sidecar_db)

            # Lone UTF-16 surrogates do not crash SQLite UTF-8 encoding.
            self.assertEqual(store.search("测试\ud800词")["count"], 0)

            # Init failure closes underlying SQLite connection cleanly (no leak).
            corrupt_db = root / "corrupt.sqlite"
            corrupt_db.write_bytes(b"not a valid sqlite database header")
            with self.assertRaises(sqlite3.DatabaseError):
                MemoryStore(corrupt_db)

            # Operations on closed store raise RuntimeError.
            store.close()
            store.close()  # idempotent
            with self.assertRaises(RuntimeError):
                store.stats()

    def test_fts5_trigram_short_chinese_like_and_special_char_safety(self):
        with MemoryStore(":memory:") as store:
            store.archive_episode(
                "整理了中国国家版本馆北京总馆的预约方式和开放时间。",
                active_topic="国家版本馆预约",
                archived_topics="昌平文瀚阁路线",
                facts=["需提前七天在公众号预约国家版本馆"],
                session_id="s1",
                turn_count=3,
            )
            store.archive_episode(
                "香港深水埗合益泰肠粉以爽滑米浆和混酱出名。",
                active_topic="香港小众美食",
                archived_topics="深水埗合益泰肠粉",
                facts=["用户想尝合益泰肠粉"],
                session_id="s1",
                turn_count=5,
            )
            store.record_turn(
                "故宫博物院周一闭馆，建议从午门检票进园。",
                session_id="s1",
                turn_id=1,
            )
            store.record_turn(
                "这支大广角镜头拍古建筑室内很合适。",
                session_id="s1",
                turn_id=2,
            )
            store.record_turn(
                "之前整理了 c++? (a:b) 语法笔记和三目运算符坑点。",
                session_id="s1",
                turn_id=3,
            )
            store.save_fact("用户偏好周末去国家版本馆看展", kind="preference")
            dismissed = store.save_fact("旧的已废弃国家版本馆提醒", kind="constraint")
            store.dismiss_fact(dismissed["id"])
            store.save_fact("优惠码 100%_折扣 仅限会员", kind="fact")
            store.save_fact("普通 10000A 编号", kind="fact")

            # Verify FTS5 trigram index itself returns hits for >=3 Chinese chars.
            fts_rows = store._conn.execute(
                'SELECT rowid FROM episodes_fts WHERE episodes_fts MATCH \'"国家版本馆"\''
            ).fetchall()
            self.assertEqual(len(fts_rows), 1)

            # >=3 char Chinese FTS5 trigram recall (and dismissed facts excluded).
            res_馆 = store.search("国家版本馆")
            self.assertGreaterEqual(res_馆["count"], 2)
            self.assertTrue(any("国家版本馆" in e["summary"] for e in res_馆["episodes"]))
            self.assertEqual(len(res_馆["facts"]), 1)
            self.assertNotIn("已废弃", res_馆["facts"][0]["content"])

            res_肠粉 = store.search("合益泰肠粉")
            self.assertGreaterEqual(res_肠粉["count"], 1)
            self.assertTrue(any("合益泰肠粉" in e["summary"] for e in res_肠粉["episodes"]))

            # <3 char Chinese LIKE fallback ("故宫", "广角").
            res_故宫 = store.search("故宫")
            self.assertEqual(len(res_故宫["turns"]), 1)
            self.assertIn("故宫博物院", res_故宫["turns"][0]["spoken"])

            res_广角 = store.search("广角")
            self.assertEqual(len(res_广角["turns"]), 1)
            self.assertIn("大广角镜头", res_广角["turns"][0]["spoken"])

            # Unspaced Chinese compound queries emitted by Thinker hit cleanly.
            res_compound = store.search("杭州国家版本馆预约规则")
            self.assertGreaterEqual(len(res_compound["episodes"]), 1)
            self.assertIn("国家版本馆", res_compound["episodes"][0]["summary"])

            res_bigram = store.search("避开镜头")
            self.assertEqual(len(res_bigram["turns"]), 1)
            self.assertIn("广角镜头", res_bigram["turns"][0]["spoken"])

            res_miss = store.search("火星基地攻略")
            self.assertEqual(res_miss["count"], 0)

            # FTS5 special-character query safety ("c++? (a:b)" and malformed operators).
            res_cpp = store.search("c++? (a:b)")
            self.assertEqual(len(res_cpp["turns"]), 1)
            self.assertIn("c++? (a:b)", res_cpp["turns"][0]["spoken"])

            for hazardous in (
                '"unclosed quote',
                "(a:b) OR NOT * NEAR/3",
                "AND OR NOT () [] : ^ + ?",
                "---",
            ):
                res = store.search(hazardous)
                self.assertIn("count", res)

            # LIKE wildcard escaping: "100%_" must not match "10000A".
            res_pct = store.search("100%_")
            self.assertEqual(len(res_pct["facts"]), 1)
            self.assertIn("100%_折扣", res_pct["facts"][0]["content"])

            # Multi-keyword fallback + include_turns=False.
            res_multi = store.search("香港 肠粉", include_turns=False)
            self.assertEqual(res_multi["turns"], [])
            self.assertTrue(any("合益泰肠粉" in e["summary"] for e in res_multi["episodes"]))

            # Blank query returns empty structure cleanly.
            self.assertEqual(store.search("   ")["count"], 0)

    def test_make_tools_via_tool_manager(self):
        with MemoryStore(":memory:") as store:
            store.archive_episode(
                "聊过香港深水埗合益泰肠粉和公和豆品厂。",
                active_topic="香港小吃",
                archived_topics="深水埗合益泰肠粉",
                session_id="s-tools",
                turn_count=2,
            )

            tm = ToolManager()
            self.addCleanup(tm.close)
            tools = store.make_tools()
            self.assertEqual([t.name for t in tools], ["memory_search", "memory_save"])
            for tool in tools:
                self.assertTrue(tool.allow_auto)
                tm.register(tool)
                self.assertEqual(tm.policies[tool.name], "auto")

            def run_job(name: str, args: dict) -> dict:
                done = threading.Event()
                holder = {}

                def cb(job):
                    holder["job"] = job
                    done.set()

                tm.submit(name, args, callback=cb)
                self.assertTrue(done.wait(3.0), f"{name} did not complete")
                return holder["job"]

            save_job = run_job(
                "memory_save",
                {"fact": "不要再提口癖哎哟喂", "kind": "dismissed_topic"},
            )
            self.assertEqual(save_job["status"], "success")
            self.assertTrue(save_job["result"]["saved"])
            self.assertEqual(save_job["result"]["kind"], "dismissed_topic")
            self.assertEqual(save_job["result"]["fact"], "不要再提口癖哎哟喂")
            self.assertEqual(len(store.list_facts()), 1)

            search_job = run_job("memory_search", {"query": "合益泰肠粉", "limit": 3})
            self.assertEqual(search_job["status"], "success")
            self.assertGreaterEqual(search_job["result"]["count"], 1)
            self.assertIn("合益泰肠粉", search_job["result"]["summary"])
            self.assertEqual(len(search_job["result"]["episodes"]), 1)

            with self.assertRaises(ToolError):
                tm.submit("memory_search", {"query": "   "})
            with self.assertRaises(ToolError):
                tm.submit("memory_save", {"fact": "   "})
            with self.assertRaises(ToolError):
                tm.submit("memory_save", {"fact": "测试", "kind": "invalid_kind"})


class SpokenCompactionAndHygieneTests(unittest.TestCase):
    def test_parse_spoken_summary_and_compact_evicts_archived_into_sqlite(self):
        raw = (
            "当前话题：北京国家版本馆预约与交通路线\n"
            "用户要求：不要再提故宫旧话题；不要说哎哟喂；偏好粤菜和清淡口味\n"
            "已归档旧事：香港深水埗合益泰肠粉和九龙城美食攻略已翻篇"
        )
        parsed = parse_spoken_summary(raw)
        self.assertEqual(parsed["active_topic"], "北京国家版本馆预约与交通路线")
        self.assertEqual(
            parsed["user_rules"],
            ["不要再提故宫旧话题", "不要说哎哟喂", "偏好粤菜和清淡口味"],
        )
        self.assertIn("合益泰肠粉", parsed["archived_topics"])
        self.assertIn("当前话题：北京国家版本馆预约与交通路线", parsed["live_summary"])
        self.assertIn("用户要求：", parsed["live_summary"])
        self.assertNotIn("合益泰肠粉", parsed["live_summary"])
        self.assertNotIn("已归档旧事", parsed["live_summary"])

        # "无" values are treated as empty; unstructured summaries fall back intact.
        empty_vals = parse_spoken_summary("当前话题：天气查询\n用户要求：无\n已归档旧事：暂无")
        self.assertEqual(empty_vals["user_rules"], [])
        self.assertEqual(empty_vals["archived_topics"], "")
        self.assertEqual(empty_vals["live_summary"], "当前话题：天气查询")

        unstructured = parse_spoken_summary("普通一段历史摘要，没有三行前缀。")
        self.assertEqual(unstructured["live_summary"], "普通一段历史摘要，没有三行前缀。")

        # Full ContextManager.compact(..., memory_store=store) integration.
        with MemoryStore(":memory:") as store:
            cm = ContextManager(ContextConfig(max_recent_turns=4))
            cm.record_turn(spoken="先给你查了香港深水埗合益泰肠粉，口碑很不错。")
            cm.record_turn(spoken="好的翻篇，现在来看北京国家版本馆的预约方式。")
            cm.record_tool(
                "ask_expert",
                {"question": "北京国家版本馆预约"},
                {"model": "deepseek-flash", "answer": "中国国家版本馆需提前七天在微信预约。"},
            )

            live = cm.compact(
                model_summary=raw,
                keep_recent=1,
                memory_store=store,
                session_id="sess-compact",
            )
            self.assertIn("当前话题：北京国家版本馆预约与交通路线", live)
            self.assertIn("用户要求：", live)
            self.assertNotIn("合益泰肠粉", live)
            self.assertNotIn("合益泰肠粉", cm.compacted_summary)
            self.assertNotIn("合益泰肠粉", cm.build_dynamic_context())

            # Evicted topic is persisted ONLY in SQLite episodes and recalled cleanly.
            episodes = store.recent_episodes(limit=5)
            self.assertEqual(len(episodes), 1)
            self.assertEqual(episodes[0]["session_id"], "sess-compact")
            self.assertEqual(episodes[0]["active_topic"], "北京国家版本馆预约与交通路线")
            self.assertIn("合益泰肠粉", episodes[0]["archived_topics"])
            self.assertTrue(any("ask_expert" in f for f in episodes[0]["facts"]))

            # User rules classified into dismissed_topic / constraint / preference facts.
            facts_by_content = {f["content"]: f["kind"] for f in store.list_facts()}
            self.assertEqual(facts_by_content["不要再提故宫旧话题"], "dismissed_topic")
            self.assertEqual(facts_by_content["不要说哎哟喂"], "constraint")
            self.assertEqual(facts_by_content["偏好粤菜和清淡口味"], "preference")

            # Recall archived topic through MemoryStore.search AND memory_search tool.
            direct_hit = store.search("合益泰肠粉")
            self.assertEqual(len(direct_hit["episodes"]), 1)
            self.assertIn("合益泰肠粉", direct_hit["episodes"][0]["archived_topics"])

            tm = ToolManager()
            self.addCleanup(tm.close)
            for tool in store.make_tools():
                tm.register(tool)
            done = threading.Event()
            holder = {}
            tm.submit(
                "memory_search",
                {"query": "合益泰肠粉"},
                callback=lambda job: (holder.setdefault("job", job), done.set()),
            )
            self.assertTrue(done.wait(3.0))
            self.assertEqual(holder["job"]["status"], "success")
            self.assertIn("合益泰肠粉", holder["job"]["result"]["summary"])

    def test_empty_interrupted_turns_dropped_and_duplicate_hygiene_compaction(self):
        cm = ContextManager(ContextConfig(max_recent_turns=6))

        # Empty interrupted turns and tiny <=4-char interrupted stubs are dropped.
        cm.record_turn(spoken="", interrupted=True)
        cm.record_turn(spoken="   ", interrupted=True)
        cm.record_turn(spoken="好啊", interrupted=True)
        self.assertEqual(cm.recent_turns, [])
        self.assertEqual(cm.interrupted_streak, 3)
        self.assertFalse(cm.needs_spoken_hygiene_compaction())  # <2 turns in recent_turns

        # Normal turn resets interrupted_streak and enters recent_turns.
        cm.record_turn(spoken="北京今天晴，气温十度左右。", interrupted=False)
        self.assertEqual(cm.interrupted_streak, 0)
        self.assertEqual(len(cm.recent_turns), 1)

        # Consecutive duplicate / near-duplicate replies trigger spoken hygiene compaction.
        cm.record_turn(spoken="北京国家版本馆需要提前七天在微信预约。")
        self.assertEqual(cm.consecutive_duplicates, 0)
        self.assertFalse(cm.needs_spoken_hygiene_compaction())

        cm.record_turn(spoken="北京国家版本馆需要提前七天在微信预约！")
        self.assertEqual(cm.consecutive_duplicates, 1)
        self.assertFalse(cm.needs_spoken_hygiene_compaction())

        cm.record_turn(spoken="北京国家版本馆，需要提前七天在微信预约。")
        self.assertEqual(cm.consecutive_duplicates, 2)
        self.assertTrue(cm.needs_spoken_hygiene_compaction())

        # Compaction deduplicates recent_turns and resets hygiene counters.
        with MemoryStore(":memory:") as store:
            cm.compact(keep_recent=2, memory_store=store, session_id="hygiene-1")
        self.assertEqual(cm.consecutive_duplicates, 0)
        self.assertEqual(cm.interrupted_streak, 0)
        self.assertFalse(cm.needs_spoken_hygiene_compaction())
        self.assertEqual(len(cm.recent_turns), 2)
        self.assertIn("气温十度", cm.recent_turns[0]["spoken"])
        self.assertIn("国家版本馆", cm.recent_turns[1]["spoken"])

        # 4 consecutive interruptions (with >=2 recent turns) also trigger hygiene compaction.
        for _ in range(4):
            cm.record_turn(spoken="", interrupted=True)
        self.assertEqual(cm.interrupted_streak, 4)
        self.assertTrue(cm.needs_spoken_hygiene_compaction())

    def test_local_session_wires_memory_store_and_spoken_compaction_instruction(self):
        from agent.scenarios import VirtualVoiceRig

        seen_instructions: list[str | None] = []
        summary_reply = (
            "当前话题：深圳周末徒步路线\n"
            "用户要求：以后回答保持简短\n"
            "已归档旧事：上海外滩美食推荐已聊完"
        )

        with tempfile.TemporaryDirectory() as td:
            mem_path = Path(td) / DEFAULT_MEMORY_DB_NAME
            with patch.dict(os.environ, {"RV_MEMORY_PATH": str(mem_path)}):
                with VirtualVoiceRig(
                    ["上海外滩生煎很香。", "好的，咱们聊聊深圳东西涌徒步。"],
                    enable_tools=False,
                    buffer_sec=0.01,
                ) as rig:
                    rig.thinker.summarize_fn = lambda inst, _max: (
                        seen_instructions.append(inst) or summary_reply
                    )
                    self.assertIsNotNone(rig.session.memory_store)
                    rig.run_turn()
                    rig.run_turn()

                    # Turns recorded into SQLite and stats reflected in context snapshot.
                    snap = rig.session.context_snapshot()
                    self.assertEqual(snap["memory_stats"]["turns"], 2)

                    # Manual compaction sends SPOKEN_COMPACTION_INSTRUCTION & archives into SQLite.
                    live = rig.session.compact_context()
                    self.assertEqual(seen_instructions, [SPOKEN_COMPACTION_INSTRUCTION])
                    self.assertIn("深圳周末徒步路线", live)
                    self.assertNotIn("上海外滩", live)
                    self.assertEqual(rig.session.memory_store.stats()["episodes"], 1)
                    recalled = rig.session.memory_store.search("上海外滩")
                    self.assertGreaterEqual(recalled["count"], 1)


class ThinkerRepeatPenaltyMTPTests(unittest.TestCase):
    def test_build_repeat_penalties_targets_openers_and_body_while_protecting_specials(self):
        try:
            from engines import thinker_penalties
        except ImportError:
            self.skipTest("MLX unavailable in sandbox")

        # Deterministic synthetic tokenizer covering openers, body tokens, XML/specials,
        # punctuation, single ASCII/digits, and Chinese body stopwords.
        vocab = {
            0: "<|endoftext|>",
            1: "<|im_end|>",
            2: "<tool_call>",
            3: "</tool_call>",
            4: "<function=",
            5: "</function>",
            6: "<parameter=",
            7: "<think>",
            8: "</think>",
            9: "哎哟喂",
            10: "，",
            11: "。",
            12: "！",
            13: " ",
            14: "a",
            15: "7",
            16: "今天",
            17: "聊聊",
            18: "国家版本馆",
            19: "合益泰",
            20: "预约",
            21: "攻略",
            22: "交通",
            23: "路线",
            24: "门票",
            25: "时间",
            26: "的",
            27: "了",
            28: "是",
            29: "在",
            30: "我",
            31: "你",
            32: "啊",
            33: "吗",
            34: "呢",
            35: "吧",
            36: "哈",
        }
        tok_to_id = {v: k for k, v in vocab.items()}

        class _FakeTokenizer:
            eos_token_id = 1
            bos_token_id = 0
            pad_token_id = 0
            all_special_ids = [0, 1, 2, 3, 7, 8]

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [tok_to_id[p] for p in text.split("|") if p in tok_to_id]

            def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
                return "".join(vocab.get(i, "") for i in ids)

            def convert_tokens_to_ids(self, tok: str) -> int | None:
                return tok_to_id.get(tok)

        tok = _FakeTokenizer()
        # 3 turns: repeated opener "哎哟喂", specials/XML/punct inside first 8 tokens,
        # repeated body token "国家版本馆" + common particles after index 8, and one-off "合益泰".
        turn1 = "|".join(
            [
                "哎哟喂", "，", "<tool_call>", "<function=", "</tool_call>", "a", "7", "！",
                "今天", "聊聊", "国家版本馆", "的", "了", "是", "在", "我", "你", "啊", "吗", "呢", "吧", "哈", "合益泰", "。",
            ]
        )
        turn2 = "|".join(
            [
                "哎哟喂", "，", "</function>", "<parameter=", "<think>", "</think>", "<|im_end|>", " ",
                "预约", "攻略", "国家版本馆", "的", "了", "是", "在", "我", "你", "啊", "吗", "呢", "吧", "哈", "。",
            ]
        )
        turn3 = "|".join(
            [
                "哎哟喂", "，", "交通", "路线", "门票", "时间", "的", "了",
                "国家版本馆", "是", "在", "我", "你", "啊", "吗", "呢", "吧", "哈", "。",
            ]
        )

        opener_pen, body_pen = thinker_penalties._build_repeat_penalties(
            tok, [turn1, turn2, turn3], protected_ids={tok.eos_token_id}
        )

        # Repeated opener "哎哟喂" penalized strongly (3 turns -> capped at 5.0).
        self.assertAlmostEqual(opener_pen[tok_to_id["哎哟喂"]], 5.0, places=5)
        # Repeated body token "国家版本馆" (3 turns -> 0.9 * (3 - 1) = 1.8).
        self.assertAlmostEqual(body_pen[tok_to_id["国家版本馆"]], 1.8, places=5)
        # One-off body token "合益泰" (only 1 turn, after index 8) is NOT penalized.
        self.assertNotIn(tok_to_id["合益泰"], opener_pen)
        self.assertNotIn(tok_to_id["合益泰"], body_pen)

        # NEVER penalize EOS, XML tool markers, special tokens, punctuation, or single ASCII/digits.
        never_penalized = [
            "<|endoftext|>",
            "<|im_end|>",
            "<tool_call>",
            "</tool_call>",
            "<function=",
            "</function>",
            "<parameter=",
            "<think>",
            "</think>",
            "，",
            "。",
            "！",
            " ",
            "a",
            "7",
        ]
        for token_str in never_penalized:
            tid = tok_to_id[token_str]
            self.assertNotIn(tid, opener_pen, f"opener_pen must never contain {token_str!r}")
            self.assertNotIn(tid, body_pen, f"body_pen must never contain {token_str!r}")

        # Common particles must NEVER be penalized in body_penalties (even when in turn3 opener!).
        particles = ["的", "了", "是", "在", "我", "你", "啊", "吗", "呢", "吧", "哈"]
        for p in particles:
            tid = tok_to_id[p]
            self.assertNotIn(tid, body_pen, f"body_pen must never contain particle {p!r}")
        for p in ("是", "在", "我", "你", "啊", "吗", "呢", "吧", "哈"):
            self.assertNotIn(tok_to_id[p], opener_pen)

        # Opener penalty scales linearly with repeat count before capping at 5.0.
        opener_1, body_1 = thinker_penalties._build_repeat_penalties(tok, [turn1], protected_ids=set())
        self.assertAlmostEqual(opener_1[tok_to_id["哎哟喂"]], 1.8, places=5)
        self.assertEqual(body_1, {})

    def test_speculative_and_fast_generate_step_bit_exact_with_penalties_cpu(self):
        try:
            import mlx.core as mx
            import mlx.nn as nn
            from mlx_audio.lm.models.qwen3_5 import TextModel, TextModelArgs
            from engines import thinker as thinker_engine
        except ImportError:
            self.skipTest("MLX unavailable in sandbox")

        with mx.stream(mx.cpu):
            mx.random.seed(123)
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
            lm._eos_token_id = -1

            mtp = thinker_engine.ThinkerMTP(args)
            mx.eval(mtp.parameters())
            thinker_engine._optimize_mtp_module(mtp)
            lm.mtp = mtp
            lm._mtp_draft_k = 3

            prompt = mx.array([1, 2, 3, 4, 5, 6], dtype=mx.int32)

            # 1. Baseline unpenalized tokens so we know the exact top-1 token at step 0.
            baseline = [
                t
                for t, _ in thinker_engine.fast_generate_step(
                    prompt, lm, prompt_cache=lm.make_cache(), max_tokens=16
                )
            ]
            self.assertEqual(len(baseline), 16)
            tok0 = baseline[0]

            # 2. Apply opener penalty on tok0; find the token that would occur at pos 8
            #    (past opener_window=6) so we also verify body_penalties suppress it.
            opener_pen = {tok0: 100.0}
            opener_only = [
                t
                for t, _ in thinker_engine.fast_generate_step(
                    prompt,
                    lm,
                    prompt_cache=lm.make_cache(),
                    max_tokens=16,
                    opener_penalties=opener_pen,
                    opener_window=6,
                )
            ]
            self.assertNotEqual(opener_only[0], tok0)
            body_tok = opener_only[8]
            body_pen = {body_tok: 100.0}

            ref_toks = [
                t
                for t, _ in thinker_engine.fast_generate_step(
                    prompt,
                    lm,
                    prompt_cache=lm.make_cache(),
                    max_tokens=16,
                    opener_penalties=opener_pen,
                    body_penalties=body_pen,
                    opener_window=6,
                )
            ]
            spec_toks = [
                t
                for t, _ in thinker_engine.speculative_generate_step(
                    prompt,
                    lm,
                    prompt_cache=lm.make_cache(),
                    max_tokens=16,
                    num_draft_tokens=3,
                    opener_penalties=opener_pen,
                    body_penalties=body_pen,
                    opener_window=6,
                )
            ]

            self.assertEqual(len(ref_toks), 16)
            self.assertEqual(spec_toks, ref_toks)
            self.assertNotEqual(ref_toks[0], tok0, "penalized opener token must be suppressed at pos 0")
            self.assertNotEqual(spec_toks[0], tok0, "MTP must also suppress penalized token at pos 0")
            self.assertNotEqual(ref_toks[8], body_tok, "penalized body token must be suppressed past opener_window")
            self.assertGreater(lm._last_mtp_stats["verification_steps"], 0)

            # 3. Also verify MTP shortlist draft head stays 100% bit-exact with penalties.
            shortlist_ids = sorted({*range(0, 64), tok0, body_tok, 127})
            short_arr = mx.array(shortlist_ids, dtype=mx.int32)
            short_head = nn.Linear(args.hidden_size, len(shortlist_ids), bias=False)
            short_head.weight = lm.lm_head.weight[short_arr]
            mx.eval(short_head.parameters())
            mtp.draft_token_ids = short_arr
            mtp.draft_head = short_head

            spec_short_toks = [
                t
                for t, _ in thinker_engine.speculative_generate_step(
                    prompt,
                    lm,
                    prompt_cache=lm.make_cache(),
                    max_tokens=16,
                    num_draft_tokens=3,
                    opener_penalties=opener_pen,
                    body_penalties=body_pen,
                    opener_window=6,
                )
            ]
            self.assertEqual(spec_short_toks, ref_toks)
            self.assertNotEqual(spec_short_toks[0], tok0)
            self.assertGreater(lm._last_mtp_stats["verification_steps"], 0)

            # 4. Non-finite (NaN/inf) penalties are ignored so fast & speculative stay bit-exact.
            nan_opener = {tok0: float("nan"), body_tok: float("inf"), ref_toks[0]: 100.0}
            ref_nan = [
                t
                for t, _ in thinker_engine.fast_generate_step(
                    prompt,
                    lm,
                    prompt_cache=lm.make_cache(),
                    max_tokens=12,
                    opener_penalties=nan_opener,
                    body_penalties={body_tok: float("nan")},
                    opener_window=6,
                )
            ]
            spec_nan = [
                t
                for t, _ in thinker_engine.speculative_generate_step(
                    prompt,
                    lm,
                    prompt_cache=lm.make_cache(),
                    max_tokens=12,
                    num_draft_tokens=3,
                    opener_penalties=nan_opener,
                    body_penalties={body_tok: float("nan")},
                    opener_window=6,
                )
            ]
            self.assertEqual(spec_nan, ref_nan)


if __name__ == "__main__":
    unittest.main()
