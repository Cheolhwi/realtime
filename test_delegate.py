"""Unit tests for tool_delegate without external network calls."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import stat
import tempfile
import threading
import unittest
from unittest.mock import patch

try:
    import httpx2 as http
except ImportError:
    import httpx as http

from tool_delegate import (
    DEFAULT_DELEGATE_NAME,
    DEFAULT_SYSTEM_PROMPT,
    MAX_ANSWER_CHARS,
    DelegateClient,
    DelegateConfig,
)
from tool_manager import Tool, ToolError, ToolManager


class ConfigTests(unittest.TestCase):
    def test_defaults_and_configured_flag(self):
        cfg = DelegateConfig()
        self.assertEqual(DEFAULT_DELEGATE_NAME, "delegate.local.json")
        self.assertFalse(cfg.enabled)
        self.assertFalse(cfg.configured())
        self.assertEqual(cfg.masked_key(), "")
        self.assertEqual(cfg.protocol, "openai")
        self.assertEqual(cfg.timeout, 45.0)
        self.assertEqual(cfg.max_tokens, 2048)
        self.assertEqual(cfg.temperature, 0.2)
        self.assertEqual(cfg.system_prompt, DEFAULT_SYSTEM_PROMPT)

        # Requires all four: enabled, base_url, api_key, model
        partial = DelegateConfig(
            enabled=True,
            base_url="https://api.example.com",
            api_key="sk-1234567890",
            model="",
        )
        self.assertFalse(partial.configured())
        full = DelegateConfig(
            enabled=True,
            base_url="https://api.example.com",
            api_key="sk-1234567890",
            model="deepseek-flash",
        )
        self.assertTrue(full.configured())
        disabled = DelegateConfig(
            enabled=False,
            base_url="https://api.example.com",
            api_key="sk-1234567890",
            model="deepseek-flash",
        )
        self.assertFalse(disabled.configured())

    def test_masked_key_and_public_never_leak_secret(self):
        secret = "sk-abcdef1234567890wxyz"
        cfg = DelegateConfig(
            enabled=True,
            base_url="https://api.example.com",
            api_key=secret,
            model="deepseek-flash",
        )
        self.assertEqual(cfg.masked_key(), "sk-abcd...wxyz")
        pub = cfg.public()
        self.assertEqual(
            set(pub.keys()),
            {
                "enabled",
                "base_url",
                "model",
                "protocol",
                "timeout",
                "max_tokens",
                "temperature",
                "system_prompt",
                "enable_tools",
                "max_agent_steps",
                "routing_mode",
                "filler_enabled",
                "filler_text",
                "has_api_key",
                "api_key_masked",
                "configured",
            },
        )
        self.assertNotIn("api_key", pub)
        self.assertNotIn(secret, json.dumps(pub, ensure_ascii=False))
        self.assertTrue(pub["has_api_key"])
        self.assertEqual(pub["api_key_masked"], "sk-abcd...wxyz")
        self.assertTrue(pub["configured"])

        # Short keys (<10 chars) become "***"
        short = DelegateConfig(api_key="sk-short")
        self.assertEqual(short.masked_key(), "***")
        self.assertNotIn("sk-short", json.dumps(short.public()))

        # to_dict omits secret by default and includes it only when requested
        safe_dict = cfg.to_dict()
        self.assertNotIn("api_key", safe_dict)
        secret_dict = cfg.to_dict(include_secret=True)
        self.assertEqual(secret_dict["api_key"], secret)

    def test_save_atomic_chmod_0600_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "delegate.local.json"
            cfg = DelegateConfig(
                enabled=True,
                base_url="https://api.example.com/",
                api_key="sk-supersecretkey9999",
                model="deepseek-flash",
                protocol="anthropic",
                timeout=30.0,
                max_tokens=4096,
                temperature=0.5,
                system_prompt="简洁回答。",
            )
            cfg.save(path)
            self.assertTrue(path.is_file())
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

            with patch.dict(os.environ, {}, clear=False):
                for key in (
                    "RV_DELEGATE_URL",
                    "RV_DELEGATE_API_KEY",
                    "RV_DELEGATE_MODEL",
                    "RV_DELEGATE_PROTOCOL",
                    "RV_DELEGATE_ENABLED",
                ):
                    os.environ.pop(key, None)
                loaded = DelegateConfig.load(path)
            self.assertTrue(loaded.enabled)
            self.assertEqual(loaded.base_url, "https://api.example.com")
            self.assertEqual(loaded.api_key, "sk-supersecretkey9999")
            self.assertEqual(loaded.model, "deepseek-flash")
            self.assertEqual(loaded.protocol, "anthropic")
            self.assertEqual(loaded.timeout, 30.0)
            self.assertEqual(loaded.max_tokens, 4096)
            self.assertEqual(loaded.temperature, 0.5)
            self.assertEqual(loaded.system_prompt, "简洁回答。")

    def test_load_missing_corrupt_and_none_path(self):
        env_clean = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("RV_DELEGATE_")
        }
        with patch.dict(os.environ, env_clean, clear=True):
            # path=None must NOT read cwd delegate.local.json
            default_cfg = DelegateConfig.load(None)
            self.assertFalse(default_cfg.enabled)
            self.assertEqual(default_cfg.api_key, "")

            with tempfile.TemporaryDirectory() as tmp:
                missing = Path(tmp) / "missing.json"
                self.assertFalse(DelegateConfig.load(missing).enabled)

                corrupt = Path(tmp) / "corrupt.json"
                corrupt.write_text("{not valid json", encoding="utf-8")
                self.assertFalse(DelegateConfig.load(corrupt).enabled)

                bad_schema = Path(tmp) / "bad.json"
                bad_schema.write_text('{"base_url": "ftp://invalid"}', encoding="utf-8")
                self.assertEqual(DelegateConfig.load(bad_schema).base_url, "")

    def test_load_env_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "delegate.local.json"
            DelegateConfig(
                enabled=True,
                base_url="https://file.example.com",
                api_key="sk-filekey0000",
                model="file-model",
                protocol="openai",
            ).save(path)

            env = {
                "RV_DELEGATE_URL": "https://env.example.com/v1/",
                "RV_DELEGATE_API_KEY": "sk-envkey111111",
                "RV_DELEGATE_MODEL": "env-model",
                "RV_DELEGATE_PROTOCOL": "anthropic",
                "RV_DELEGATE_ENABLED": "false",
            }
            with patch.dict(os.environ, env, clear=False):
                loaded = DelegateConfig.load(path)
            self.assertEqual(loaded.base_url, "https://env.example.com/v1")
            self.assertEqual(loaded.api_key, "sk-envkey111111")
            self.assertEqual(loaded.model, "env-model")
            self.assertEqual(loaded.protocol, "anthropic")
            self.assertFalse(loaded.enabled)

            with patch.dict(os.environ, {"RV_DELEGATE_ENABLED": "1"}, clear=False):
                re_enabled = DelegateConfig.load(path)
            self.assertTrue(re_enabled.enabled)

    def test_from_dict_url_validation_and_clamping(self):
        cfg = DelegateConfig.from_dict(
            {
                "enabled": True,
                "base_url": "  https://api.example.com///  ",
                "api_key": "  sk-1234567890  ",
                "model": "  deepseek-flash ",
                "protocol": "OPENAI",
                "timeout": 999,
                "max_tokens": 10,
                "temperature": 9.5,
            }
        )
        self.assertEqual(cfg.base_url, "https://api.example.com")
        self.assertEqual(cfg.api_key, "sk-1234567890")
        self.assertEqual(cfg.model, "deepseek-flash")
        self.assertEqual(cfg.protocol, "openai")
        self.assertEqual(cfg.timeout, 120.0)
        self.assertEqual(cfg.max_tokens, 256)
        self.assertEqual(cfg.temperature, 2.0)

        for bad_url in (
            "ftp://example.com",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "https://",
            "not-a-url",
            "https://example.com/bad path",
        ):
            with self.assertRaises(ToolError):
                DelegateConfig.from_dict({"base_url": bad_url})

        with self.assertRaises(ToolError):
            DelegateConfig.from_dict({"protocol": "grpc"})

    def test_update_keeps_existing_key_on_empty_and_clears_explicitly(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "delegate.local.json"
            client = DelegateClient(
                DelegateConfig(
                    enabled=True,
                    base_url="https://api.example.com",
                    api_key="sk-originalkey1234",
                    model="old-model",
                ),
                config_path=path,
            )
            # Updating model with omitted or empty api_key MUST keep existing key
            client.update(model="new-model", api_key="")
            self.assertEqual(client.config.api_key, "sk-originalkey1234")
            self.assertEqual(client.config.model, "new-model")
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

            client.update(base_url="https://other.example.com/", api_key="   ")
            self.assertEqual(client.config.api_key, "sk-originalkey1234")
            self.assertEqual(client.config.base_url, "https://other.example.com")

            # Replacing with a new non-empty key works
            client.update(api_key="sk-replacement9999")
            self.assertEqual(client.config.api_key, "sk-replacement9999")

            # Explicit clear_api_key=True clears key
            client.update(clear_api_key=True)
            self.assertEqual(client.config.api_key, "")
            self.assertFalse(client.config.configured())

            # Validation rejects bad schemes/protocols/ranges without mutating state
            before = client.config.to_dict(include_secret=True)
            for bad_kwargs in (
                {"base_url": "ftp://bad.example.com"},
                {"protocol": "gemini"},
                {"timeout": 2},
                {"timeout": 121},
                {"timeout": True},
                {"max_tokens": 128},
                {"max_tokens": 20000},
                {"max_tokens": True},
                {"temperature": -0.1},
                {"temperature": 2.5},
                {"enabled": "yes"},
                {"unknown_field": 1},
            ):
                with self.assertRaises(ToolError):
                    client.update(**bad_kwargs)
            self.assertEqual(client.config.to_dict(include_secret=True), before)


class DelegateTransportTests(unittest.IsolatedAsyncioTestCase):
    def test_endpoint_v1_deduplication(self):
        cases = [
            ("https://host.example", "/v1/chat/completions", "https://host.example/v1/chat/completions"),
            ("https://host.example/", "/v1/chat/completions", "https://host.example/v1/chat/completions"),
            ("https://host.example/v1", "/v1/chat/completions", "https://host.example/v1/chat/completions"),
            ("https://host.example/v1/", "/v1/models", "https://host.example/v1/models"),
            ("https://host.example/proxy/v1", "/v1/messages", "https://host.example/proxy/v1/messages"),
            ("https://host.example/v10", "/v1/models", "https://host.example/v10/v1/models"),
        ]
        for base, suffix, expected in cases:
            client = DelegateClient(DelegateConfig(base_url=base))
            self.assertEqual(client.endpoint(suffix), expected)

    async def test_openai_reasoning_content_stripped_and_v1_dedup(self):
        captured = {}

        def handler(request: http.Request) -> http.Response:
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("Authorization")
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return http.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "model": "deepseek-flash",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "内部草稿：不应该暴露给用户。",
                                "content": "<think>隐藏推理</think>核心结论是二分查找时间复杂度为 O(log n)。",
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 50,
                        "completion_tokens": 120,
                        "total_tokens": 170,
                        "completion_tokens_details": {"reasoning_tokens": 95},
                    },
                },
            )

        client = DelegateClient(
            DelegateConfig(
                enabled=True,
                base_url="https://api.example.com/v1/",
                api_key="sk-secret-openai-token-1234",
                model="deepseek-flash",
                protocol="openai",
                max_tokens=2048,
                temperature=0.2,
            ),
            transport=http.MockTransport(handler),
        )
        res = await client.ask(
            "解释二分查找的复杂度",
            extra_context="针对有序数组",
            session_context="用户正在准备算法面试",
        )
        self.assertEqual(captured["url"], "https://api.example.com/v1/chat/completions")
        self.assertEqual(captured["auth"], "Bearer sk-secret-openai-token-1234")
        self.assertEqual(captured["body"]["model"], "deepseek-flash")
        self.assertEqual(captured["body"]["max_tokens"], 2048)
        self.assertIn("当前对话背景与用户记忆：\n用户正在准备算法面试", captured["body"]["messages"][0]["content"])
        self.assertIn("补充信息：针对有序数组", captured["body"]["messages"][1]["content"])

        self.assertEqual(res["answer"], "核心结论是二分查找时间复杂度为 O(log n)。")
        self.assertEqual(res["text"], res["answer"])
        self.assertNotIn("内部草稿", res["answer"])
        self.assertNotIn("隐藏推理", res["answer"])
        self.assertEqual(res["model"], "deepseek-flash")
        self.assertEqual(res["source"], "deepseek-flash · api.example.com")
        self.assertEqual(res["reasoning_tokens"], 95)
        self.assertEqual(res["usage"]["total_tokens"], 170)

    async def test_openai_length_truncation_with_empty_content(self):
        def handler(request: http.Request) -> http.Response:
            return http.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "length",
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "一直在思考没有收尾……",
                                "content": "",
                            },
                        }
                    ]
                },
            )

        client = DelegateClient(
            DelegateConfig(
                enabled=True,
                base_url="https://api.example.com",
                api_key="sk-secret-1234567890",
                model="deepseek-flash",
            ),
            transport=http.MockTransport(handler),
        )
        with self.assertRaises(ToolError) as ctx:
            await client.ask("证明费马大定理")
        self.assertEqual(
            str(ctx.exception),
            "深度推理思考过程超出了输出上限，请调大 max_tokens 后重试。",
        )

    async def test_anthropic_messages_ignores_thinking_blocks(self):
        captured = {}

        def handler(request: http.Request) -> http.Response:
            captured["url"] = str(request.url)
            captured["x_api_key"] = request.headers.get("x-api-key")
            captured["version"] = request.headers.get("anthropic-version")
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return http.Response(
                200,
                json={
                    "id": "msg_1",
                    "type": "message",
                    "stop_reason": "end_turn",
                    "content": [
                        {"type": "thinking", "thinking": "不要输出这段思考过程"},
                        {"type": "redacted_thinking", "data": "opaque"},
                        {"type": "text", "text": "建议先做索引优化，再考虑读写分离。"},
                    ],
                    "usage": {"input_tokens": 40, "output_tokens": 30},
                },
            )

        client = DelegateClient(
            DelegateConfig(
                enabled=True,
                base_url="https://claude-proxy.example.com/v1",
                api_key="sk-ant-secret-99999999",
                model="claude-3-7-sonnet",
                protocol="anthropic",
                max_tokens=4096,
                temperature=0.1,
            ),
            transport=http.MockTransport(handler),
        )
        res = await client.ask("数据库慢查询怎么排查？", session_context="生产库是 PostgreSQL")
        self.assertEqual(captured["url"], "https://claude-proxy.example.com/v1/messages")
        self.assertEqual(captured["x_api_key"], "sk-ant-secret-99999999")
        self.assertEqual(captured["version"], "2023-06-01")
        self.assertIn("PostgreSQL", captured["body"]["system"])
        self.assertEqual(captured["body"]["messages"], [{"role": "user", "content": "数据库慢查询怎么排查？"}])
        self.assertEqual(res["answer"], "建议先做索引优化，再考虑读写分离。")
        self.assertNotIn("不要输出", res["answer"])
        self.assertEqual(res["source"], "claude-3-7-sonnet · claude-proxy.example.com")

    async def test_list_models_openai_and_anthropic(self):
        seen_headers = []

        def handler(request: http.Request) -> http.Response:
            seen_headers.append(
                (
                    str(request.url),
                    request.headers.get("Authorization"),
                    request.headers.get("x-api-key"),
                    request.headers.get("anthropic-version"),
                )
            )
            return http.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {"id": "gpt-4.1"},
                        {"id": "deepseek-flash"},
                        {"id": "deepseek-flash"},
                        {"id": "  "},
                    ],
                },
            )

        # Works even when enabled=False and model="" so Web Console can fetch models first.
        oa = DelegateClient(
            DelegateConfig(
                enabled=False,
                base_url="https://api.example.com/v1",
                api_key="sk-discover-key-1234",
                protocol="openai",
            ),
            transport=http.MockTransport(handler),
        )
        models = await oa.list_models()
        self.assertEqual(models, ["deepseek-flash", "gpt-4.1"])
        self.assertEqual(
            seen_headers[0],
            ("https://api.example.com/v1/models", "Bearer sk-discover-key-1234", None, None),
        )

        anth = DelegateClient(
            DelegateConfig(
                enabled=False,
                base_url="https://anth.example.com",
                api_key="sk-ant-discover-5678",
                protocol="anthropic",
            ),
            transport=http.MockTransport(handler),
        )
        models_anth = await anth.list_models()
        self.assertEqual(models_anth, ["deepseek-flash", "gpt-4.1"])
        self.assertEqual(
            seen_headers[1],
            ("https://anth.example.com/v1/models", None, "sk-ant-discover-5678", "2023-06-01"),
        )

    async def test_errors_never_leak_api_key(self):
        secret = "sk-ultra-secret-do-not-leak-8888"

        def echo_400(request: http.Request) -> http.Response:
            return http.Response(
                400,
                json={"error": {"message": f"bad request for key {secret}"}},
            )

        def echo_401(request: http.Request) -> http.Response:
            return http.Response(
                401,
                json={"error": {"message": f"invalid token {secret}"}},
            )

        def fail_connect(request: http.Request) -> http.Response:
            raise http.ConnectError(f"failed with {secret}")

        def fail_timeout(request: http.Request) -> http.Response:
            raise http.ReadTimeout(f"timed out {secret}")

        for fn in (echo_400, echo_401, fail_connect, fail_timeout):
            client = DelegateClient(
                DelegateConfig(
                    enabled=True,
                    base_url="https://api.example.com",
                    api_key=secret,
                    model="deepseek-flash",
                ),
                transport=http.MockTransport(fn),
            )
            with self.assertRaises(ToolError) as ctx:
                await client.ask("hello")
            self.assertNotIn(secret, str(ctx.exception))

            with self.assertRaises(ToolError) as mctx:
                await client.list_models()
            self.assertNotIn(secret, str(mctx.exception))

    async def test_answer_capped_at_6000_chars(self):
        def handler(request: http.Request) -> http.Response:
            return http.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "答" * 8000},
                        }
                    ]
                },
            )

        client = DelegateClient(
            DelegateConfig(
                enabled=True,
                base_url="https://api.example.com",
                api_key="sk-1234567890",
                model="deepseek-flash",
            ),
            transport=http.MockTransport(handler),
        )
        res = await client.ask("详细说明")
        self.assertLessEqual(len(res["answer"]), MAX_ANSWER_CHARS)
        self.assertTrue(res["answer"].endswith("…"))


class ToolManagerIntegrationTests(unittest.TestCase):
    def test_make_tool_injects_live_context_through_tool_manager(self):
        captured = {}
        live_state = {"ctx": "用户偏好用 Python，目前在优化 MLX 推理延迟。"}

        def handler(request: http.Request) -> http.Response:
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return http.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "先分析 KV cache 和预填开销。",
                                "content": "核心优化方向是复用静态前缀缓存并减少重复 prefill。",
                            },
                        }
                    ],
                    "usage": {
                        "completion_tokens_details": {"reasoning_tokens": 42}
                    },
                },
            )

        client = DelegateClient(
            DelegateConfig(
                enabled=True,
                base_url="https://api.example.com",
                api_key="sk-tool-manager-test-key",
                model="deepseek-flash",
                timeout=45.0,
            ),
            transport=http.MockTransport(handler),
        )
        tool = client.make_tool(context_provider=lambda: live_state["ctx"])
        self.assertEqual(tool.name, "ask_expert")
        self.assertEqual(tool.title, "深度推理")
        self.assertTrue(tool.allow_auto)
        self.assertEqual(tool.timeout, 50.0)

        tm = ToolManager()
        self.addCleanup(tm.close)
        tm.register(tool)
        self.assertEqual(tm.policies["ask_expert"], "auto")

        done = threading.Event()
        tm.submit(
            "ask_expert",
            {"question": "怎么降低首字延迟？", "context": "硬件是 M3 Max"},
            callback=lambda _: done.set(),
        )
        self.assertTrue(done.wait(3))
        job = tm.snapshot()["jobs"][0]
        self.assertEqual(job["status"], "success")
        self.assertEqual(
            job["result"]["answer"],
            "核心优化方向是复用静态前缀缓存并减少重复 prefill。",
        )
        self.assertEqual(job["result"]["reasoning_tokens"], 42)
        self.assertIn("MLX 推理延迟", captured["body"]["messages"][0]["content"])
        self.assertIn("补充信息：硬件是 M3 Max", captured["body"]["messages"][1]["content"])

    def test_faulty_context_provider_does_not_break_tool(self):
        def broken_provider():
            raise RuntimeError("context unavailable")

        def handler(request: http.Request) -> http.Response:
            return http.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "答案是 42。"},
                        }
                    ]
                },
            )

        client = DelegateClient(
            DelegateConfig(
                enabled=True,
                base_url="https://api.example.com",
                api_key="sk-1234567890",
                model="deepseek-flash",
            ),
            transport=http.MockTransport(handler),
        )
        tm = ToolManager()
        self.addCleanup(tm.close)
        tm.register(client.make_tool(context_provider=broken_provider))

        done = threading.Event()
        tm.submit("ask_expert", {"question": "6 乘 7 等于多少？"}, callback=lambda _: done.set())
        self.assertTrue(done.wait(3))
        job = tm.snapshot()["jobs"][0]
        self.assertEqual(job["status"], "success")
        self.assertEqual(job["result"]["answer"], "答案是 42。")


class DelegateReActAgentAndRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_openai_react_multi_step_duplicate_guard_and_recursion_block(self):
        requests_seen = []
        executed = []

        def handler(request: http.Request) -> http.Response:
            body = json.loads(request.content.decode("utf-8"))
            requests_seen.append(body)
            turn = len(requests_seen)
            if turn == 1:
                # Model calls weather + attempts recursive ask_expert (must be rejected cleanly).
                return http.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "reasoning_content": "先查上海天气。",
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "weather",
                                                "arguments": json.dumps({"city": "上海"}),
                                            },
                                        },
                                        {
                                            "id": "call_rec",
                                            "type": "function",
                                            "function": {
                                                "name": "ask_expert",
                                                "arguments": json.dumps({"question": "loop"}),
                                            },
                                        },
                                    ],
                                },
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 100,
                            "completion_tokens": 20,
                            "total_tokens": 120,
                            "completion_tokens_details": {"reasoning_tokens": 8},
                        },
                    },
                )
            if turn == 2:
                # Duplicate weather call + valid open_app call.
                return http.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_dup",
                                            "type": "function",
                                            "function": {
                                                "name": "weather",
                                                "arguments": json.dumps({"city": "上海"}),
                                            },
                                        },
                                        {
                                            "id": "call_2",
                                            "type": "function",
                                            "function": {
                                                "name": "open_app",
                                                "arguments": json.dumps({"app": "Notes"}),
                                            },
                                        },
                                    ],
                                },
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 150,
                            "completion_tokens": 25,
                            "total_tokens": 175,
                            "completion_tokens_details": {"reasoning_tokens": 10},
                        },
                    },
                )
            return http.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "上海今天十二度有小雨，已经顺手帮你打开了备忘录。",
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 200,
                        "completion_tokens": 30,
                        "total_tokens": 230,
                        "completion_tokens_details": {"reasoning_tokens": 12},
                    },
                },
            )

        async def executor(name: str, args: dict) -> dict:
            executed.append((name, args))
            if name == "weather":
                return {"location": "上海", "current": 12, "sky": "小雨"}
            if name == "open_app":
                return {"message": "已请求打开 Notes。"}
            raise ToolError("unknown")

        schemas = [
            {
                "type": "function",
                "function": {
                    "name": "weather",
                    "description": "查天气",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "open_app",
                    "description": "打开应用",
                    "parameters": {"type": "object", "properties": {"app": {"type": "string"}}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "ask_expert",
                    "description": "must be filtered out",
                    "parameters": {"type": "object"},
                },
            },
        ]
        client = DelegateClient(
            DelegateConfig(
                enabled=True,
                base_url="https://api.example.com",
                api_key="sk-test-react-12345",
                model="deepseek-flash",
                enable_tools=True,
                max_agent_steps=5,
            ),
            transport=http.MockTransport(handler),
        )
        res = await client.ask(
            "帮我查下上海天气然后顺便打开备忘录",
            available_tools=schemas,
            tool_executor=executor,
        )
        # ask_expert must never be exposed in outbound tools list!
        sent_names = [t["function"]["name"] for t in requests_seen[0]["tools"]]
        self.assertEqual(sent_names, ["weather", "open_app"])
        # Duplicate weather call and recursive ask_expert were NOT executed.
        self.assertEqual(executed, [("weather", {"city": "上海"}), ("open_app", {"app": "Notes"})])
        self.assertEqual(res["steps"], 3)
        self.assertEqual(res["reasoning_tokens"], 30)
        self.assertEqual(res["usage"]["total_tokens"], 525)
        self.assertEqual([a["name"] for a in res["actions"]], ["weather", "ask_expert", "open_app"])
        self.assertEqual(res["actions"][1]["status"], "error")
        self.assertIn("备忘录", res["answer"])

    async def test_anthropic_react_loop_and_step_limit_wrapup(self):
        calls = []

        def handler(request: http.Request) -> http.Response:
            body = json.loads(request.content.decode("utf-8"))
            calls.append(body)
            if len(calls) == 1:
                return http.Response(
                    200,
                    json={
                        "stop_reason": "tool_use",
                        "content": [
                            {"type": "thinking", "thinking": "call weather"},
                            {
                                "type": "tool_use",
                                "id": "tu_1",
                                "name": "weather",
                                "input": {"city": "北京"},
                            },
                        ],
                        "usage": {"input_tokens": 50, "output_tokens": 20},
                    },
                )
            if len(calls) == 2:
                # Still tries another tool at step limit -> triggers wrap-up without tools!
                return http.Response(
                    200,
                    json={
                        "stop_reason": "tool_use",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "tu_2",
                                "name": "weather",
                                "input": {"city": "广州"},
                            }
                        ],
                        "usage": {"input_tokens": 80, "output_tokens": 15},
                    },
                )
            # Wrap-up call has no tools and no consecutive user messages.
            self.assertNotIn("tools", body)
            for prev, cur in zip(body["messages"], body["messages"][1:]):
                self.assertNotEqual(prev["role"], cur["role"])
            return http.Response(
                200,
                json={
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "北京今天晴，零下二度。"}],
                    "usage": {"input_tokens": 90, "output_tokens": 18},
                },
            )

        async def executor(name: str, args: dict) -> dict:
            return {"location": args["city"], "current": -2, "sky": "晴"}

        client = DelegateClient(
            DelegateConfig(
                enabled=True,
                base_url="https://claude.example.com",
                api_key="sk-ant-test-12345",
                model="claude-3-7-sonnet",
                protocol="anthropic",
                enable_tools=True,
                max_agent_steps=2,
            ),
            transport=http.MockTransport(handler),
        )
        res = await client.ask(
            "查北京天气",
            available_tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "description": "查天气",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                    },
                }
            ],
            tool_executor=executor,
        )
        self.assertEqual(len(calls), 3)
        self.assertEqual(res["answer"], "北京今天晴，零下二度。")
        self.assertEqual(res["actions"], [{"name": "weather", "args": {"city": "北京"}, "status": "success"}])

    async def test_studio_delegate_executes_subtool_and_cancels_on_interrupt(self):
        import io
        import time
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        from console_server import Studio

        turn_idx = 0

        def handler(request: http.Request) -> http.Response:
            nonlocal turn_idx
            turn_idx += 1
            if turn_idx == 1:
                return http.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "c1",
                                            "type": "function",
                                            "function": {
                                                "name": "set_volume",
                                                "arguments": json.dumps({"level": 40}),
                                            },
                                        }
                                    ],
                                },
                            }
                        ]
                    },
                )
            return http.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "已帮你把音量调到了百分之四十。",
                            },
                        }
                    ]
                },
            )

        studio = Studio()
        self.addCleanup(studio.manager.close)
        studio.delegate = DelegateClient(
            DelegateConfig(
                enabled=True,
                base_url="https://api.example.com",
                api_key="sk-studio-delegate-9999",
                model="deepseek-flash",
                enable_tools=True,
                routing_mode="prefer_expert",
                filler_enabled=True,
                filler_text="稍等一下。",
            ),
            transport=http.MockTransport(handler),
        )
        studio._register_delegate_tool()
        studio.state["phase"] = "listening"
        studio.child = NS(stdin=io.StringIO())
        studio.action(
            dict(
                op="delegate_update",
                routing_mode="explicit",
                filler_text="我查一下。",
                max_agent_steps=4,
            )
        )
        self.assertIn("/delegate-meta ", studio.child.stdin.getvalue())
        self.assertIn("显式触发", studio.snapshot()["context"]["rendered_static_prompt"])

        with patch("tool_builtin.mac", return_value="40") as mac:
            studio.action(dict(op="tool_run", name="ask_expert", args=dict(question="帮我把音量调到40")))
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                jobs = studio.manager.snapshot()["jobs"]
                ask_jobs = [j for j in jobs if j["name"] == "ask_expert"]
                if ask_jobs and ask_jobs[0]["status"] not in ("pending", "running"):
                    break
                await asyncio.sleep(0.02)
            mac.assert_awaited_once()
        jobs = studio.manager.snapshot()["jobs"]
        sub_jobs = [j for j in jobs if j["name"] == "set_volume"]
        ask_jobs = [j for j in jobs if j["name"] == "ask_expert"]
        self.assertEqual(sub_jobs[0]["origin"], "delegate")
        self.assertEqual(sub_jobs[0]["status"], "success")
        self.assertEqual(ask_jobs[0]["status"], "success")
        self.assertEqual(ask_jobs[0]["result"]["actions"][0]["name"], "set_volume")

    def test_routing_instructions_and_filler_speech_without_underflow(self):
        import numpy as np
        from unittest.mock import patch
        from voice_tools import build_tool_instructions
        from harness_scenarios import VirtualVoiceRig

        smart_prompt = build_tool_instructions(["weather", "ask_expert"], routing_mode="smart", expert_has_tools=True)
        prefer_prompt = build_tool_instructions(["weather", "ask_expert"], routing_mode="prefer_expert", expert_has_tools=True)
        explicit_prompt = build_tool_instructions(["weather", "ask_expert"], routing_mode="explicit", expert_has_tools=True)
        no_expert_prompt = build_tool_instructions(["weather"], routing_mode="smart")
        self.assertIn("双脑分流规则", smart_prompt)
        self.assertIn("复杂优先", prefer_prompt)
        self.assertIn("显式触发", explicit_prompt)
        self.assertNotIn("ask_expert", no_expert_prompt)

        expert_block = (
            "<tool_call>\n<function=ask_expert>\n"
            "<parameter=question>\n分析一个复杂架构问题\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        started = threading.Event()
        cancelled = threading.Event()

        async def slow_expert(_args):
            started.set()
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.set()
            return {"answer": "late"}

        def setup(studio, _tmp):
            studio.manager.replace_prefix(
                "ask_expert",
                [
                    Tool(
                        "ask_expert",
                        "深度推理",
                        "expert",
                        {
                            "type": "object",
                            "properties": {"question": {"type": "string", "minLength": 1}},
                            "required": ["question"],
                        },
                        slow_expert,
                        "deepseek-flash",
                        timeout=20,
                        allow_auto=True,
                    )
                ],
            )

        with patch.dict(
            os.environ,
            {
                "RV_DELEGATE_META": json.dumps(
                    {
                        "routing_mode": "smart",
                        "enable_tools": True,
                        "filler_enabled": True,
                        "filler_text": "我想一下。",
                    },
                    ensure_ascii=False,
                )
            },
        ):
            with VirtualVoiceRig(
                [(expert_block, "最终结论。")],
                studio_setup=setup,
                buffer_sec=0.01,
            ) as rig:
                rig.policy.feed(rig.session, "TAKEN")
                rig.policy.feed(rig.session, "END")
                for _ in range(80):
                    rig.session.advance()
                self.assertTrue(started.wait(2))
                # Filler audio was enqueued immediately while ask_expert is still running!
                self.assertGreater(rig.out.written, 0)
                # Drain filler audio completely, plus extra pulls during silent wait -> ZERO underflows!
                buf = np.empty(512, dtype=np.float32)
                for _ in range(10):
                    rig.out.pull(buf)
                self.assertEqual(rig.out.underflows, 0)
                self.assertFalse(rig.out.has_audio_in_flight)
                # Filler must NOT pollute spoken history!
                self.assertEqual(rig.session.phrases, [])
                # Ordinary user speech after filler drains still interrupts ask_expert cleanly!
                rig.policy.feed(rig.session, "SPEAK")
                self.assertTrue(rig.session.listening)
                self.assertTrue(cancelled.wait(2))
                self.assertEqual(rig.thinker.spoken_turns, [""])

    def test_ask_expert_prioritized_first_in_schemas_and_prompt(self):
        from console_server import Studio
        from voice_tools import build_tool_instructions

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_path = root / "delegate.local.json"
            DelegateConfig(
                enabled=True,
                base_url="http://127.0.0.1:8080",
                api_key="sk-order-secret-1234",
                model="deepseek-flash",
                routing_mode="prefer_expert",
            ).save(cfg_path)
            studio = Studio(
                policy_path=root / "tool_policies.json",
                context_path=root / "context_profile.local.json",
                delegate_path=cfg_path,
            )
            try:
                names = [s["function"]["name"] for s in studio.manager.schemas()]
                self.assertGreaterEqual(len(names), 2)
                self.assertEqual(names[0], "ask_expert")

                # Must remain first after delegate_update re-registers the tool.
                studio.action(dict(op="delegate_update", routing_mode="smart", filler_text="稍等一下。"))
                names_after = [s["function"]["name"] for s in studio.manager.schemas()]
                self.assertEqual(names_after[0], "ask_expert")
            finally:
                studio.manager.close()

        inst = build_tool_instructions(
            ["ask_expert", "weather"], routing_mode="prefer_expert", expert_has_tools=True
        )
        self.assertTrue(inst.startswith("【工具调用硬规则】"))
        self.assertLess(inst.index("【双脑分流规则·复杂优先】"), inst.index("拿到工具结果后"))

    def test_empty_promise_auto_escalates_to_ask_expert_without_false_positives(self):
        from voice_tools import ToolReply, _should_auto_escalate_expert
        from harness_scenarios import VirtualVoiceRig

        positives = [
            "行，那我给你整点不常规的！先搜一下香港小众美食。",
            "哎哟，刚手滑没点下去，这就给你补上！香港小众美食走起。",
            "哎哟，我这手怎么总慢半拍，现在真搜，香港小众美食这就来。",
            "行吧，这次真没手滑，正在给你搜香港小众美食，等我两秒啊！",
            "哎哟，这波真没糊弄你，我现在就查香港小众美食，马上给你报菜名！",
            "哎哟喂，我这不是真查嘛，刚卡了一下，香港小众美食这就给你整明白。",
            "哎哟，你说得对，我这就用专家模式给你整！故宫明天阴，最高十五度。",
        ]
        for text in positives:
            self.assertTrue(_should_auto_escalate_expert(text), msg=f"should trigger: {text}")

        negatives = [
            "今天天气真不错呀！",
            "明天香港毛毛雨，最高二十度，记得带伞。",
            "你可以先查一下官网看看。",
            "要不要我先帮你搜一下？",
            "我上次查到这家店在湾仔。",
            "专家建议早睡早起，别熬夜了。",
            "你真查清楚了吗？",
            "a < b 而且 c > d。",
        ]
        for text in negatives:
            self.assertFalse(_should_auto_escalate_expert(text), msg=f"false positive: {text}")

        # ToolReply unit check: when ask_expert is NOT in schemas, never escalate.
        class _FakeDraft:
            def __init__(self, text, resumed_text=""):
                self.content = text
                self.resumed_text = resumed_text
                self.done = False
                self.resumes = []

            def step(self, *, max_decode_tokens=2):
                out = self.content[:max_decode_tokens]
                self.content = self.content[max_decode_tokens:]
                self.done = not self.content
                return [out] if out else []

            def resume_tool(self, block, result, *, history_exchanges=None):
                self.resumes.append((block, result))
                self.content = self.resumed_text
                self.done = False

            def cancel(self):
                self.done = True

        events = []
        draft_no_expert = _FakeDraft("行，先搜一下香港小众美食。")
        reply_no_expert = ToolReply(
            draft_no_expert,
            {"weather": {"type": "object", "properties": {"location": {"type": "string"}}}},
            lambda kind, **kw: events.append((kind, kw)),
            max_steps=3,
        )
        spoken_parts = []
        while not reply_no_expert.done:
            spoken_parts.extend(reply_no_expert.step(max_decode_tokens=4))
        self.assertIsNone(reply_no_expert.call)
        self.assertEqual("".join(spoken_parts), "行，先搜一下香港小众美食。")

        # End-to-end VirtualVoiceRig: empty promise plays preamble AND runs ask_expert in parallel!
        expert_calls = []

        async def fast_expert(args):
            expert_calls.append(dict(args))
            await asyncio.sleep(0.02)
            return {"answer": "推荐深水埗合益泰肠粉和九龙城公和豆品厂。"}

        def setup(studio, _tmp):
            studio.manager.replace_prefix(
                "ask_expert",
                [
                    Tool(
                        "ask_expert",
                        "深度推理",
                        "expert",
                        {
                            "type": "object",
                            "properties": {"question": {"type": "string", "minLength": 1}},
                            "required": ["question"],
                        },
                        fast_expert,
                        "deepseek-flash",
                        timeout=20,
                        allow_auto=True,
                    )
                ],
                front=True,
            )

        with VirtualVoiceRig(
            [
                (
                    "行，那我给你整点不常规的！先搜一下香港小众美食。",
                    "香港深水埗合益泰肠粉超绝。",
                )
            ],
            studio_setup=setup,
            buffer_sec=0.01,
        ) as rig:
            spoken = rig.run_turn(wait_tools_timeout=5.0)
            self.assertEqual(len(expert_calls), 1)
            self.assertIn("香港小众美食", expert_calls[0]["question"])
            self.assertEqual(len(rig.thinker.resumed_calls), 1)
            resumed_block, resumed_payload, _ = rig.thinker.resumed_calls[0]
            self.assertIn("<function=ask_expert>", resumed_block)
            self.assertIn("合益泰肠粉", resumed_payload["answer"])
            self.assertIn("先搜一下香港小众美食", spoken)
            self.assertIn("合益泰肠粉", spoken)
            self.assertEqual(rig.out.underflows, 0)


if __name__ == "__main__":
    unittest.main()
