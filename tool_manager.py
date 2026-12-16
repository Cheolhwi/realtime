"""Small async tool registry. No model, microphone or HTTP server dependencies."""

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
import json
import math
import re
import secrets
import threading
import time
from typing import Awaitable, Callable


class ToolError(ValueError):
    """A short message safe for the operator and the voice assistant."""


@dataclass(frozen=True)
class Tool:
    name: str
    title: str
    description: str
    parameters: dict
    run: Callable[[dict], Awaitable[dict]]
    source: str
    timeout: float = 12
    allow_auto: bool = True

    def schema(self):
        return dict(
            type="function",
            function=dict(
                name=self.name, description=self.description, parameters=self.parameters
            ),
        )


def validate(value, schema):
    """Check the JSON types used by the console and Fish. MCP also validates on call."""
    if "oneOf" in schema:
        matches = 0
        for option in schema["oneOf"]:
            try:
                validate(value, option)
                matches += 1
            except ToolError:
                continue
        if matches != 1:
            raise ToolError("请选择且只填写一组有效参数。")
    kind = schema.get("type")
    valid = {
        "string": isinstance(value, str),
        "integer": type(value) is int,
        "number": type(value) in (int, float) and math.isfinite(value),
        "boolean": type(value) is bool,
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "null": value is None,
    }
    if kind and not any(
        valid.get(k) for k in (kind if isinstance(kind, list) else [kind])
    ):
        raise ToolError("参数类型不正确或内容为空。")
    if "enum" in schema and value not in schema["enum"]:
        raise ToolError("参数不在允许范围内。")
    if isinstance(value, str):
        min_len = schema.get("minLength", 0)
        max_len = schema.get("maxLength")
        if (
            len(value) < min_len
            or (min_len > 0 and not value.strip())
            or (max_len is not None and len(value) > max_len)
        ):
            raise ToolError("参数长度不合适。")
        if "\x00" in value:
            raise ToolError("参数含无效空字符。")
    if type(value) in (float, int):
        if (
            not schema.get("minimum", -math.inf)
            <= value
            <= schema.get("maximum", math.inf)
        ):
            raise ToolError("数值超出范围。")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        if not set(schema.get("required", ())).issubset(value):
            raise ToolError("缺少必填参数。")
        for key, item in value.items():
            if key in props:
                validate(item, props[key])
            elif schema.get("additionalProperties") is False:
                raise ToolError("包含未知参数。")
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for item in value:
            validate(item, schema["items"])


ACTIVE = {"pending", "running"}


@dataclass
class Job:
    tool: Tool
    args: dict
    origin: str
    id: str = field(default_factory=lambda: secrets.token_hex(12))
    created: float = field(default_factory=time.monotonic)
    at: str = field(default_factory=lambda: time.strftime("%H:%M:%S"))
    status: str = "pending"
    result: dict | None = None
    elapsed_ms: int | None = None
    deadline: float = 0
    future: object = None
    callback: Callable | None = None

    def public(self):
        return dict(
            id=self.id,
            name=self.tool.name,
            title=self.tool.title,
            source=self.tool.source,
            args=self.args,
            origin=self.origin,
            at=self.at,
            status=self.status,
            result=self.result,
            elapsed_ms=self.elapsed_ms,
        )


class ToolManager:
    """Serialize state changes, never hold the registry lock across I/O or callbacks."""

    def __init__(self, approval_timeout=45):
        self.lock = threading.RLock()
        self.tools = {}
        self.policies = {}
        self.jobs = OrderedDict()
        self.approval_timeout = approval_timeout
        self.loop = None
        self.closed = False

    def register(self, tool):
        with self.lock:
            if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_.-]{0,95}", tool.name):
                raise ToolError("工具名称无效。")
            if tool.name in self.tools:
                raise ToolError("工具名重复。")
            if not 0 < tool.timeout <= 120 or tool.parameters.get("type") != "object":
                raise ToolError("工具声明无效。")
            if not asyncio.iscoroutinefunction(tool.run):
                raise ToolError("工具处理函数必须是异步函数。")
            self.tools[tool.name] = tool
            self.policies[tool.name] = "auto" if tool.allow_auto else "ask"

    def replace_prefix(self, prefix, tools, *, front=False):
        check = ToolManager()
        for tool in tools:
            check.register(tool)
        with self.lock:
            removed = [n for n in list(self.tools) if n.startswith(prefix)]
            for name in removed:
                for job in self.jobs.values():
                    if job.tool.name == name and job.status in ACTIVE:
                        self._finish(job, "cancelled", {"error": "工具配置已重新加载。"})
                del self.tools[name]
                del self.policies[name]
            if front and tools:
                existing_tools = dict(self.tools)
                existing_policies = dict(self.policies)
                self.tools.clear()
                self.policies.clear()
                for tool in tools:
                    self.register(tool)
                self.tools.update(existing_tools)
                self.policies.update(existing_policies)
            else:
                for tool in tools:
                    self.register(tool)

    def schemas(self):
        with self.lock:
            return [
                t.schema()
                for t in self.tools.values()
                if self.policies[t.name] != "off"
            ]

    def snapshot(self):
        with self.lock:
            return dict(
                tools=[
                    dict(
                        name=t.name,
                        title=t.title,
                        description=t.description,
                        parameters=t.parameters,
                        source=t.source,
                        timeout=t.timeout,
                        auto=t.allow_auto,
                        policy=self.policies[t.name],
                    )
                    for t in self.tools.values()
                ],
                jobs=[j.public() for j in reversed(self.jobs.values())],
            )

    def configure(self, name, policy):
        with self.lock:
            if name not in self.tools or policy not in ("off", "ask", "auto"):
                raise ToolError("该工具不支持此权限。")
            self.policies[name] = policy
            if policy == "off":
                for job in self.jobs.values():
                    if job.tool.name == name and job.status in ACTIVE:
                        self._finish(job, "cancelled", {"error": "工具已停用。"})

    def schedule(self, factory):
        with self.lock:
            if self.closed:
                raise ToolError("工具服务已停止。")
            if self.loop is None:
                self.loop = asyncio.new_event_loop()
                self.slots = asyncio.Semaphore(8)
                self.thread = threading.Thread(
                    target=self._serve, daemon=True, name="tools"
                )
                self.thread.start()
            return asyncio.run_coroutine_threadsafe(factory(), self.loop)

    def _serve(self):
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_forever()
        finally:
            tasks = asyncio.all_tasks(self.loop)
            for task in tasks:
                task.cancel()
            self.loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
            self.loop.run_until_complete(self.loop.shutdown_asyncgens())
            self.loop.close()

    def submit(self, name, args, *, origin="console", callback=None):
        with self.lock:
            if self.closed or self.policies.get(name, "off") == "off":
                raise ToolError("工具不可用或已停用。")
            if sum(j.status in ACTIVE for j in self.jobs.values()) >= 16:
                raise ToolError("工具繁忙，请稍后再试。")
            tool = self.tools[name]
            try:
                encoded = json.dumps(args, allow_nan=False, ensure_ascii=False)
                if len(encoded.encode()) > 65536:
                    raise ToolError("参数过长。")
                args = json.loads(encoded)
                validate(args, tool.parameters)
            except ToolError:
                raise
            except (ValueError, TypeError, OverflowError, RecursionError):
                raise ToolError("参数格式无效。") from None
            while len(self.jobs) >= 40:
                del self.jobs[
                    next(k for k, j in self.jobs.items() if j.status not in ACTIVE)
                ]
            job = Job(tool, args, origin, callback=callback)
            self.jobs[job.id] = job
            if self.policies[name] == "auto":
                self._start(job)
            else:
                job.deadline = job.created + self.approval_timeout
                job.future = self.schedule(lambda: self._expire(job))
            return job.id

    async def _expire(self, job):
        await asyncio.sleep(max(0, job.deadline - time.monotonic()))
        with self.lock:
            if job.status == "pending":
                self._finish(
                    job, "timeout", {"error": "等待审批超时，未执行。"}, cancel=False
                )

    def decide(self, job_id, decision):
        with self.lock:
            job = self.jobs.get(job_id)
            if not job or job.status not in ACTIVE:
                raise ToolError("请求已结束或不存在。")
            if decision == "cancel":
                self._finish(job, "cancelled", {"error": "已取消等待。"})
            elif job.status != "pending" or decision not in ("approve", "deny"):
                raise ToolError("此请求无法审批。")
            elif time.monotonic() >= job.deadline:
                self._finish(job, "timeout", {"error": "等待审批超时，未执行。"})
            elif decision == "deny":
                self._finish(job, "denied", {"error": "已拒绝，未执行。"})
            else:
                job.future.cancel()
                self._start(job)

    def _start(self, job):
        job.status = "running"
        job.deadline = time.monotonic() + job.tool.timeout
        job.future = self.schedule(lambda: self._execute(job))

    def _execution_timeout(self, job):
        # Publish the deadline independently of subprocess/network cleanup.
        with self.lock:
            if job.status == "running":
                self._finish(job, "timeout", {"error": "工具执行超时，无法确认结果。"})

    async def _execute(self, job):
        timer = self.loop.call_later(
            max(0, job.deadline - time.monotonic()), self._execution_timeout, job
        )
        try:
            async with self.slots:
                if job.status != "running" or time.monotonic() >= job.deadline:
                    raise TimeoutError
                result = await job.tool.run(dict(job.args))
                if not isinstance(result, dict):
                    raise ToolError("工具返回的数据格式无效。")
                encoded = json.dumps(
                    result, ensure_ascii=False, allow_nan=False
                ).encode()
                if len(encoded) > 65536 and isinstance(result.get("text"), str):
                    result = {**result, "text": result["text"][:16000] + "…"}
                    encoded = json.dumps(
                        result, ensure_ascii=False, allow_nan=False
                    ).encode()
                if len(encoded) > 262144:
                    raise ToolError("工具返回的数据过大。")
                if time.monotonic() >= job.deadline:
                    raise TimeoutError
            status = "success"
        except asyncio.CancelledError:
            status, result = "cancelled", {"error": "已取消等待。"}
        except TimeoutError:
            status, result = "timeout", {"error": "工具执行超时，无法确认结果。"}
        except ToolError as exc:
            status, result = "error", {"error": str(exc)[:200]}
        except Exception as exc:
            detail = " ".join(str(exc).split())
            msg = f"工具调用失败（{type(exc).__name__}" + (
                f": {detail}" if detail else ""
            ) + "）"
            status, result = "error", {"error": msg[:200]}
        finally:
            timer.cancel()
        with self.lock:
            if job.status == "running":
                self._finish(job, status, result, cancel=False)

    def _finish(self, job, status, result, *, cancel=True):
        job.status, job.result = status, result
        job.elapsed_ms = round((time.monotonic() - job.created) * 1000)
        if cancel:
            job.future.cancel()
        job.future = None
        if job.callback:
            # A slow console pipe must not stall unrelated jobs or approvals.
            threading.Thread(
                target=job.callback, args=(job.public(),), daemon=True
            ).start()
            job.callback = None

    def clear(self):
        with self.lock:
            self.jobs = OrderedDict(
                (k, j) for k, j in self.jobs.items() if j.status in ACTIVE
            )

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            for job in self.jobs.values():
                if job.status in ACTIVE:
                    self._finish(job, "cancelled", {"error": "工具服务已停止。"})
            if self.loop:
                self.loop.call_soon_threadsafe(self.loop.stop)
        if self.loop:
            self.thread.join(timeout=3)
