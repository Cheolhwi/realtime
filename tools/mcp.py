"""Opt-in MCP stdio client. Only local configuration can specify executables."""

import asyncio
from contextlib import asynccontextmanager
from functools import partial
import json
import os
from pathlib import Path
import re
import shutil
import signal

from tools.manager import Tool, ToolError

VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")


class Client:
    def __init__(self, process):
        self.proc = process
        self.sequence = 0

    async def send(self, **fields):
        packet = json.dumps(dict(jsonrpc="2.0", **fields), allow_nan=False)
        self.proc.stdin.write(packet.encode() + b"\n")
        await self.proc.stdin.drain()

    async def request(self, method, **params):
        self.sequence += 1
        await self.send(id=self.sequence, method=method, params=params)
        while line := await self.proc.stdout.readline():
            msg = json.loads(line)
            if msg.get("jsonrpc") != "2.0":
                break
            if "method" in msg:
                if "id" in msg:
                    if msg["method"] == "ping":
                        await self.send(id=msg["id"], result={})
                    else:
                        await self.send(
                            id=msg["id"], error=dict(code=-32601, message="Unsupported")
                        )
                continue
            if msg.get("id") != self.sequence or not isinstance(
                msg.get("result"), dict
            ):
                break
            return msg["result"]
        raise ToolError("MCP 服务中断或返回错误。")


@asynccontextmanager
async def connect(server):
    # Inherit the user's shell environment (proxy, PATH, etc.), stripping internal IPC vars and host secrets.
    env = os.environ.copy()
    for key in (
        "REALTIME_CONSOLE",
        "RV_EVENT_PREFIX",
        "RV_TOOL_SCHEMAS",
        "RV_CONTEXT_CONFIG",
        "RV_DELEGATE_META",
        "RV_MEMORY_PATH",
        "RV_DELEGATE_API_KEY",
        "BRAVE_SEARCH_API_KEY",
    ):
        env.pop(key, None)
    env.update(server.get("env", {}))
    cmd = server["command"]
    executable = shutil.which(cmd, path=env.get("PATH")) or cmd
    try:
        proc = await asyncio.create_subprocess_exec(
            executable,
            *server.get("args", []),
            env=env,
            start_new_session=True,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            limit=512 * 1024,
        )
    except FileNotFoundError:
        raise ToolError(f"找不到 MCP 命令：{server['command']}") from None
    try:
        client = Client(proc)
        info = await client.request(
            "initialize",
            protocolVersion=VERSIONS[0],
            capabilities={},
            clientInfo=dict(name="realtime_voice", version="1"),
        )
        if not isinstance(info.get("protocolVersion"), str) or "tools" not in info.get(
            "capabilities", {}
        ):
            raise ToolError("MCP 服务未声明 tools 能力。")
        await client.send(method="notifications/initialized")
        yield client
    finally:
        proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), 0.25)
        except asyncio.TimeoutError:
            pass
        finally:
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (PermissionError, ProcessLookupError):
                    if proc.returncode is None:
                        proc.kill()
                await proc.communicate()


async def call(server, name, args):
    async with connect(server) as client:
        data = await client.request("tools/call", name=name, arguments=args)
        text = "\n".join(
            item["text"]
            for item in data.get("content", [])
            if item.get("type") == "text"
        )
        if not text and "structuredContent" in data:
            text = json.dumps(data["structuredContent"], ensure_ascii=False)
        if data.get("isError"):
            raise ToolError(text[:200] if text else "MCP 工具报告执行失败。")
        if not text:
            raise ToolError("MCP 工具没有返回可用文本。")
        return dict(text=text[:16000])


async def discover(path: Path):
    if not path.is_file():
        raise ToolError("请先在项目目录配置 mcp.local.json。")
    servers = json.loads(path.read_text()).get("mcpServers")
    if not isinstance(servers, dict) or not servers:
        raise ToolError("请在 mcp.local.json 中配置至少一个 MCP 服务。")
    tools = []
    for alias, server in servers.items():
        cmd = server.get("command") if isinstance(server, dict) else None
        args = server.get("args", []) if isinstance(server, dict) else None
        env = server.get("env", {}) if isinstance(server, dict) else None
        if (
            not re.fullmatch(r"[a-zA-Z][\w-]{0,23}", alias, flags=re.ASCII)
            or not isinstance(cmd, str)
            or not cmd.strip()
            or not isinstance(args, list)
            or not all(isinstance(arg, str) for arg in args)
            or not isinstance(env, dict)
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items())
        ):
            raise ToolError("请检查 MCP 服务标识、命令、参数列表和 env 配置。")
        wanted = server.get("tools")
        if wanted is not None and (
            not isinstance(wanted, list)
            or not wanted
            or not all(isinstance(n, str) for n in wanted)
        ):
            raise ToolError("MCP 的 tools 白名单若填写，必须是非空字符串列表。")
        remaining = set(wanted) if wanted is not None else None
        async with connect(server) as client:
            params = {}
            while remaining is None or remaining:
                page = await client.request("tools/list", **params)
                for spec in page.get("tools", []):
                    name = spec["name"]
                    if remaining is not None:
                        if name not in remaining:
                            continue
                        remaining.remove(name)
                    schema = spec.get("inputSchema") or {
                        "type": "object",
                        "properties": {},
                    }
                    desc = (spec.get("description") or name)[:240]
                    ann = spec.get("annotations")
                    destructive = (
                        isinstance(ann, dict) and ann.get("destructiveHint") is True
                    )
                    tool = Tool(
                        f"mcp_{alias}_{name}",
                        name,
                        desc,
                        schema,
                        partial(call, server, name),
                        f"MCP · {alias}",
                        timeout=20,
                        allow_auto=not destructive,
                    )
                    if re.search(
                        r"<\|[^|]{1,40}\|>",
                        json.dumps(tool.schema(), ensure_ascii=False),
                    ):
                        raise ToolError("MCP 声明中包含模型保留标记。")
                    tools.append(tool)
                if not page.get("nextCursor"):
                    break
                params = {"cursor": page["nextCursor"]}
        if remaining:
            raise ToolError(f"MCP 服务 {alias} 未提供白名单中的全部工具。")
    if (
        len(tools) > 64
        or len(json.dumps([t.schema() for t in tools], ensure_ascii=False).encode())
        > 65536
    ):
        raise ToolError("MCP 工具声明过长，可用 tools 字段筛选常用工具。")
    return tools
