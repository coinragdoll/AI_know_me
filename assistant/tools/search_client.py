"""搜索 MCP 客户端:以 Streamable HTTP 直连百炼联网搜索 MCP,对核心暴露同步接口。

MCP SDK 是异步的,这里用独立后台线程 + 事件循环做同步↔异步桥接,
外部通过 run_coroutine_threadsafe 同步调用。
服务不可用时由核心侧降级为无搜索模式,不影响基础对话。

使用 DASHSCOPE_API_KEY(Bearer 鉴权),无需额外凭证;套餐 key 不适用 MCP。
每次调用新开一条短连接:远程长连接可能被网关闲置断开,短连接更稳,
握手开销(~0.4s)相对搜索本身可忽略。
"""
import asyncio
import logging
import os
import threading
from concurrent.futures import TimeoutError as FuturesTimeoutError

log = logging.getLogger("mcp")

# 百炼联网搜索 MCP(Streamable HTTP);工具名 bailian_web_search,连接后动态获取
DEFAULT_SEARCH_MCP_URL = "https://dashscope.aliyuncs.com/api/v1/mcps/WebSearch/mcp"
TOOL_RESULT_LIMIT = 8000
# 搜索同步阻塞在回复链路上,超时给短一点:失败即降级,绝不拖垮整轮对话
SEARCH_TIMEOUT = float(os.getenv("SEARCH_TIMEOUT", "25"))

_client = None
_lock = threading.Lock()


def get_search_client() -> "McpSearchClient":
    """获取全局单例;启动失败时抛异常,由调用方决定降级。"""
    global _client
    with _lock:
        if _client is None:
            client = McpSearchClient()
            client.connect()
            _client = client
        return _client


class McpSearchClient:
    def __init__(self):
        self._loop = None
        self._url = None
        self._headers = None
        self._ready = threading.Event()
        self._error = None
        self._openai_tools = []

    def connect(self, timeout: float = 30.0):
        """连接远程 MCP 服务、拉取工具清单,失败抛 RuntimeError。"""
        threading.Thread(target=self._run, daemon=True).start()
        if not self._ready.wait(timeout):
            raise RuntimeError("搜索 MCP 连接超时")
        if self._error:
            raise RuntimeError(f"搜索 MCP 连接失败: {self._error}")

    def _run(self):
        try:
            asyncio.run(self._amain())
        except Exception as e:  # noqa: BLE001
            self._error = e
            self._ready.set()

    async def _amain(self):
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        api_key = os.getenv("DASHSCOPE_API_KEY", "")
        if not api_key:
            self._error = RuntimeError("缺少 DASHSCOPE_API_KEY,无法连接搜索 MCP")
            self._ready.set()
            return
        self._url = os.getenv("SEARCH_MCP_URL", DEFAULT_SEARCH_MCP_URL)
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._loop = asyncio.get_running_loop()
        try:
            # 启动时连一次拿工具清单;之后每次调用另开短连接(见 _acall)
            async with streamablehttp_client(
                self._url, headers=self._headers
            ) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    # MCP 工具 schema 转成 OpenAI function calling 格式
                    self._openai_tools = [
                        {
                            "type": "function",
                            "function": {
                                "name": t.name,
                                "description": t.description or "",
                                "parameters": t.inputSchema
                                or {"type": "object", "properties": {}},
                            },
                        }
                        for t in tools.tools
                    ]
        except Exception as e:  # noqa: BLE001
            self._error = e
            self._ready.set()
            return
        self._ready.set()
        log.info(
            "搜索 MCP 已连接(%s),可用工具: %s",
            self._url,
            [t["function"]["name"] for t in self._openai_tools],
        )
        await asyncio.Event().wait()  # 常驻事件循环,供同步调用调度

    def openai_tools(self):
        return self._openai_tools

    def call(self, name: str, arguments: dict) -> str:
        """同步调用 MCP 工具,返回文本结果;超时即取消底层协程并抛出。"""
        if not self._loop:
            raise RuntimeError("搜索 MCP 未连接")
        future = asyncio.run_coroutine_threadsafe(
            self._acall(name, arguments), self._loop
        )
        try:
            return future.result(timeout=SEARCH_TIMEOUT)
        except FuturesTimeoutError:
            future.cancel()  # 别让超时的搜索在后台继续占着事件循环
            raise TimeoutError(
                f"搜索工具 {name} 调用超时({SEARCH_TIMEOUT:.0f}s)"
            )

    async def _acall(self, name: str, arguments: dict) -> str:
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        async with streamablehttp_client(
            self._url, headers=self._headers
        ) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(name, arguments)
        parts = [
            c.text for c in result.content if getattr(c, "type", "") == "text"
        ]
        text = "\n".join(parts).strip()
        if len(text) > TOOL_RESULT_LIMIT:
            text = text[:TOOL_RESULT_LIMIT] + "\n(内容过长已截断)"
        return text or "工具未返回内容。"
