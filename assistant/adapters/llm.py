"""大模型适配器:对上层只暴露统一接口,底层可替换任意厂商。

当前接入:阿里百炼(DashScope)OpenAI 兼容模式。

模型二分路由(见 config.ModelRouting):
- 复杂任务(主对话、工具决策、多模态、深度推理)→ qwen4-max
- 简单任务(摘要压缩、被动采集提炼、去重判断、再固化反馈)→ qwen3.8-flash

两者共用 LLMConfig(LLM_API_KEY 优先,回落 DASHSCOPE_API_KEY),只切 model 名。调用方通过
``simple=True`` 显式声明走 flash,默认走 max,避免误把主对话路由到 flash。

流式输出:``stream_raw`` 直接转发增量块给上层,用于"边生成边发"降低感知延迟,
主对话(含工具循环与工具后的补答)全走这条路;``chat`` 是非流式一次性调用,
只跑后台批处理任务(摘要/提炼/访谈/画像)。

长度约束分三个旋钮(见 config):``LLM_MAX_TOKENS`` 管主对话可见正文(默认
0 = 不限),``LLM_MAX_TOKENS_TASK`` 管后台任务正文(默认 800),
``LLM_THINKING_BUDGET`` 管思维链(默认 1000)。思考必须单独掐:百炼的思维链
默认放到模型最大长度,只放开正文上限而不掐思考,模型会一直想不出正文
(实测 300 秒思考 3.2 万字、正文 0 字)。
"""
from collections.abc import Iterator
from typing import List

from openai import OpenAI

from assistant.config import (
    MODEL_ROUTING,
    LLMConfig,
    LLM_MAX_TOKENS,
    LLM_MAX_TOKENS_SIMPLE,
    LLM_MAX_TOKENS_TASK,
    LLM_THINKING_BUDGET,
)


class _DeltaStream:
    """流式 delta 迭代器,额外把本次生成的 finish_reason 暴露出来。

    生成器函数内部拿不到自身的 gen 对象,没法在迭代末尾回写属性,
    所以用一个小类包一层。用法:
        stream = llm.stream_raw(messages)
        for delta in stream: ...
        if stream.finish_reason == "length": ...   # 被 max_tokens 掐断了
    """

    def __init__(self, resp):
        self._resp = resp
        self.finish_reason: str | None = None

    def __iter__(self):
        for chunk in self._resp:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            # 最后一个分片才带 finish_reason
            if getattr(choice, "finish_reason", None):
                self.finish_reason = choice.finish_reason
            delta = choice.delta
            if delta is not None and (delta.content or delta.tool_calls):
                yield delta


class LLMAdapter:
    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig()
        if not self.config.api_key:
            raise RuntimeError(
                "未找到 LLM_API_KEY / DASHSCOPE_API_KEY。请设置系统环境变量或在 .env 中配置。"
            )
        self._client = OpenAI(
            base_url=self.config.base_url, api_key=self.config.api_key
        )

    def _model(self, simple: bool) -> str:
        """按 simple 标志返回模型名。simple=True → flash,否则 → max。"""
        return MODEL_ROUTING.simple if simple else MODEL_ROUTING.complex

    def _max_tokens(self, simple: bool, one_shot: bool = False) -> int:
        """按 simple / one_shot 标志返回 max_tokens 上限;<=0 表示不限(不传给 API)。

        不传而不是传一个很大的数:后者仍然会在模型写到那个数时硬切,
        而我们要的是"模型自己说完了为止"(finish_reason 永远是 stop)。

        one_shot=True(chat 这条路)是一次性后台任务:访谈追问、访谈沉淀、
        会话纪要、灵魂档案。它们的提示词都要求简短输出或只输出 JSON,跟着主
        对话一起放开没好处——上限一没,每轮就把 thinking_budget 那点思考预算
        烧满,访谈每答一题都多等几秒。主对话走 stream_raw,才用放开的那个。
        """
        if simple:
            return LLM_MAX_TOKENS_SIMPLE
        return LLM_MAX_TOKENS_TASK if one_shot else LLM_MAX_TOKENS

    def _extra_body(self, simple: bool, cap: int = 0) -> dict | None:
        """思考预算 thinking_budget:只掐推理过程,不掐可见正文。

        百炼默认把思维链放到模型的最大长度,不传 max_tokens 时模型会一直想:
        实测 300 秒里思考写了 3.2 万字、正文一个字没出。预算掐到 1000 token
        后首字 8.7s 就到,正文能一路写到 1.8 万字自然 stop——这正是"不限制
        输出长度"想要的效果。

        非标准参数必须走 extra_body:直接当 kwarg 传 OpenAI SDK 会 TypeError。
        只给主对话(complex)加:简单任务那条路没实测过 flash 对这个参数的反应,
        而它跑的是后台摘要/提炼,报 400 没人看得见。

        cap 是本次请求同时下发的 max_tokens。qwen4-max 起严格校验
        max_completion_tokens > thinking_budget,不满足直接 400;所以传了上限
        就把预算夹到 cap-1。qwen3.8-max 不校验,这条夹取对它是无损的。
        """
        if simple or LLM_THINKING_BUDGET <= 0:
            return None
        budget = LLM_THINKING_BUDGET
        if cap > 0:
            budget = min(budget, cap - 1)
        if budget <= 0:
            return None
        return {"thinking_budget": budget}

    def stream(self, messages: List[dict], simple: bool = False) -> Iterator[str]:
        """流式调用,逐段产出文本。simple=True 走 flash。"""
        for delta in self.stream_raw(messages, simple=simple):
            if delta.content:
                yield delta.content

    def stream_raw(self, messages: List[dict], tools: List[dict] | None = None,
                   simple: bool = False):
        """流式调用,产出原始 delta(含工具调用分片),供工具循环使用。

        simple=True 时走 flash 模型(用于后台摘要/提炼类任务)。
        注意:工具调用场景必须 simple=False(主对话路径)。

        返回的生成器对象带 ``finish_reason`` 属性:迭代结束后可读,
        ``"length"`` 表示这次输出是被 max_tokens 掐断的(正文停在半句),
        调用方据此决定续写。用法:
            gen = llm.stream_raw(messages)
            for delta in gen: ...
            if gen.finish_reason == "length": ...
        """
        kwargs = {
            "model": self._model(simple),
            "messages": messages,
            "stream": True,
        }
        cap = self._max_tokens(simple)
        if cap > 0:
            kwargs["max_tokens"] = cap
        extra = self._extra_body(simple, cap)
        if extra:
            kwargs["extra_body"] = extra
        if tools:
            kwargs["tools"] = tools
        resp = self._client.chat.completions.create(**kwargs)
        return _DeltaStream(resp)

    def chat(
        self,
        messages: List[dict],
        simple: bool = False,
        max_tokens: int = 0,
        timeout: float | None = None,
    ) -> str:
        """一次性调用,返回完整文本。simple=True 走 flash。

        这条路只跑后台任务(摘要/提炼/访谈),正文上限用 LLM_MAX_TOKENS_TASK。
        max_tokens>0 时覆盖默认上限(清单逐项提炼等长输出任务用)。
        timeout: 单次请求超时(秒);批处理不该无限等待时传入,默认沿用客户端超时。
        """
        kwargs = {
            "model": self._model(simple),
            "messages": messages,
        }
        cap = max_tokens if max_tokens > 0 else self._max_tokens(simple, one_shot=True)
        if cap > 0:
            kwargs["max_tokens"] = cap
        extra = self._extra_body(simple, cap)
        if extra:
            kwargs["extra_body"] = extra
        if timeout is not None:
            kwargs["timeout"] = timeout
        resp = self._client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""
