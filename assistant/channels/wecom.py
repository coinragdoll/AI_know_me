"""企业微信通道:智能机器人长连接 API 模式。

- 无需公网服务器,程序主动向企业微信发起 WebSocket 连接;
- 依赖官方 SDK(wecom-aibot-python-sdk),自带心跳保活与断线重连;
- 本通道只做消息搬运,对话逻辑全部委托给 AssistantCore。
"""
import asyncio
import logging
from datetime import datetime

from aibot import WSClient, WSClientOptions, generate_req_id

from assistant.config import WeComConfig
from assistant.core.assistant import AssistantCore
from assistant.storage.logfile import attach_file_log

log = logging.getLogger("wecom")

# 流式更新节流:每累计新增 N 字推送一次中间结果,避免刷帧过频
STREAM_UPDATE_CHARS = 60


class WeComChannel:
    def __init__(self, core: AssistantCore | None = None):
        cfg = WeComConfig()
        if not cfg.bot_id or not cfg.bot_secret or cfg.bot_id == "your-bot-id":
            raise RuntimeError(
                "缺少企业微信凭证:请在 .env 中配置 WECHAT_BOT_ID / WECHAT_BOT_SECRET"
            )
        self.core = core or AssistantCore()
        self.client = WSClient(
            WSClientOptions(
                bot_id=cfg.bot_id,
                secret=cfg.bot_secret,
                max_reconnect_attempts=-1,  # 无限重连,助理要长期在线
            )
        )
        self._register_handlers()

    def _register_handlers(self):
        @self.client.on("authenticated")
        def on_authenticated():
            log.info("企业微信通道认证成功,助理已上线")

        @self.client.on("disconnected")
        def on_disconnected(reason):
            log.warning("连接断开: %s", reason)

        @self.client.on("error")
        def on_error(error):
            log.error("通道错误: %s", error)

        @self.client.on("event.enter_chat")
        async def on_enter_chat(frame):
            # 需在事件到达 5 秒内回复
            await self.client.reply_welcome(
                frame,
                {
                    "msgtype": "text",
                    "text": {"content": "我在。有想法、有心事,随时说。"},
                },
            )

        @self.client.on("message.text")
        async def on_text(frame):
            body = frame.get("body", {})
            content = (body.get("text") or {}).get("content", "").strip()
            user_id = (body.get("from") or {}).get("userid", "default")
            if content:
                await self._reply_with_core(frame, user_id, content)

        @self.client.on("message.voice")
        async def on_voice(frame):
            # 语音消息由企业微信自动转文字
            body = frame.get("body", {})
            content = (body.get("voice") or {}).get("content", "").strip()
            user_id = (body.get("from") or {}).get("userid", "default")
            if content:
                await self._reply_with_core(frame, user_id, content)

    async def _reply_with_core(self, frame, session_id: str, text: str):
        """调用核心生成回复,并以流式方式推送到企业微信。

        核心是同步生成器,放到线程池执行,避免阻塞事件循环(心跳等)。
        """
        # 到达时间在进方法时就取:core.respond 是惰性生成器,而中间还隔着
        # 一次 await reply_stream("思考中…"),等到真正跑起来已经晚了一截。
        arrived = datetime.now()
        stream_id = generate_req_id("stream")
        await self.client.reply_stream(frame, stream_id, "思考中…", False)

        loop = asyncio.get_running_loop()
        gen = self.core.respond(session_id, text, msg_time=arrived)
        pieces = []
        last_sent = 0
        while True:
            try:
                piece = await loop.run_in_executor(None, next, gen, None)
            except Exception:
                log.exception("回复生成失败")
                piece = None
            if piece is None:
                break
            pieces.append(piece)
            total = len("".join(pieces))
            if total - last_sent >= STREAM_UPDATE_CHARS:
                last_sent = total
                await self.client.reply_stream(
                    frame, stream_id, "".join(pieces), False
                )

        final = "".join(pieces) or "抱歉,刚才生成回复时出了点问题,请稍后再试。"
        await self.client.reply_stream(frame, stream_id, final, True)

    def run(self):
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
        )
        attach_file_log("wecom")
        log.info("启动企业微信通道…")
        self.client.run()  # 内部维护事件循环、心跳与重连
