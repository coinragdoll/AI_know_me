"""飞书 CardKit 流式卡片发送器:回复逐字出现,必要时定稿换卡。

与 chunking.StreamSegmenter 的分工:分段器管"拆成多条消息",这里管"单卡内
打字机"。两者共用同一组物理约束(单个 markdown 组件最多渲染 4 张表格、
代码块不能切半),所以换卡边界沿用同款规则:满 4 张表或超字数上限时把当前
卡定稿、余下内容开新卡继续流。

生命周期:创建卡片实体(streaming_mode 开)→ 发卡片消息 → 节流推元素全量
文本(sequence 递增,客户端做打字机渲染)→ 定稿时关流式 + 全量更新卡片
(「听语音」按钮在这一步挂上)。流式期间的更新豁免普通 QPS 频控,但渲染
仍需节流,默认 0.4s 推一次。

降级:CardKit 任一步失败即置 broken,把当前卡按已有内容定稿;调用方用
remainder() 取未流出的文本回落老的分段发送路径,保证用户总能看到全文。
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Callable, List

from lark_oapi.api.cardkit.v1 import (
    Card,
    ContentCardElementRequest,
    ContentCardElementRequestBody,
    CreateCardRequest,
    CreateCardRequestBody,
    SettingsCardRequest,
    SettingsCardRequestBody,
    UpdateCardRequest,
    UpdateCardRequestBody,
)
from lark_oapi.api.im.v1 import (
    ReplyMessageRequest,
    ReplyMessageRequestBody,
)

log = logging.getLogger("feishu.card")

ELEMENT_ID = "stream_md"
FLUSH_INTERVAL = 0.4
# 单卡正文上限(字):再大撞卡片体积限制;换卡切点优先段落边界
CARD_CHAR_CAP = 6000
_MAX_TABLES = 4
_TABLE_LINE = re.compile(r"^\s*\|")
_FENCE_LINE = re.compile(r"^\s*(```|~~~)")
_LINE = re.compile(r"^.*$", re.M)


class StreamCardSender:
    """吃流式片段,吐流式卡片;ids 为已发出的卡片消息 id(按顺序)。"""

    def __init__(
        self,
        api,
        message_id: str,
        lead: str,
        final_json: Callable[[str, bool], str],
    ):
        self.api = api
        self.message_id = message_id
        self.lead = lead.strip()
        self._final_json = final_json
        self._raw = ""
        self._cut = 0        # 当前卡正文在 _raw 里的起点
        self._done = 0       # 已定稿覆盖到的 _raw 前缀长度(降级余量起点)
        self._card_id: str | None = None
        self._seq = 0
        self._last_flush = 0.0
        self.ids: List[str] = []
        self.broken = False

    def push(self, piece: str) -> None:
        self._raw += piece
        if self.broken or not piece:
            return
        if self._card_id is None:
            if not self._raw[self._cut:].strip() or not self._open_card():
                return
            self._flush()
        elif time.time() - self._last_flush >= FLUSH_INTERVAL:
            self._maybe_cut()
            if self._card_id is None:
                if not self._raw[self._cut:].strip() or not self._open_card():
                    return
            self._flush()

    def finish(self, tail: str = "", voice_button: bool = False) -> List[str]:
        """收尾:tail(旁白/中断说明)并入正文,最后一张卡挂按钮定稿。"""
        if tail:
            self._raw += f"\n\n{tail}" if self._raw.strip() else tail
        if not self.broken:
            self._maybe_cut()
            if self._card_id is None:
                if self._raw[self._cut:].strip() and not self._open_card():
                    return self.ids
            self._flush()
            self._finalize(self._raw[self._cut:], voice_button)
        return self.ids

    def remainder(self) -> str:
        """broken 时未流出的正文(含 finish 并入的 tail),供老路径补发。"""
        return self._raw[self._done:]

    # ---------- 内部 ----------

    def _display(self, part: str) -> str:
        if self.lead and self._cut == 0:
            return f"{self.lead}\n\n{part}" if part.strip() else self.lead
        return part

    def _open_card(self) -> bool:
        card = {
            "schema": "2.0",
            "config": {
                "width_mode": "fill",
                "streaming_mode": True,
                "streaming_config": {"config": {"print_frequency_ms": 40, "print_step": 2}},
            },
            "body": {
                "elements": [
                    {"tag": "markdown", "content": "", "element_id": ELEMENT_ID}
                ]
            },
        }
        try:
            resp = self.api.cardkit.v1.card.create(
                CreateCardRequest.builder()
                .request_body(
                    CreateCardRequestBody.builder()
                    .type("card_json")
                    .data(json.dumps(card, ensure_ascii=False))
                    .build()
                )
                .build()
            )
            if not resp.success():
                raise RuntimeError(f"建卡失败 code={resp.code} msg={resp.msg}")
            card_id = resp.data.card_id
            send = self.api.im.v1.message.reply(
                ReplyMessageRequest.builder()
                .message_id(self.message_id)
                .request_body(
                    ReplyMessageRequestBody.builder()
                    .msg_type("interactive")
                    .content(json.dumps({"type": "card", "data": {"card_id": card_id}}))
                    .build()
                )
                .build()
            )
            if not send.success():
                raise RuntimeError(f"发卡失败 code={send.code} msg={send.msg}")
        except Exception:
            log.exception("流式卡片创建/发送失败,降级分段发送")
            self.broken = True
            return False
        self._card_id = card_id
        self._seq = 0
        self.ids.append(send.data.message_id)
        return True

    def _flush(self) -> None:
        if self._card_id is None or self.broken:
            return
        text = self._display(self._raw[self._cut:])
        if not text.strip():
            return
        self._seq += 1
        try:
            resp = self.api.cardkit.v1.card_element.content(
                ContentCardElementRequest.builder()
                .card_id(self._card_id)
                .element_id(ELEMENT_ID)
                .request_body(
                    ContentCardElementRequestBody.builder()
                    .content(text)
                    .sequence(self._seq)
                    .build()
                )
                .build()
            )
            if not resp.success():
                raise RuntimeError(f"流式更新失败 code={resp.code} msg={resp.msg}")
        except Exception:
            log.exception("流式更新失败,当前卡定稿后降级")
            self._finalize(self._raw[self._cut:], False)
            self.broken = True
            return
        self._last_flush = time.time()

    def _maybe_cut(self) -> None:
        cur = self._raw[self._cut:]
        pos = self._cut_pos(cur)
        if pos is None:
            return
        self._finalize(cur[:pos], False)
        self._cut += pos
        self._card_id = None

    @staticmethod
    def _cut_pos(cur: str) -> int | None:
        """换卡切点:第 4 张表结束且后面还有内容;或超字数上限的段落边界。"""
        end4 = None
        in_table = False
        n = 0
        for m in _LINE.finditer(cur):
            if _TABLE_LINE.match(m.group()):
                if not in_table:
                    n += 1
                    in_table = True
                if n == _MAX_TABLES:
                    end4 = m.end()
            else:
                in_table = False
                if end4 is not None and cur[end4:].strip():
                    return end4
        if len(cur) > CARD_CHAR_CAP:
            for sep in ("\n\n", "\n"):
                idx = cur.rfind(sep, 0, CARD_CHAR_CAP)
                while idx > 0:
                    head = cur[:idx]
                    line_start = head.rfind("\n") + 1
                    in_atomic = _TABLE_LINE.match(cur[line_start:]) or (
                        sum(1 for ln in head.splitlines() if _FENCE_LINE.match(ln)) % 2
                    )
                    if not in_atomic:
                        return idx
                    idx = cur.rfind(sep, 0, idx)
            # 找不到安全切点(整块代码/表格超上限):不切,宁让 CardKit 失败降级
            return None
        return None

    def _finalize(self, text: str, voice_button: bool) -> None:
        if self._card_id is None:
            return
        cid = self._card_id
        self._card_id = None
        display = self._display(text)
        try:
            self._seq += 1
            r1 = self.api.cardkit.v1.card.settings(
                SettingsCardRequest.builder()
                .card_id(cid)
                .request_body(
                    SettingsCardRequestBody.builder()
                    .settings(json.dumps({"config": {"streaming_mode": False}}))
                    .sequence(self._seq)
                    .build()
                )
                .build()
            )
            self._seq += 1
            r2 = self.api.cardkit.v1.card.update(
                UpdateCardRequest.builder()
                .card_id(cid)
                .request_body(
                    UpdateCardRequestBody.builder()
                    .card(
                        Card.builder()
                        .type("card_json")
                        .data(self._final_json(display, voice_button))
                        .build()
                    )
                    .sequence(self._seq)
                    .build()
                )
                .build()
            )
            if not r1.success() or not r2.success():
                log.warning(
                    "流式卡定稿不完整: settings=%s/%s update=%s/%s",
                    r1.code, r1.msg, r2.code, r2.msg,
                )
        except Exception:
            log.exception("流式卡定稿异常(卡片停留在最后一次流式内容)")
        self._done = self._cut + len(text)