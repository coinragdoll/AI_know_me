"""会话短期记忆(L1):把永久 session 按时间间隔切分为逻辑会话,
每个逻辑会话维护一段滚动摘要,注入 system prompt 弥补 history[-6:] 的窗口截断。

设计要点:
- 与现有日切机制(_split_session / _session_summary)互补:日切处理 >6h 的长断层,
  L1 处理同一会话内 history 窗口滑出的近期轮次。
- 摘要压缩用 qwen3.8-flash(simple=True),每 3 轮触发一次,不阻塞主对话。
- 会话间隔 >30min 时切新逻辑会话,旧会话蒸馏进长期记忆(L2)。
- 原始对话永远在 conversations 表里,L1 只是"工作记忆"的压缩表示,丢了能补。
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..config import (
    SESSION_GAP_SEC,
    SESSION_SUMMARY_EVERY,
    SESSION_SUMMARY_MAX_CHARS,
    SESSION_DISTILL_MIN_TURNS,
)

logger = logging.getLogger(__name__)


@dataclass
class LogicalSession:
    """一个逻辑会话:同一用户连续聊天的一段(间隔 < SESSION_GAP_SEC)。"""

    logical_id: str
    session_id: str
    turn_count: int = 0
    summary: str = ""
    start_ts: float = field(default_factory=time.time)
    last_active_ts: float = field(default_factory=time.time)
    # 最近 N 轮的原文(用于摘要压缩时的输入),只保留文本表示
    recent_turns: List[dict] = field(default_factory=list)

    def is_expired(self, now: Optional[float] = None) -> bool:
        """距上次活跃超过 SESSION_GAP_SEC → 会话已过期。"""
        now = now or time.time()
        return (now - self.last_active_ts) > SESSION_GAP_SEC


class SessionManager:
    """管理所有用户的逻辑会话与滚动摘要。

    用法:
        mgr = SessionManager(llm_adapter)
        # 每轮对话开始时
        sess = mgr.get_or_create(session_id)
        # 每轮对话结束后(异步)
        mgr.on_turn_end(session_id, user_text, reply_text)
        # 构建 system prompt 时
        summary = mgr.get_summary(session_id)
    """

    def __init__(self, llm=None):
        """
        Args:
            llm: LLMAdapter 实例,用于调 flash 做摘要压缩。None 时摘要功能禁用。
        """
        self._llm = llm
        self._sessions: Dict[str, LogicalSession] = {}
        self._history: Dict[str, List[LogicalSession]] = {}  # 已归档的会话

    def get_or_create(self, session_id: str) -> LogicalSession:
        """获取当前活跃的逻辑会话,过期则切新会话(旧会话归档)。"""
        now = time.time()
        sess = self._sessions.get(session_id)

        if sess is None or sess.is_expired(now):
            # 切新会话:旧会话归档(如果存在且轮数足够,触发蒸馏)
            if sess is not None:
                self._archive(session_id, sess)
            # 创建新逻辑会话
            logical_id = f"{session_id}:{int(now)}"
            sess = LogicalSession(logical_id=logical_id, session_id=session_id)
            self._sessions[session_id] = sess

        return sess

    def on_turn_end(self, session_id: str, user_text: str, reply_text: str,
                    images: List = None, videos: List = None) -> None:
        """一轮对话结束后调用:更新轮次计数,必要时触发摘要压缩。

        此方法应在后台线程调用(不阻塞主对话)。
        """
        sess = self._sessions.get(session_id)
        if sess is None:
            return

        sess.turn_count += 1
        sess.last_active_ts = time.time()

        # 记录本轮原文(用于摘要压缩输入)
        turn_record = {
            "role": "user",
            "content": self._truncate(user_text, 500),
        }
        if images:
            turn_record["has_images"] = len(images)
        if videos:
            turn_record["has_videos"] = len(videos)
        sess.recent_turns.append(turn_record)
        sess.recent_turns.append({
            "role": "assistant",
            "content": self._truncate(reply_text, 500),
        })

        # 只保留最近 6 轮原文(12 条消息),更早的靠摘要承载
        if len(sess.recent_turns) > 12:
            sess.recent_turns = sess.recent_turns[-12:]

        # 每 N 轮触发一次摘要压缩
        if sess.turn_count % SESSION_SUMMARY_EVERY == 0:
            self._refresh_summary(sess)

    def get_summary(self, session_id: str) -> str:
        """获取当前逻辑会话的滚动摘要,用于注入 system prompt。"""
        sess = self._sessions.get(session_id)
        if sess is None:
            return ""
        return sess.summary

    def get_session_info(self, session_id: str) -> Optional[LogicalSession]:
        """获取当前逻辑会话对象(用于调试/监控)。"""
        return self._sessions.get(session_id)

    def _refresh_summary(self, sess: LogicalSession) -> None:
        """用 flash 把"旧摘要 + 新轮次"压成新摘要。

        失败时保留旧摘要不更新,下轮重试。绝不阻塞主对话。
        """
        if self._llm is None:
            return

        # 构建摘要输入
        new_turns_text = self._format_turns(sess.recent_turns)
        if not new_turns_text and not sess.summary:
            return

        prompt = self._build_summary_prompt(sess.summary, new_turns_text)

        try:
            # simple=True → 走 flash 模型
            new_summary = self._llm.chat(
                [{"role": "user", "content": prompt}],
                simple=True,
            )
            if new_summary and len(new_summary.strip()) > 0:
                # 截断到上限
                sess.summary = new_summary.strip()[:SESSION_SUMMARY_MAX_CHARS]
                logger.info(
                    "L1 摘要更新: session=%s turns=%d summary_len=%d",
                    sess.session_id, sess.turn_count, len(sess.summary),
                )
        except Exception as e:
            logger.warning("L1 摘要压缩失败(保留旧摘要): %s", e)

    def _archive(self, session_id: str, sess: LogicalSession) -> None:
        """归档已过期的逻辑会话,触发 L1→L2 蒸馏(如果轮数足够)。"""
        # 移入历史
        if session_id not in self._history:
            self._history[session_id] = []
        self._history[session_id].append(sess)
        # 只保留最近 5 个归档会话(防止内存无限增长)
        if len(self._history[session_id]) > 5:
            self._history[session_id] = self._history[session_id][-5:]

        # 触发蒸馏(由调用方异步执行,这里只标记)
        if sess.turn_count >= SESSION_DISTILL_MIN_TURNS and sess.summary:
            logger.info(
                "L1 会话归档待蒸馏: session=%s logical=%s turns=%d",
                session_id, sess.logical_id, sess.turn_count,
            )
            # 蒸馏逻辑由 assistant.py 的 _extract_async 统一处理

    def get_archived_sessions(self, session_id: str) -> List[LogicalSession]:
        """获取已归档的逻辑会话列表(用于蒸馏)。"""
        return self._history.get(session_id, [])

    def pop_archived_for_distill(self, session_id: str) -> List[LogicalSession]:
        """取出并清空待蒸馏的归档会话(蒸馏完成后调用)。"""
        sessions = self._history.pop(session_id, [])
        return [s for s in sessions if s.turn_count >= SESSION_DISTILL_MIN_TURNS and s.summary]

    def _build_summary_prompt(self, old_summary: str, new_turns: str) -> str:
        """构建摘要压缩的 prompt(给 flash 的)。"""
        return f"""把以下对话摘要与新增轮次合并为一段不超过 400 字的摘要。

保留规则(按优先级):
1. 关键事实:人名、时间、数字、地点、诊断结果、决定事项
2. 待办与承诺:谁要做什么、什么时候前
3. 情绪基调:用户当前状态(焦虑/平静/兴奋/疲惫)
4. 话题脉络:聊了哪几件事,各自的结论

丢弃规则:
- 寒暄、重复确认、已被纠正的旧说法
- 助理的长篇分析过程(只留结论)
- 多媒体描述细节(只留"用户发了宝宝睡觉的视频"这种级别)

输出格式:纯文本,不要标题、不要列表符号,用自然段落。

【旧摘要】
{old_summary or '(无)'}

【新增轮次】
{new_turns or '(无)'}"""

    def _format_turns(self, turns: List[dict]) -> str:
        """把轮次记录格式化为文本。"""
        lines = []
        for t in turns:
            role = "用户" if t["role"] == "user" else "助理"
            content = t.get("content", "")
            if t.get("has_images"):
                content += f" [附{t['has_images']}张图片]"
            if t.get("has_videos"):
                content += f" [附{t['has_videos']}个视频]"
            lines.append(f"{role}:{content}")
        return "\n".join(lines)

    @staticmethod
    def _truncate(text: str, max_len: int) -> str:
        """截断文本到指定长度。"""
        if not text:
            return ""
        text = " ".join(str(text).split())  # 规范化空白
        if len(text) > max_len:
            return text[:max_len] + "…"
        return text
