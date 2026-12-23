"""深潜式访谈引擎(F1.1):像老练的传记记者一样层层追问。

五个提问引擎(PRD):事实 / 困境 / 情感 / 风格 / 元认知。
流程:选题(避开已问过的)→ 用户回答 → 最多 2 次追问 → 沉淀为档案条目。

M2 升级:访谈状态持久化到 DB,进程重启后自动恢复进行中的会话;
问题仅在访谈沉淀后才标记为"已问",避免因中断而浪费题目。
"""
import json
import logging
import random
from dataclasses import dataclass, field

from assistant.adapters.llm import LLMAdapter
from assistant.storage.db import Database
from assistant.storage.memory_store import MemoryStore

log = logging.getLogger("interview")

MAX_FOLLOWUPS = 2

# 五个提问引擎的种子问题库,随使用持续扩充
QUESTION_BANK = {
    "fact": [
        "你是在哪个城市长大的?说说你童年最早的一段记忆。",
        "梳理一下你的人生主线:学的什么专业,毕业后做过什么,怎么走到今天的?",
        "你生命中最重要的人有哪些?你们是怎么认识、怎么走到一起的?",
        "你经历过最大的一次挫折是什么?当时是怎么挺过来的?",
        "到目前为止,你做成过最让自己骄傲的一件事是什么?",
        "你的家庭是什么样的?父母是什么样的人?",
    ],
    "dilemma": [
        "当家人和你的事业发生冲突时,你实际上是怎么选的?举个真实的例子。",
        "如果朋友请你帮一个违背你原则的忙,你会怎么处理?有过这种经历吗?",
        "被人深深误解的时候,你会辩解还是算了?说说你印象最深的一次。",
        "在'稳定但平庸'和'冒险但可能失败'之间,你历史上是怎么选的?为什么?",
    ],
    "emotion": [
        "你最害怕什么?是从什么时候开始意识到这种害怕的?",
        "最近一次你哭了、或者差点哭出来,是因为什么?",
        "你至今最大的遗憾是什么?如果重来一次你会怎么做?",
        "什么样的时刻让你觉得最幸福、最满足?",
    ],
    "style": [
        "你说话有什么口头禅或固定句式?你自己意识到了吗?",
        "朋友难过的时候你通常怎么安慰?请模拟一下你会说的话。",
        "你的幽默感是什么类型的?最近一件让你大笑的事是什么?",
        "压力大或者烦躁的时候,你会有什么习惯性的小动作或口头语?",
    ],
    "meta": [
        "如果用三个词形容你自己,是哪三个?别人眼中的你和这有差别吗?",
        "你觉得自己身上最大的自欺是什么?",
        "你最想改变自己哪一点?为什么一直没改?",
        "你希望家人将来怎么记住你?最想留给他们的是什么?",
    ],
}

# 维度 → 档案标签
DIMENSION_OF_ENGINE = {
    "fact": "fact",
    "dilemma": "value",
    "emotion": "emotion",
    "style": "style",
    "meta": "value",
}

FOLLOWUP_PROMPT = """你是一位深潜式采访者。用户刚回答了你的问题,请基于他的回答追问一层,挖掘具体细节。
追问方向优先级:要一个具体例子 > 问当时的感受 > 问背后的原因。
要求:只输出追问问题本身,不超过 40 个字,口语化、自然,不要复述用户的回答。

原问题:{question}
用户的回答:{answer}"""

SUMMARY_PROMPT = """请把下面这段访谈问答,沉淀为关于这位用户的档案条目。
要求:
1. 每条用第三人称陈述,保留具体细节(人名、地点、原话风格),不要空泛概括;
2. 输出严格 JSON 数组,不要额外文字:
[{{"content":"...","dimension":"{dimension_hint}","emotion":"平静|积极|消极|强烈或空","confidence":0到1的小数}}]

访谈记录:
{transcript}"""


@dataclass
class InterviewSession:
    question: str
    engine: str
    answers: list = field(default_factory=list)
    followups_left: int = MAX_FOLLOWUPS


class InterviewEngine:
    def __init__(self, llm: LLMAdapter, store: MemoryStore, db: Database | None = None):
        self.llm = llm
        self.store = store
        self.db = db or store.db
        self.sessions: dict = {}
        self._restore_sessions()

    def active(self, session_id: str) -> bool:
        return session_id in self.sessions

    # ---------- 持久化 ----------

    def _save_session(self, session_id: str, session: InterviewSession):
        """将访谈会话写入 DB。"""
        self.db.execute(
            "INSERT OR REPLACE INTO interview_sessions"
            " (session_id, question, engine, answers, followups_left)"
            " VALUES(?,?,?,?,?)",
            (
                session_id,
                session.question,
                session.engine,
                json.dumps(session.answers, ensure_ascii=False),
                session.followups_left,
            ),
        )

    def _delete_session(self, session_id: str):
        self.db.execute(
            "DELETE FROM interview_sessions WHERE session_id = ?", (session_id,)
        )

    def _restore_sessions(self):
        """启动时恢复 DB 中未完成的访谈会话。"""
        rows = self.db.query("SELECT * FROM interview_sessions")
        for row in rows:
            try:
                answers = json.loads(row["answers"])
            except (json.JSONDecodeError, TypeError):
                answers = []
            self.sessions[row["session_id"]] = InterviewSession(
                question=row["question"],
                engine=row["engine"],
                answers=answers,
                followups_left=row["followups_left"],
            )
        if self.sessions:
            log.info("恢复了 %d 个进行中的访谈会话", len(self.sessions))

    # ---------- 会话生命周期 ----------

    def start(self, session_id: str) -> str:
        # 若已有进行中的会话,恢复而不是新建
        if session_id in self.sessions:
            existing = self.sessions[session_id]
            answers_preview = (
                f"你已回答了 {len(existing.answers)} 轮"
                if existing.answers
                else "你还没回答"
            )
            return (
                f"我们上次的访谈还没结束。{answers_preview}。\n\n"
                f"上次的问题是: **{existing.question}**\n\n"
                "继续回答,或说「结束访谈」退出。"
            )

        question, engine = self._pick_question()
        if not question:
            return "题库里的问题都问过一遍了。等我的问题库扩充后再继续吧——或者你现在就教教我,该问你什么。"
        session = InterviewSession(question=question, engine=engine)
        self.sessions[session_id] = session
        self._save_session(session_id, session)
        return (
            "好,我们开始今天的深潜访谈。不用有压力,像跟老朋友聊天一样就好。\n\n"
            f"**{question}**"
        )

    def abort(self, session_id: str) -> str:
        session = self.sessions.pop(session_id, None)
        self._delete_session(session_id)
        if not session:
            return "现在没有在进行的访谈。"
        if session.answers:
            self._digest(session)
            return "好的,访谈先停在这里,你回答过的部分我已经记下了。"
        return "好的,访谈已取消,什么也没记录。"

    def handle_answer(self, session_id: str, text: str) -> str:
        session = self.sessions[session_id]
        session.answers.append(text)
        self._save_session(session_id, session)

        if session.followups_left > 0:
            session.followups_left -= 1
            self._save_session(session_id, session)
            try:
                followup = self.llm.chat(
                    [
                        {
                            "role": "user",
                            "content": FOLLOWUP_PROMPT.format(
                                question=session.question, answer=text
                            ),
                        }
                    ]
                ).strip()
                if followup:
                    return followup
            except Exception:
                log.exception("追问生成失败,直接沉淀")
        # 追问次数用尽或追问失败:沉淀本轮
        saved = self._digest(session)
        del self.sessions[session_id]
        self._delete_session(session_id)
        return (
            f"我记下了,这一轮访谈沉淀出 {saved} 条档案。\n\n"
            "回复「继续访谈」再深入一个话题,或回复「结束访谈」到此为止。"
        )

    # ---------- 内部 ----------

    def _pick_question(self):
        asked = self.store.asked_questions()
        # 同时排除当前已分配但未完成的问题(在 sessions 中)
        in_progress = {s.question for s in self.sessions.values()}
        candidates = [
            (engine, q)
            for engine, qs in QUESTION_BANK.items()
            for q in qs
            if q not in asked and q not in in_progress
        ]
        if not candidates:
            return None, None
        # 优先问档案条目少的维度,保持五维均衡
        stats = self.store.stats()
        weights = [
            1.0 / (1 + stats.get(DIMENSION_OF_ENGINE[engine], 0))
            for engine, _ in candidates
        ]
        engine, question = random.choices(candidates, weights=weights, k=1)[0]
        return question, engine

    def _digest(self, session: InterviewSession) -> int:
        """把问答记录提炼为档案条目并入库,返回写入条数。
        沉淀成功后标记问题为"已问"。
        """
        transcript = f"问题:{session.question}\n"
        for i, answer in enumerate(session.answers, 1):
            transcript += f"回答{i}:{answer}\n"
        hint = DIMENSION_OF_ENGINE.get(session.engine, "other")
        try:
            raw = self.llm.chat(
                [
                    {"role": "system", "content": "你是信息沉淀器,只输出 JSON。"},
                    {
                        "role": "user",
                        "content": SUMMARY_PROMPT.format(
                            transcript=transcript, dimension_hint=hint
                        ),
                    },
                ]
            )
        except Exception:
            log.exception("访谈沉淀调用失败")
            return 0

        start, end = raw.find("["), raw.rfind("]")
        if start == -1 or end <= start:
            return 0
        try:
            items = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            log.warning("访谈沉淀结果无法解析: %s", raw[:200])
            return 0

        saved = 0
        for item in items:
            if not isinstance(item, dict) or not str(item.get("content", "")).strip():
                continue
            if self.store.add(
                content=str(item["content"]),
                dimension=str(item.get("dimension", hint)),
                source="interview",
                emotion=str(item.get("emotion", "")),
                confidence=float(item.get("confidence", 0.8) or 0.8),
                importance=2,  # 访谈沉淀的是深度信息,固定高重要度(常驻注入)
                memory_type="semantic",
            ):
                saved += 1

        if saved > 0:
            # 沉淀成功后才标记问题为"已问",避免中断浪费题目
            self.store.mark_question_asked(session.question, session.engine)
        return saved