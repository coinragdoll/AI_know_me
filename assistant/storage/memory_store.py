"""灵魂档案仓储:档案条目的增查、访谈进度、对话日志、纯文本导出。

记忆分层模型(仿人脑):
- importance 重要度(0/1/2):高重要度常驻注入;
- strength 强度基线:被确认/使用加固,被纠正削弱;
- 时间衰减在读取时按 last_used_ts 计算(艾宾浩斯式,情景记忆衰减快、
  语义记忆衰减慢),低于阈值的进入"潜伏区":不再注入但永不删除。
"""
import json
import logging
import math
from datetime import datetime
from pathlib import Path

from assistant.config import LATENT_THRESHOLD
from assistant.storage.db import DATA_DIR, Database

log = logging.getLogger("memory_store")

EVOLUTION_LOG = DATA_DIR / "evolution_log.md"
EXPORT_DIR = DATA_DIR / "export"

# 衰减时间常数(天):情景记忆淡得快,语义记忆淡得慢;
# 经验方案卡按维度单独设定(技术方案有时效性,介于两者之间)
DECAY_TAU = {"episode": 90.0, "semantic": 365.0}
SOLUTION_DECAY_TAU = 180.0
# 强度加固/削弱步长(再固化反馈用)
STRENGTH_BOOST = 0.2
STRENGTH_PENALTY = 0.4
STRENGTH_MIN, STRENGTH_MAX = 0.1, 2.0

# find_similar 关键词上限:SQLite 表达式树深度限制 1000,
# 长文本拆出的几千个关键词 OR 拼接会直接报 OperationalError,
# 超限后均匀采样;查重只需代表性片段,最终判断由 LLM 做
FIND_SIMILAR_MAX_KEYWORDS = 300

# 方案卡验证状态
SOLUTION_STATUSES = ("", "verified", "failed")

DIMENSIONS = [
    "fact",
    "preference",
    "value",
    "emotion",
    "plan",
    "style",
    "solution",
    "photo",
    "other",
]
DIMENSION_NAMES = {
    "fact": "事实经历",
    "preference": "偏好",
    "value": "价值观",
    "emotion": "情感",
    "plan": "计划愿望",
    "style": "风格习惯",
    "solution": "经验方案",
    "photo": "照片",
    "other": "其他",
}

# photo 维度是相册的目录页(见 storage/photos.py):一张图一条,正文带文件名与
# 画面说明。它是"去哪里找图"的索引,不是"关于我"的记忆,所以不进对话注入、
# 不参与夜间固化与查重合并,只由 search_photos 工具在 photo 子集内检索。
NOT_PHOTO = " AND dimension != 'photo'"


class MemoryStore:
    def __init__(self, db: Database | None = None, listener=None):
        self.db = db or Database()
        # 写入回调 listener(event, memory_id),event ∈ add/update/delete,
        # 用于云端镜像同步等旁路逻辑;回调异常不影响主流程。
        self._listener = listener

    # ---------- 档案条目 ----------

    def add(
        self,
        content: str,
        dimension: str = "other",
        source: str = "daily",
        emotion: str = "",
        confidence: float = 0.8,
        inheritable: int = 1,
        importance: int = 1,
        memory_type: str = "semantic",
    ) -> bool:
        """新增档案条目。朴素去重:内容完全相同则跳过。返回是否实际写入。"""
        content = content.strip()
        if not content:
            return False
        if dimension not in DIMENSIONS:
            dimension = "other"
        dup = self.db.query(
            "SELECT id FROM memories WHERE content = ? AND status = 'active'",
            (content,),
        )
        if dup:
            return False
        cur = self.db.execute(
            "INSERT INTO memories(content, dimension, source, emotion, confidence,"
            " inheritable, importance, memory_type)"
            " VALUES(?,?,?,?,?,?,?,?)",
            (
                content,
                dimension,
                source,
                emotion,
                confidence,
                inheritable,
                max(0, min(2, int(importance))),
                memory_type if memory_type in ("episode", "semantic") else "semantic",
            ),
        )
        self._log_evolution(content, dimension, source)
        self._notify("add", cur.lastrowid)
        return True

    def update(
        self,
        memory_id: int,
        content: str | None = None,
        dimension: str | None = None,
        inheritable: int | None = None,
        importance: int | None = None,
        memory_type: str | None = None,
    ) -> bool:
        """用户直接修正档案条目(数据主权:自己的档案自己说了算)。返回是否命中。"""
        fields, params = [], []
        if content is not None:
            content = content.strip()
            if not content:
                return False
            fields.append("content = ?")
            params.append(content)
        if dimension is not None:
            fields.append("dimension = ?")
            params.append(dimension if dimension in DIMENSIONS else "other")
        if inheritable is not None:
            fields.append("inheritable = ?")
            params.append(1 if inheritable else 0)
        if importance is not None:
            fields.append("importance = ?")
            params.append(max(0, min(2, int(importance))))
        if memory_type is not None and memory_type in ("episode", "semantic"):
            fields.append("memory_type = ?")
            params.append(memory_type)
        if not fields:
            return False
        params.append(memory_id)
        cur = self.db.execute(
            f"UPDATE memories SET {', '.join(fields)} WHERE id = ? AND status = 'active'",
            tuple(params),
        )
        if cur.rowcount > 0:
            self._notify("update", memory_id)
        return cur.rowcount > 0

    def delete(self, memory_id: int) -> bool:
        """软删除:条目不再注入对话与展示,原始记录保留(对话素材原则上不抹除)。"""
        cur = self.db.execute(
            "UPDATE memories SET status = 'deleted' WHERE id = ? AND status = 'active'",
            (memory_id,),
        )
        if cur.rowcount > 0:
            self._notify("delete", memory_id)
        return cur.rowcount > 0

    def _notify(self, event: str, memory_id: int):
        if self._listener is None:
            return
        try:
            self._listener(event, memory_id)
        except Exception:  # noqa: BLE001
            log.exception("档案写入回调执行失败")

    def find_similar(self, candidates: list, limit: int = 20) -> list:
        """为候选条目检索既有档案中可能相关的条目(关键词匹配,供语义去重使用)。

        对每条候选提取关键词,在既有档案中做 LIKE 搜索,合并去重后返回。
        注意:这是近似检索,最终由 LLM 做精确判断。
        """
        keywords = set()
        for c in candidates:
            content = c.get("content", "")
            # 简单分词:取 2~4 字片段作为关键词
            for i in range(len(content) - 1):
                for wlen in (2, 3, 4):
                    if i + wlen <= len(content):
                        kw = content[i : i + wlen]
                        if len(kw) >= 2:
                            keywords.add(kw)
        if not keywords:
            return []
        if len(keywords) > FIND_SIMILAR_MAX_KEYWORDS:
            # 均匀采样控制 SQL 规模,避免撑爆 SQLite 表达式树
            kws = sorted(keywords)
            step = len(kws) / FIND_SIMILAR_MAX_KEYWORDS
            keywords = {kws[int(i * step)] for i in range(FIND_SIMILAR_MAX_KEYWORDS)}
        clauses = " OR ".join(["content LIKE ?" for _ in keywords])
        params = tuple(f"%{kw}%" for kw in keywords)
        # 相册条目不参与查重合并:图片说明被并进普通记忆就再也找不回原件了
        return self.db.query(
            f"SELECT * FROM memories WHERE status='active'{NOT_PHOTO} AND ({clauses})"
            " ORDER BY id DESC LIMIT ?",
            params + (limit,),
        )

    def upsert(
        self,
        content: str,
        dimension: str = "other",
        source: str = "daily",
        emotion: str = "",
        confidence: float = 0.8,
        inheritable: int = 1,
        importance: int = 1,
        memory_type: str = "semantic",
        merge_into_id: int | None = None,
        dry_run: bool = False,
    ) -> int | None:
        """写入或更新档案条目。merge_into_id 非空时更新该条,否则新建。
        dry_run=True 时不真正写入,只返回"如果写入"的 id(用于冲突记录)。
        返回 memory_id,写入失败返回 None。
        """
        content = content.strip()
        if not content:
            return None
        if dimension not in DIMENSIONS:
            dimension = "other"
        if merge_into_id:
            self.update(
                merge_into_id,
                content=content,
                dimension=dimension,
                importance=importance,
                memory_type=memory_type,
            )
            # 同步更新 emotion 和 confidence
            self.db.execute(
                "UPDATE memories SET emotion=?, confidence=?, source=?"
                " WHERE id=? AND status='active'",
                (emotion, confidence, source, merge_into_id),
            )
            self._log_evolution(content, dimension, source)
            self._notify("update", merge_into_id)
            return merge_into_id
        if dry_run:
            return None
        cur = self.db.execute(
            "INSERT INTO memories(content, dimension, source, emotion, confidence,"
            " inheritable, importance, memory_type)"
            " VALUES(?,?,?,?,?,?,?,?)",
            (
                content,
                dimension,
                source,
                emotion,
                confidence,
                inheritable,
                max(0, min(2, int(importance))),
                memory_type if memory_type in ("episode", "semantic") else "semantic",
            ),
        )
        mid = cur.lastrowid
        self._log_evolution(content, dimension, source)
        self._notify("add", mid)
        return mid

    def add_conflict(
        self, memory_a_id: int, memory_b_id: int, note: str = ""
    ) -> None:
        """记录两条档案条目之间的矛盾关系(F1.4)。"""
        self.db.execute(
            "INSERT OR IGNORE INTO conflicts(memory_a, memory_b, note, status)"
            " VALUES(?,?,?,'active')",
            (memory_a_id, memory_b_id, note),
        )

    def recent(self, limit: int = 15) -> list:
        """最近的 active 条目(新→旧),用于注入对话上下文;已判无效的方案卡除外。"""
        return self.db.query(
            f"SELECT * FROM memories WHERE status='active'{NOT_PHOTO}"
            " AND NOT (dimension='solution' AND sol_status='failed')"
            " ORDER BY id DESC LIMIT ?",
            (limit,),
        )

    # ---------- 分层注入:重要度 / 强度 / 潜伏区 ----------

    @staticmethod
    def effective_strength(row: dict, now: datetime | None = None) -> float:
        """有效强度 = 基线强度 × 时间衰减(艾宾浩斯式,指数衰减)。

        高重要度记忆永不衰减(刻在骨子里的认知)。
        """
        if row.get("importance", 1) >= 2:
            return max(float(row.get("strength", 1.0)), 1.0)
        last = row.get("last_used_ts") or row.get("ts") or ""
        try:
            touched = datetime.fromisoformat(last)
        except (ValueError, TypeError):
            touched = now or datetime.now()
        now = now or datetime.now()
        days = max(0.0, (now - touched).total_seconds() / 86400.0)
        if row.get("dimension") == "solution":
            tau = SOLUTION_DECAY_TAU
        else:
            tau = DECAY_TAU.get(row.get("memory_type", "semantic"), 365.0)
        return float(row.get("strength", 1.0)) * math.exp(-days / tau)

    def is_latent(self, row: dict, now: datetime | None = None) -> bool:
        """是否进入潜伏区:有效强度低于阈值。潜伏≠删除,检索命中仍可浮现。"""
        return self.effective_strength(row, now) < LATENT_THRESHOLD

    def _injectable(self, now: datetime | None = None) -> list:
        """全部可注入的 active 条目(排除潜伏区),重要度降序、有效强度降序。"""
        rows = self.db.query(
            f"SELECT * FROM memories WHERE status='active'{NOT_PHOTO}"
        )
        alive = [
            r
            for r in rows
            if not self.is_latent(r, now)
            and not (r.get("dimension") == "solution" and r.get("sol_status") == "failed")
        ]
        alive.sort(
            key=lambda r: (
                r.get("importance", 1),
                self.effective_strength(r, now),
                r["id"],
            ),
            reverse=True,
        )
        return alive

    def high_importance(self) -> list:
        """高重要度条目(常驻区),永不潜伏;已判无效的方案卡除外。"""
        return self.db.query(
            f"SELECT * FROM memories WHERE status='active'{NOT_PHOTO}"
            " AND importance >= 2"
            " AND sol_status != 'failed'"
            " ORDER BY id"
        )

    def all_active(self, now: datetime | None = None) -> list:
        """全部可注入条目(含潜伏区过滤),供全量兜底注入。"""
        return self._injectable(now)

    def estimate_size(self, now: datetime | None = None) -> int:
        """可注入档案的总字符数,用于"全量 vs 分层"的注入决策。"""
        return sum(len(r["content"]) for r in self._injectable(now))

    def latent_count(self, now: datetime | None = None) -> int:
        """已进入潜伏区的条目数(供夜间固化报告)。"""
        rows = self.db.query(
            f"SELECT * FROM memories WHERE status='active'{NOT_PHOTO}"
        )
        return sum(1 for r in rows if self.is_latent(r, now))

    def adjust_strength(self, memory_id: int, delta: float) -> None:
        """再固化反馈:加固(+)/削弱(-)记忆基线强度,同时刷新使用时间。"""
        rows = self.db.query(
            "SELECT strength FROM memories WHERE id=? AND status='active'",
            (memory_id,),
        )
        if not rows:
            return
        new = max(STRENGTH_MIN, min(STRENGTH_MAX, float(rows[0]["strength"]) + delta))
        self.db.execute(
            "UPDATE memories SET strength=?, last_used_ts=? WHERE id=? AND status='active'",
            (new, datetime.now().isoformat(timespec="seconds"), memory_id),
        )

    def set_solution_status(self, memory_id: int, sol_status: str) -> bool:
        """更新方案卡验证状态(verified=用户确认有效 / failed=用户反馈无效)。

        已验证的方案提为高重要度(常驻注入,经验刻进骨子里);
        无效方案降为低重要度并退出日常注入,避免再次推荐。
        同步刷新正文中的状态标记,保持可见状态一致。
        """
        if sol_status not in SOLUTION_STATUSES:
            return False
        fields = ["sol_status = ?", "last_used_ts = ?"]
        params: list = [sol_status, datetime.now().isoformat(timespec="seconds")]
        if sol_status == "verified":
            fields.append("importance = 2")
        elif sol_status == "failed":
            fields.append("importance = 0")
        cur = self.db.execute(
            f"UPDATE memories SET {', '.join(fields)}"
            " WHERE id=? AND status='active' AND dimension='solution'",
            tuple(params + [memory_id]),
        )
        if cur.rowcount > 0:
            self._sync_solution_marker(memory_id, sol_status)
            self._notify("update", memory_id)
        return cur.rowcount > 0

    def sync_solution_marker(self, memory_id: int) -> None:
        """按数据库中的 sol_status 刷新正文状态标记(内容被合并/修改后调用)。"""
        rows = self.db.query(
            "SELECT sol_status FROM memories WHERE id=? AND status='active'",
            (memory_id,),
        )
        if rows:
            self._sync_solution_marker(memory_id, rows[0]["sol_status"])

    def _sync_solution_marker(self, memory_id: int, sol_status: str) -> None:
        rows = self.db.query(
            "SELECT content FROM memories WHERE id=? AND status='active'",
            (memory_id,),
        )
        if not rows:
            return
        content = rows[0]["content"]
        for marker in ("(待验证)", "(已验证)", "(无效)"):
            content = content.replace(marker, "")
        suffix = {"verified": "(已验证)", "failed": "(无效)"}.get(sol_status, "(待验证)")
        self.db.execute(
            "UPDATE memories SET content=? WHERE id=? AND status='active'",
            (content.rstrip() + suffix, memory_id),
        )

    def active_solutions(self) -> list:
        """全部有效方案卡(供睡眠固化经验蒸馏)。"""
        return self.db.query(
            "SELECT * FROM memories"
            " WHERE status='active' AND dimension='solution' ORDER BY id"
        )

    def mark_used(self, memory_ids: list) -> None:
        """刷新注入使用时间(衰减计时起点):被想起本身就是强化。"""
        if not memory_ids:
            return
        ts = datetime.now().isoformat(timespec="seconds")
        placeholders = ",".join("?" for _ in memory_ids)
        self.db.execute(
            f"UPDATE memories SET last_used_ts=? WHERE id IN ({placeholders})"
            " AND status='active'",
            tuple([ts] + list(memory_ids)),
        )

    def stats(self) -> dict:
        rows = self.db.query(
            "SELECT dimension, COUNT(*) AS n FROM memories"
            " WHERE status='active' GROUP BY dimension"
        )
        return {r["dimension"]: r["n"] for r in rows}

    # ---------- 访谈进度 ----------

    def asked_questions(self) -> set:
        rows = self.db.query("SELECT question FROM interview_progress")
        return {r["question"] for r in rows}

    def mark_question_asked(self, question: str, dimension: str):
        self.db.execute(
            "INSERT OR IGNORE INTO interview_progress(question, dimension) VALUES(?,?)",
            (question, dimension),
        )

    # ---------- 对话日志 ----------

    def log_conversation(
        self,
        session_id: str,
        role: str,
        content: str,
        recorded: int = 1,
        ts=None,
    ):
        """写一条对话日志。

        ts: 这条消息的真实发生时间(datetime 或可解析的时间串)。不传则用建表
        默认的入库时刻——对 assistant 行(回复完成即入库)是对的,但对 user 行
        就偏了:用户可能说完话等一两分钟才收到回复,而带图带视频那几轮中间隔着
        转写和看图,能差更多。这个偏差会被下一轮拿去算"对方隔了多久",所以
        user 行必须显式传到达时间。
        """
        if isinstance(ts, datetime):
            ts = ts.strftime("%Y-%m-%d %H:%M:%S")
        if ts:
            self.db.execute(
                "INSERT INTO conversations(session_id, role, content, recorded, ts)"
                " VALUES(?,?,?,?,?)",
                (session_id, role, content, recorded, str(ts)),
            )
        else:
            self.db.execute(
                "INSERT INTO conversations(session_id, role, content, recorded)"
                " VALUES(?,?,?,?)",
                (session_id, role, content, recorded),
            )

    # ---------- 导出与进化日志(PRD:数据主权,纯文本,百年可读) ----------

    def _log_evolution(self, content: str, dimension: str, source: str):
        """进化日志(F3.3):让"我学到了关于你的什么"可见、可纠正。"""
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M")
        line = f"- [{ts}] ({DIMENSION_NAMES.get(dimension, dimension)}/{source}) {content}\n"
        with open(EVOLUTION_LOG, "a", encoding="utf-8") as f:
            f.write(line)

    def export(self) -> str:
        """导出灵魂档案为 JSON + Markdown,返回导出目录。"""
        EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        memories = self.db.query("SELECT * FROM memories WHERE status='active' ORDER BY id")

        json_path = EXPORT_DIR / f"archive_{stamp}.json"
        json_path.write_text(
            json.dumps(memories, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        md_lines = ["# 灵魂档案导出", f"\n导出时间:{datetime.now():%Y-%m-%d %H:%M:%S}\n"]
        for dim in DIMENSIONS:
            items = [m for m in memories if m["dimension"] == dim]
            if not items:
                continue
            md_lines.append(f"\n## {DIMENSION_NAMES[dim]}({len(items)} 条)\n")
            for m in items:
                flag = "" if m["inheritable"] else "(仅本人可见)"
                md_lines.append(f"- {m['content']} {flag} _[{m['ts']}]_\n")
        md_path = EXPORT_DIR / f"archive_{stamp}.md"
        md_path.write_text("".join(md_lines), encoding="utf-8")
        return str(EXPORT_DIR)
