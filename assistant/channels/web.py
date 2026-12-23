"""Web 通道:FastAPI 提供 SSE 流式对话 + 档案查看接口。

与 CLI/企业微信通道一样,只做消息搬运与展示,核心逻辑全在 AssistantCore。
"""
import json
import logging
import re
import sqlite3
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from assistant.config import INSTANCE
from assistant.core.assistant import AssistantCore
from assistant.storage.db import DATA_DIR
from assistant.storage.logfile import attach_file_log
from assistant.storage.memory_store import DIMENSION_NAMES, EVOLUTION_LOG

log = logging.getLogger("web")
STATIC_DIR = Path(__file__).resolve().parent / "static"
SESSION_ID = "web"  # 单人使用,固定会话

# ---------- 家庭视图(多实例) ----------
# 本实例存在 profiles/<instance>/family_view 文件时,网页端才提供查看其他实例的 tab;
# 对他人实例一律只读(只执行 SELECT),不提供任何写入接口。
_INST_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_FAMILY_VIEW = Path(__file__).resolve().parents[2] / "profiles" / INSTANCE / "family_view"


def _open_peer_db(instance: str) -> sqlite3.Connection:
    """以只读用途打开其他实例的数据库(仅允许 SELECT,用完即关)。"""
    if not _INST_RE.match(instance or ""):
        raise HTTPException(status_code=400, detail="非法实例名")
    path = DATA_DIR.parent / instance / "assistant.db"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"实例 {instance} 不存在")
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


class ChatRequest(BaseModel):
    message: str


class MemoryBody(BaseModel):
    content: str
    dimension: str = "other"
    inheritable: int = 1


def create_app(core: AssistantCore | None = None) -> FastAPI:
    core = core or AssistantCore()
    app = FastAPI(title="个人 AI 助理")

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.post("/api/chat")
    def chat(req: ChatRequest):
        """SSE 流式回复:每条 data 是一个 JSON 片段,以 [DONE] 结束。"""
        # 到达时间在请求一进来就取:core.respond 是惰性生成器,真正跑到
        # 取时间那一步已经是 StreamingResponse 开始往外推之后了。
        arrived = datetime.now()

        def gen():
            try:
                for piece in core.respond(SESSION_ID, req.message, msg_time=arrived):
                    yield f"data: {json.dumps({'text': piece}, ensure_ascii=False)}\n\n"
            except Exception as e:
                log.exception("对话处理失败")
                yield f"data: {json.dumps({'error': str(e)}, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/history")
    def history(limit: int = 100, before: int = 0, after: int = -1):
        """历史对话(旧→新返回);before=上一页最旧一条的 id,用于向上翻页;
        after>=0 时增量返回该 id 之后的新消息(旧→新),供前端轮询同步其他通道。"""
        limit = max(1, min(int(limit), 200))
        if after >= 0:
            rows = core.db.query(
                "SELECT id, session_id, role, content, ts FROM conversations"
                " WHERE id > ? ORDER BY id ASC LIMIT ?",
                (after, limit),
            )
            return {"rows": list(rows), "has_more": False}
        if before > 0:
            rows = core.db.query(
                "SELECT id, session_id, role, content, ts FROM conversations"
                " WHERE id < ? ORDER BY id DESC LIMIT ?",
                (before, limit),
            )
        else:
            rows = core.db.query(
                "SELECT id, session_id, role, content, ts FROM conversations"
                " ORDER BY id DESC LIMIT ?",
                (limit,),
            )
        return {"rows": list(reversed(rows)), "has_more": len(rows) == limit}

    @app.get("/api/profile")
    def profile():
        stats = core.store.stats()
        return {
            "total": sum(stats.values()),
            "by_dimension": [
                {"key": k, "name": DIMENSION_NAMES.get(k, k), "count": n}
                for k, n in stats.items()
            ],
            "recent": core.store.recent(limit=10),
        }

    @app.get("/api/memories")
    def memories():
        return core.db.query(
            "SELECT * FROM memories WHERE status='active' ORDER BY id DESC"
        )

    @app.post("/api/memories")
    def create_memory(req: MemoryBody):
        """用户手动补一条记忆。"""
        ok = core.store.add(
            req.content,
            dimension=req.dimension,
            source="manual",
            inheritable=req.inheritable,
        )
        return {"ok": ok}

    @app.put("/api/memories/{memory_id}")
    def update_memory(memory_id: int, req: MemoryBody):
        """用户直接修正记忆内容/维度/隐私分级。"""
        ok = core.store.update(
            memory_id,
            content=req.content,
            dimension=req.dimension,
            inheritable=req.inheritable,
        )
        return {"ok": ok}

    @app.delete("/api/memories/{memory_id}")
    def delete_memory(memory_id: int):
        """软删除一条记忆。"""
        return {"ok": core.store.delete(memory_id)}

    @app.get("/api/evolution_log")
    def evolution_log():
        """进化日志,新→旧返回。"""
        if not EVOLUTION_LOG.exists():
            return {"lines": []}
        lines = EVOLUTION_LOG.read_text(encoding="utf-8").strip().splitlines()
        return {"lines": list(reversed(lines))}

    @app.post("/api/export")
    def export():
        return {"path": core.store.export()}

    # ---------- 家庭视图:只读查看其他实例 ----------

    @app.get("/api/instances")
    def instances():
        """本实例名 + 可见的其他实例(仅 family_view 开启时有内容)。"""
        peers = []
        if _FAMILY_VIEW.exists() and DATA_DIR.parent.exists():
            for p in sorted(DATA_DIR.parent.iterdir()):
                if p.is_dir() and p.name != INSTANCE and (p / "assistant.db").exists():
                    peers.append(p.name)
        return {"self": INSTANCE, "peers": peers}

    @app.get("/api/peer/history")
    def peer_history(instance: str, limit: int = 100, before: int = 0, after: int = 0):
        """其他实例的历史对话(只读)。after>0 时增量返回新消息(旧→新)。"""
        limit = max(1, min(int(limit), 200))
        conn = _open_peer_db(instance)
        try:
            if after > 0:
                rows = conn.execute(
                    "SELECT id, session_id, role, content, ts FROM conversations"
                    " WHERE id > ? ORDER BY id ASC LIMIT ?",
                    (after, limit),
                ).fetchall()
                return {"rows": [dict(r) for r in rows], "has_more": False}
            if before > 0:
                rows = conn.execute(
                    "SELECT id, session_id, role, content, ts FROM conversations"
                    " WHERE id < ? ORDER BY id DESC LIMIT ?",
                    (before, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, session_id, role, content, ts FROM conversations"
                    " ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return {
                "rows": [dict(r) for r in reversed(rows)],
                "has_more": len(rows) == limit,
            }
        finally:
            conn.close()

    @app.get("/api/peer/profile")
    def peer_profile(instance: str):
        """其他实例的档案概况(只读):消息数、记忆统计、核心画像、最近记忆。"""
        conn = _open_peer_db(instance)
        try:
            messages = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            stat_rows = conn.execute(
                "SELECT dimension, COUNT(*) AS n FROM memories"
                " WHERE status='active' GROUP BY dimension"
            ).fetchall()
            recent = [
                dict(r)
                for r in conn.execute(
                    "SELECT id, content, dimension, source, ts FROM memories"
                    " WHERE status='active' ORDER BY id DESC LIMIT 10"
                )
            ]
            profile_row = conn.execute(
                "SELECT content FROM core_profile ORDER BY id DESC LIMIT 1"
            ).fetchone()
            stats = {r["dimension"]: r["n"] for r in stat_rows}
            return {
                "messages": messages,
                "total": sum(stats.values()),
                "by_dimension": [
                    {"key": k, "name": DIMENSION_NAMES.get(k, k), "count": n}
                    for k, n in stats.items()
                ],
                "recent": recent,
                "core_profile": profile_row["content"] if profile_row else "",
            }
        finally:
            conn.close()

    return app


def run(port: int = 8000):
    import uvicorn

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    )
    attach_file_log("web")
    log.info("启动 Web 通道: http://127.0.0.1:%d", port)
    uvicorn.run(create_app(), host="127.0.0.1", port=port)
