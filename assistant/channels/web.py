"""Web 通道:FastAPI 提供 SSE 流式对话 + 档案查看接口。

与 CLI/企业微信通道一样,只做消息搬运与展示,核心逻辑全在 AssistantCore。
"""
import json
import logging
import math
import re
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from assistant.config import INSTANCE, LATENT_THRESHOLD
from assistant.core.assistant import AssistantCore
from assistant.storage.db import DATA_DIR
from assistant.storage.logfile import attach_file_log
from assistant.storage.memory_store import (
    DECAY_TAU,
    DIMENSION_NAMES,
    EVOLUTION_LOG,
    SOLUTION_DECAY_TAU,
)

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


# ---------- 使用看板:统计口径 ----------
# 一条「提问」= conversations 里的一条 user 行；回答取同一 session 中其后的
# 第一条 assistant 行（并发消息会交错，按 id 就近配对是可靠且零成本的做法）。
_CHANNEL_LABELS = {
    "web": "网页",
    "feishu_dm": "飞书私聊",
    "feishu_group": "飞书群聊",
    "cli": "命令行",
    "other": "其他",
}
_MEDIA_PREFIX_RE = re.compile(r"^(\S{1,24})\s+发来一条消息\s*\n?\s*(.*)$", re.S)
_CHAT_PREFIX_RE = re.compile(r"^([^\s:：\n]{1,24})[:：]\s*(.*)$", re.S)
_SNIPPET_LIMIT = 140


def _channel_key(session_id: str) -> str:
    if session_id == "web":
        return "web"
    if session_id.startswith("ou_"):
        return "feishu_dm"
    if session_id.startswith("oc_"):
        return "feishu_group"
    if session_id.startswith(("cli", "default")):
        return "cli"
    return "other"


def _open_stats_db(instance: str) -> sqlite3.Connection:
    """按实例以只读方式打开数据库(统计不写任何东西)。"""
    name = (instance or INSTANCE).strip()
    if not _INST_RE.match(name):
        raise HTTPException(status_code=400, detail="非法实例名")
    if name == INSTANCE:
        path = DATA_DIR / "assistant.db"
    else:
        if not _FAMILY_VIEW.exists():
            raise HTTPException(status_code=403, detail="未开启家庭视图")
        path = DATA_DIR.parent / name / "assistant.db"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"实例 {name} 不存在")
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _split_question(channel: str, content: str) -> tuple[str, str]:
    """群聊消息带「发言人: 」或「发言人 发来一条消息」前缀，拆出来单独展示。"""
    if channel == "feishu_group":
        m = _MEDIA_PREFIX_RE.match(content)
        if m:
            speaker, rest = m.group(1), m.group(2).strip()
            return speaker, rest or content
        m = _CHAT_PREFIX_RE.match(content)
        if m:
            return m.group(1), m.group(2).strip() or content
    return "", content


def _plain_text(text: str) -> str:
    """去掉 Markdown 结构符号，只为做摘要，不做渲染。"""
    s = re.sub(r"```[\s\S]*?(?:```|$)", " ", text)
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"^\s{0,3}(?:#{1,6}|>|[-*+]|\d+[.)])\s+", "", s, flags=re.M)
    s = re.sub(r"^\s*\|.*\|\s*$", "", s, flags=re.M)
    s = re.sub(r"[*_~`|]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _snippet(text: str, limit: int = _SNIPPET_LIMIT) -> str:
    """取回答的第一句作为「精简回答」，超长再截断。"""
    s = _plain_text(text)
    if not s:
        return ""
    m = re.search(r"[。！？!?；;]\s*", s[: limit + 40])
    if m:
        return s[: m.end()].strip()
    return s[:limit].rstrip("，,、；; ") + ("…" if len(s) > limit else "")


def _stats_db_names(instance: str) -> tuple[list[str], str | None]:
    """可读数据库 + 需要过滤的人。all = 本实例 + 家庭视图内的其他实例。"""
    name = (instance or "").strip()
    names = [INSTANCE]
    if _FAMILY_VIEW.exists() and DATA_DIR.parent.exists():
        for p in sorted(DATA_DIR.parent.iterdir()):
            if p.is_dir() and p.name != INSTANCE and (p / "assistant.db").exists():
                names.append(p.name)
    if name and name != "all" and name not in names:
        _open_stats_db(name)  # 实例不存在 / 未开家庭视图时直接抛 404/403
    return names, (name if name and name != "all" else None)


def _load_owner_names(db_names: list[str]) -> dict[str, str]:
    """family.json 的 owner.name → 实例名，用于按群聊发言人归属。"""
    mapping: dict[str, str] = {}
    for n in db_names:
        path = DATA_DIR.parent / n / "family.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        owner = ((data.get("owner") or {}).get("name") or "").strip()
        if owner:
            mapping[owner] = n
    return mapping


def _attribute_person(db_instance: str, channel: str, speaker: str, owners: dict[str, str]) -> str:
    """群聊按消息前缀里的真实发言归属；私聊/网页归数据库实例的本人。"""
    if channel == "feishu_group" and speaker:
        return owners.get(speaker, db_instance)
    return db_instance


def _instance_label(name: str) -> str:
    if name == INSTANCE:
        return "我"
    return name


_SOURCE_LABELS = {
    "daily": "日常对话",
    "group_chat": "群聊直接提取",
    "interview": "访谈",
    "manual": "手动",
    "consolidate": "夜间固化",
    "family_relay": "家人转达",
    "photo": "相册索引",
}
_TYPE_LABELS = {"episode": "情景", "semantic": "语义"}


def _effective_strength(row: sqlite3.Row, now: datetime) -> float:
    """与 MemoryStore.effective_strength 同一口径（只读场景独立计算）。"""
    last = row["last_used_ts"] or row["ts"]
    try:
        touched = datetime.fromisoformat(last)
    except (ValueError, TypeError):
        touched = now
    days = max(0.0, (now - touched).total_seconds() / 86400.0)
    tau = (
        SOLUTION_DECAY_TAU
        if row["dimension"] == "solution"
        else DECAY_TAU.get(row["memory_type"], 365.0)
    )
    return float(row["strength"]) * math.exp(-days / tau)


def _read_instance_json(db_name: str, filename: str) -> dict:
    path = DATA_DIR.parent / db_name / filename
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _read_runs(db_name: str, limit: int = 5) -> list[dict]:
    path = DATA_DIR.parent / db_name / "consolidation_runs.jsonl"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    runs = []
    for line in lines[-limit:]:
        line = line.strip()
        if not line:
            continue
        try:
            runs.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return list(reversed(runs))


def _recent_evolution(db_name: str, limit: int = 6) -> list[str]:
    path = DATA_DIR.parent / db_name / "evolution_log.md"
    try:
        lines = path.read_text(encoding="utf-8").strip().splitlines()
    except OSError:
        return []
    return list(reversed([ln for ln in lines if ln.strip()][-limit:]))


def _fetch_day_turns(
    conn: sqlite3.Connection,
    period_sql: str,
    period_value: str,
    db_instance: str,
    owners: dict[str, str],
) -> list[dict]:
    users = conn.execute(
        "SELECT id, session_id, content, ts FROM conversations"
        f" WHERE role='user' AND {period_sql}=? ORDER BY ts, id",
        (period_value,),
    ).fetchall()
    replies: dict[int, sqlite3.Row] = {}
    sids = sorted({r["session_id"] for r in users})
    if sids:
        marks = ",".join("?" * len(sids))
        conv = conn.execute(
            "SELECT id, session_id, role, content FROM conversations"
            f" WHERE session_id IN ({marks}) AND id >= ? ORDER BY id",
            (*sids, min(r["id"] for r in users)),
        ).fetchall()
        by_session: dict[str, list[sqlite3.Row]] = {}
        for r in conv:
            if r["role"] == "assistant":
                by_session.setdefault(r["session_id"], []).append(r)
        for u in users:
            for r in by_session.get(u["session_id"], []):
                if r["id"] > u["id"]:
                    replies[u["id"]] = r
                    break

    turns = []
    for u in users:
        channel = _channel_key(u["session_id"])
        speaker, question = _split_question(channel, u["content"])
        reply = replies.get(u["id"])
        full = (reply["content"] if reply else "").strip()
        turns.append(
            {
                "id": u["id"],
                "ts": u["ts"],
                "day": u["ts"][:10],
                "time": u["ts"][11:16],
                "channel": _CHANNEL_LABELS.get(channel, channel),
                "speaker": speaker,
                "person": _attribute_person(db_instance, channel, speaker, owners),
                "question": question[:4000] + ("…" if len(question) > 4000 else ""),
                "answer": _snippet(full) if full else "",
                "answer_chars": len(full),
                "answer_full": full[:6000] + ("…" if len(full) > 6000 else ""),
            }
        )
    return turns


def create_app(core: AssistantCore | None = None) -> FastAPI:
    core = core or AssistantCore()
    app = FastAPI(title="个人 AI 助理")

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/dashboard")
    def dashboard():
        return FileResponse(STATIC_DIR / "dashboard.html")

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

    # ---------- 使用看板 ----------

    @app.get("/api/stats/overview")
    def stats_overview(instance: str = "", days: int = 30, granularity: str = "day"):
        """按日 / 按月提问数（按人堆叠）+ 渠道分布。days=0 表示全部历史。"""
        by_month = granularity == "month"
        db_names, person_filter = _stats_db_names(instance)
        owners = _load_owner_names(db_names)
        series_keys = [person_filter] if person_filter else db_names
        conns: list[tuple[str, sqlite3.Connection]] = []
        try:
            for n in db_names:
                conns.append((n, _open_stats_db(n)))

            today = date.today()
            if days > 0:
                if by_month:
                    y, m = today.year, today.month - (days - 1)
                    while m <= 0:
                        m += 12
                        y -= 1
                    start = date(y, m, 1)
                else:
                    start = today - timedelta(days=days - 1)
            else:
                firsts = []
                for _, c in conns:
                    first = c.execute(
                        "SELECT MIN(date(ts)) FROM conversations WHERE role='user'"
                    ).fetchone()[0]
                    if first:
                        firsts.append(first)
                start = date.fromisoformat(min(firsts)) if firsts else today
                if by_month:
                    start = start.replace(day=1)
            end = today

            if by_month:
                # 不展示数据开始之前的空月份（如"近12月"但项目只有4个月历史）
                mins = []
                for _, c in conns:
                    first_month = c.execute(
                        "SELECT MIN(substr(ts,1,7)) FROM conversations WHERE role='user'"
                    ).fetchone()[0]
                    if first_month:
                        mins.append(first_month)
                if mins:
                    earliest = date.fromisoformat(min(mins) + "-01")
                    if earliest > start:
                        start = earliest

            per: dict[str, dict[str, int]] = {}
            channels: dict[str, int] = {}
            total = 0
            for n, c in conns:
                rows = c.execute(
                    "SELECT session_id, content, ts FROM conversations"
                    " WHERE role='user' AND date(ts) BETWEEN ? AND ?",
                    (start.isoformat(), end.isoformat()),
                ).fetchall()
                for r in rows:
                    channel = _channel_key(r["session_id"])
                    speaker, _ = _split_question(channel, r["content"])
                    person = _attribute_person(n, channel, speaker, owners)
                    if person_filter and person != person_filter:
                        continue
                    key = r["ts"][:7] if by_month else r["ts"][:10]
                    day_map = per.setdefault(key, {})
                    day_map[person] = day_map.get(person, 0) + 1
                    channels[channel] = channels.get(channel, 0) + 1
                    total += 1

            day_list = []
            if by_month:
                cur = start
                while (cur.year, cur.month) <= (end.year, end.month):
                    key = f"{cur.year:04d}-{cur.month:02d}"
                    by = {n: per.get(key, {}).get(n, 0) for n in series_keys}
                    day_list.append({"date": key, "count": sum(by.values()), "by": by})
                    cur = (
                        date(cur.year + 1, 1, 1)
                        if cur.month == 12
                        else date(cur.year, cur.month + 1, 1)
                    )
            else:
                cur = start
                while cur <= end:
                    key = cur.isoformat()
                    by = {n: per.get(key, {}).get(n, 0) for n in series_keys}
                    day_list.append({"date": key, "count": sum(by.values()), "by": by})
                    cur += timedelta(days=1)

            active_days = sum(1 for d in day_list if d["count"])
            peak = max(day_list, key=lambda d: d["count"], default={"date": "", "count": 0})
            return {
                "instance": person_filter or ("all" if len(db_names) > 1 else db_names[0]),
                "granularity": granularity,
                "start": start.isoformat(),
                "end": end.isoformat(),
                "days": day_list,
                "series": [{"key": n, "label": _instance_label(n)} for n in series_keys],
                "total": total,
                "active_days": active_days,
                "avg_active": round(total / active_days, 1) if active_days else 0,
                "peak": peak,
                "channels": [
                    {"key": k, "name": _CHANNEL_LABELS.get(k, k), "count": n}
                    for k, n in sorted(channels.items(), key=lambda kv: -kv[1])
                ],
                "channel_labels": _CHANNEL_LABELS,
            }
        finally:
            for _, c in conns:
                c.close()

    @app.get("/api/stats/day")
    def stats_day(day: str = "", month: str = "", instance: str = ""):
        """某个周期（一天或一个月）的问答对：问的什么、精简回答、完整回答。"""
        if month:
            try:
                datetime.strptime(month, "%Y-%m")
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail="month 需为 YYYY-MM")
            period_sql, period_value, period = "substr(ts,1,7)", month, month
        else:
            try:
                datetime.strptime(day, "%Y-%m-%d")
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail="day 需为 YYYY-MM-DD")
            period_sql, period_value, period = "date(ts)", day, day

        db_names, person_filter = _stats_db_names(instance)
        owners = _load_owner_names(db_names)
        series_keys = [person_filter] if person_filter else db_names
        turns: list[tuple[str, int, dict]] = []
        for order, n in enumerate(db_names):
            conn = _open_stats_db(n)
            try:
                for t in _fetch_day_turns(conn, period_sql, period_value, n, owners):
                    if person_filter and t["person"] != person_filter:
                        continue
                    t["person_label"] = _instance_label(t["person"])
                    turns.append((t["ts"], order, t))
            finally:
                conn.close()
        turns.sort(key=lambda x: (x[0], x[1]))
        ordered = []
        for _, _, t in turns:
            t.pop("ts", None)
            ordered.append(t)
        return {
            "date": period,
            "count": len(ordered),
            "turns": ordered,
            "series": [{"key": n, "label": _instance_label(n)} for n in series_keys],
        }

    # ---------- 记忆与梳理监控 ----------

    @app.get("/api/memory/overview")
    def memory_overview(instance: str = ""):
        """记忆库规模/结构/增长 + 夜间固化状态与运行记录（只读）。"""
        db_names, person_filter = _stats_db_names(instance)
        db_names = [n for n in db_names if not person_filter or n == person_filter]
        now = datetime.now()
        today = date.today()
        start = today - timedelta(days=29)
        cutoff_24h = (now - timedelta(hours=24)).strftime("%Y-%m-%d %H:%M:%S")

        dims: dict[str, int] = {}
        sources: dict[str, int] = {}
        types: dict[str, int] = {}
        growth: dict[str, dict[str, int]] = {}
        history: dict[str, dict] = {}
        recent_all: list[dict] = []
        instances = []
        totals = {
            "memories": 0,
            "latent": 0,
            "embeddings": 0,
            "conflicts": 0,
            "profile_versions": 0,
        }

        for n in db_names:
            conn = _open_stats_db(n)
            try:
                rows = conn.execute(
                    "SELECT id, content, dimension, source, importance, strength,"
                    " memory_type, last_used_ts, ts FROM memories WHERE status='active'"
                ).fetchall()
                latent = 0
                inst_dim: dict[str, int] = {}
                for r in rows:
                    dims[r["dimension"]] = dims.get(r["dimension"], 0) + 1
                    inst_dim[r["dimension"]] = inst_dim.get(r["dimension"], 0) + 1
                    sources[r["source"]] = sources.get(r["source"], 0) + 1
                    types[r["memory_type"]] = types.get(r["memory_type"], 0) + 1
                    if r["dimension"] != "photo" and _effective_strength(r, now) < LATENT_THRESHOLD:
                        latent += 1

                embeddings = conn.execute(
                    "SELECT COUNT(*) FROM memory_embeddings"
                ).fetchone()[0]
                conflicts = conn.execute(
                    "SELECT COUNT(*) FROM conflicts WHERE status='active'"
                ).fetchone()[0]
                prow = conn.execute(
                    "SELECT COUNT(*) AS n, MAX(ts) AS latest_ts FROM core_profile"
                ).fetchone()
                latest_profile = conn.execute(
                    "SELECT content FROM core_profile ORDER BY id DESC LIMIT 1"
                ).fetchone()
                profile = {
                    "versions": prow["n"],
                    "latest_ts": prow["latest_ts"] or "",
                    "chars": len(latest_profile["content"]) if latest_profile else 0,
                }
                turns_24h = conn.execute(
                    "SELECT COUNT(*) FROM conversations WHERE role='user' AND ts >= ?",
                    (cutoff_24h,),
                ).fetchone()[0]
                state = _read_instance_json(n, "consolidate_state.json")
                pending_since = state.get("pending_since") or ""
                pending_days = 0
                if pending_since:
                    try:
                        pending_days = (today - date.fromisoformat(pending_since)).days + 1
                    except ValueError:
                        pending_days = 0

                for g in conn.execute(
                    "SELECT date(ts) AS d, COUNT(*) AS c FROM memories"
                    " WHERE date(ts) BETWEEN ? AND ? GROUP BY d",
                    (start.isoformat(), today.isoformat()),
                ).fetchall():
                    bucket = growth.setdefault(g["d"], {})
                    bucket[n] = g["c"]

                # 固化产出可回溯:source='consolidate' 的新增记忆 + 画像版本
                for r in conn.execute(
                    "SELECT content, dimension, importance, ts FROM memories"
                    " WHERE source='consolidate' AND status='active' ORDER BY ts DESC"
                ).fetchall():
                    d = r["ts"][:10]
                    entry = history.setdefault(
                        d, {"date": d, "by": {}, "count": 0, "items": [], "profiles": []}
                    )
                    entry["count"] += 1
                    entry["by"][n] = entry["by"].get(n, 0) + 1
                    entry["items"].append(
                        {
                            "person": n,
                            "person_label": _instance_label(n),
                            "dimension": r["dimension"],
                            "dimension_name": DIMENSION_NAMES.get(r["dimension"], r["dimension"]),
                            "content": r["content"][:240] + ("…" if len(r["content"]) > 240 else ""),
                            "importance": r["importance"],
                            "ts": r["ts"],
                        }
                    )
                for p in conn.execute(
                    "SELECT version, ts, content FROM core_profile ORDER BY id"
                ).fetchall():
                    d = p["ts"][:10]
                    entry = history.setdefault(
                        d, {"date": d, "by": {}, "count": 0, "items": [], "profiles": []}
                    )
                    entry["profiles"].append(
                        {
                            "person": n,
                            "person_label": _instance_label(n),
                            "version": p["version"],
                            "ts": p["ts"],
                            "chars": len(p["content"]),
                            "content": p["content"],
                        }
                    )

                for r in sorted(rows, key=lambda x: x["ts"], reverse=True)[:8]:
                    recent_all.append(
                        {
                            "id": r["id"],
                            "person": n,
                            "person_label": _instance_label(n),
                            "content": r["content"][:240] + ("…" if len(r["content"]) > 240 else ""),
                            "dimension": r["dimension"],
                            "dimension_name": DIMENSION_NAMES.get(r["dimension"], r["dimension"]),
                            "source": r["source"],
                            "source_name": _SOURCE_LABELS.get(r["source"], r["source"]),
                            "importance": r["importance"],
                            "strength": round(_effective_strength(r, now) * 100),
                            "ts": r["ts"],
                        }
                    )

                instances.append(
                    {
                        "key": n,
                        "label": _instance_label(n),
                        "memories": len(rows),
                        "latent": latent,
                        "embeddings": embeddings,
                        "conflicts": conflicts,
                        "dimensions": sorted(
                            [
                                {
                                    "key": k,
                                    "name": DIMENSION_NAMES.get(k, k),
                                    "count": v,
                                }
                                for k, v in inst_dim.items()
                            ],
                            key=lambda x: -x["count"],
                        ),
                        "profile": profile,
                        "consolidation": {
                            "state": state,
                            "pending_days": pending_days,
                            "recent_24h": turns_24h,
                            "runs": _read_runs(n, 5),
                            "evolution": _recent_evolution(n, 6),
                        },
                    }
                )

                totals["memories"] += len(rows)
                totals["latent"] += latent
                totals["embeddings"] += embeddings
                totals["conflicts"] += conflicts
                totals["profile_versions"] += profile["versions"]
            finally:
                conn.close()

        growth_list = []
        cur = start
        while cur <= today:
            d = cur.isoformat()
            by = {n: growth.get(d, {}).get(n, 0) for n in db_names}
            growth_list.append({"date": d, "count": sum(by.values()), "by": by})
            cur += timedelta(days=1)

        recent_all.sort(key=lambda m: m["ts"], reverse=True)
        history_list_all = sorted(history.values(), key=lambda x: x["date"])

        # 在最早与最晚固化日之间补上全量日期(含无固化的空白天)，让时间轴比例真实
        if history_list_all:
            first_d = date.fromisoformat(history_list_all[0]["date"])
            last_d = date.fromisoformat(history_list_all[-1]["date"])
            lookup = {h["date"]: h for h in history_list_all}
            filled = []
            cur = first_d
            while cur <= last_d:
                d = cur.isoformat()
                entry = lookup.get(d) or {"date": d, "by": {}, "count": 0, "items": [], "profiles": []}
                filled.append(entry)
                cur += timedelta(days=1)
            history_list = filled
        else:
            history_list = history_list_all
        # 左旧右新，超过30天只保留最近30天
        history_list = filled
        if len(history_list) > 30:
            history_list = history_list[-30:]
        return {
            "start": start.isoformat(),
            "end": today.isoformat(),
            "series": [{"key": n, "label": _instance_label(n)} for n in db_names],
            "totals": totals,
            "dimensions": [
                {"key": k, "name": DIMENSION_NAMES.get(k, k), "count": v}
                for k, v in sorted(dims.items(), key=lambda kv: -kv[1])
            ],
            "sources": [
                {"key": k, "name": _SOURCE_LABELS.get(k, k), "count": v}
                for k, v in sorted(sources.items(), key=lambda kv: -kv[1])
            ],
            "types": [
                {"key": k, "name": _TYPE_LABELS.get(k, k), "count": v}
                for k, v in sorted(types.items(), key=lambda kv: -kv[1])
            ],
            "growth": growth_list,
            "recent_memories": recent_all[:10],
            "consolidation_history": history_list,
            "instances": instances,
        }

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
