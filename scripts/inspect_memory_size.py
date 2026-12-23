"""盘点当前记忆规模:各分区大小、注入总量估算、history 长度分布。"""
from __future__ import annotations

import json
import sqlite3
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INSTANCES = ("me", "wife")


def inspect(inst: str) -> dict:
    db_path = ROOT / "data" / inst / "assistant.db"
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    # 1. 档案条目分区统计
    rows = conn.execute(
        "SELECT importance, dimension, memory_type, status,"
        " LENGTH(content) AS L, content"
        " FROM memories WHERE status='active'"
    ).fetchall()
    total_chars = sum(r["L"] for r in rows)
    by_importance = {"0": 0, "1": 0, "2": 0}
    chars_by_importance = {"0": 0, "1": 0, "2": 0}
    by_dimension: dict[str, int] = {}
    chars_by_dimension: dict[str, int] = {}
    by_type: dict[str, int] = {}
    for r in rows:
        imp = str(r["importance"])
        by_importance[imp] = by_importance.get(imp, 0) + 1
        chars_by_importance[imp] = chars_by_importance.get(imp, 0) + r["L"]
        d = r["dimension"]
        by_dimension[d] = by_dimension.get(d, 0) + 1
        chars_by_dimension[d] = chars_by_dimension.get(d, 0) + r["L"]
        t = r["memory_type"]
        by_type[t] = by_type.get(t, 0) + 1

    # 2. 核心画像
    p = conn.execute(
        "SELECT content, version FROM core_profile ORDER BY id DESC LIMIT 1"
    ).fetchone()
    profile_len = len(p["content"]) if p else 0
    profile_version = p["version"] if p else None

    # 3. 对话历史:每个 session 的对话轮数、平均轮长
    convs = conn.execute(
        "SELECT session_id, role, LENGTH(content) AS L FROM conversations"
        " WHERE recorded=1 ORDER BY id"
    ).fetchall()
    session_turns: dict[str, int] = {}
    session_chars: dict[str, int] = {}
    for c in convs:
        sid = c["session_id"]
        session_turns[sid] = session_turns.get(sid, 0) + 1
        session_chars[sid] = session_chars.get(sid, 0) + c["L"]

    turn_counts = list(session_turns.values())
    char_counts = list(session_chars.values())
    # 平均每条消息长度
    avg_msg_len = statistics.mean([c["L"] for c in convs]) if convs else 0
    # history[-20:] 满载时的估算字符数
    history_full_est = avg_msg_len * 40

    # 4. 记忆 embedding 覆盖率
    emb_count = conn.execute(
        "SELECT COUNT(*) AS n FROM memory_embeddings"
    ).fetchone()["n"]

    conn.close()

    return {
        "instance": inst,
        "memories_total": len(rows),
        "memories_total_chars": total_chars,
        "by_importance": by_importance,
        "chars_by_importance": chars_by_importance,
        "by_dimension": by_dimension,
        "chars_by_dimension": chars_by_dimension,
        "by_memory_type": by_type,
        "core_profile_chars": profile_len,
        "core_profile_version": profile_version,
        "embedding_coverage": f"{emb_count}/{len(rows)}",
        "sessions": len(session_turns),
        "convs_total": len(convs),
        "avg_turns_per_session": round(statistics.mean(turn_counts), 1) if turn_counts else 0,
        "max_turns_per_session": max(turn_counts) if turn_counts else 0,
        "avg_msg_len_chars": round(avg_msg_len, 1),
        "history_20_turns_chars_est": round(history_full_est),
        "current_full_inject_est": total_chars + profile_len,
    }


def main():
    out = {inst: inspect(inst) for inst in INSTANCES}
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
