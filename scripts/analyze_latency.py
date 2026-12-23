"""分析历史回复时延:按周聚合,挑典型慢case。

方法论:
- 日志里每次 LLM 调用产生一行 httpx POST /chat/completions 日志(响应到达时刻)。
- 同一用户轮次内的多次 POST(工具循环)间隔通常 < 90s;
  两轮之间的间隔通常 > 90s(用户阅读+思考+打字)。
- 按 90s 间隔归并为 burst,每个 burst ≈ 一个用户轮次的 LLM 处理阶段。
- burst span = 末次 POST ts - 首次 POST ts ≈ LLM 侧处理时长。
  注意:不含语音转写、TTS 合成、消息投递等通道侧耗时,
  用户体感延迟 = burst span + 通道开销(语音轮约 +10~30s)。

局限:
- 单 POST burst(无工具调用)span=0,只能计入轮次数,无法测时长。
- 用户连续快速发问时,两轮可能被合并为一个 burst。
"""
from __future__ import annotations

import json
import re
import sqlite3
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_FILES = {
    "me": ROOT / "logs" / "me" / "feishu.log",
    "wife": ROOT / "logs" / "wife" / "feishu.log",
}
DB_FILES = {
    "me": ROOT / "data" / "me" / "assistant.db",
    "wife": ROOT / "data" / "wife" / "assistant.db",
}

POST_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ \[httpx2\] INFO HTTP Request:"
    r" POST [^ ]*?/(chat/completions|embeddings)"
)
BURST_GAP_SEC = 90


def parse_log(path: Path) -> list[tuple[datetime, str]]:
    if not path.exists():
        return []
    events: list[tuple[datetime, str]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = POST_RE.match(line)
            if not m:
                continue
            ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
            kind = "chat" if m.group(2) == "chat/completions" else "embed"
            events.append((ts, kind))
    events.sort(key=lambda x: x[0])
    return events


def group_bursts(events: list[tuple[datetime, str]]) -> list[dict]:
    """按间隔 <= BURST_GAP_SEC 归并 POST 事件为 burst。"""
    bursts: list[dict] = []
    cur: list[tuple[datetime, str]] = []
    for ts, kind in events:
        if cur and (ts - cur[-1][0]).total_seconds() > BURST_GAP_SEC:
            bursts.append(cur)
            cur = []
        cur.append((ts, kind))
    if cur:
        bursts.append(cur)

    result = []
    for b in bursts:
        chats = [ts for ts, k in b if k == "chat"]
        if not chats:
            continue
        first, last = chats[0], chats[-1]
        span = (last - first).total_seconds()
        result.append(
            {
                "start": first,
                "end": last,
                "span_sec": span,
                "n_chat": len(chats),
                "n_embed": sum(1 for _, k in b if k == "embed"),
            }
        )
    return result


def week_key(ts: datetime) -> str:
    iso = ts.isocalendar()
    return f"{iso[0]}-W{iso[1]:02d}"


def load_convs(db_path: Path) -> list[dict]:
    if not db_path.exists():
        return []
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT session_id, role, content, ts FROM conversations"
        " WHERE recorded=1 ORDER BY id ASC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def match_burst_to_conv(burst: dict, convs: list[dict]) -> tuple[dict, dict] | None:
    if not convs:
        return None
    end = burst["end"]
    best = None
    best_delta = None
    for i, row in enumerate(convs):
        if row["role"] != "assistant":
            continue
        try:
            ts = datetime.fromisoformat(row["ts"])
        except Exception:
            continue
        delta = abs((ts - end).total_seconds())
        if delta > 600:
            continue
        if best_delta is None or delta < best_delta:
            best_delta = delta
            best = (i, row)
    if best is None:
        return None
    idx, asst = best
    user_row = None
    for j in range(idx - 1, -1, -1):
        r = convs[j]
        if r["session_id"] == asst["session_id"] and r["role"] == "user":
            user_row = r
            break
    if user_row is None:
        return None
    return user_row, asst


def analyze(instance: str) -> dict:
    events = parse_log(LOG_FILES[instance])
    bursts = group_bursts(events)
    convs = load_convs(DB_FILES[instance])

    # 可测量 burst:span > 0(至少 2 次 chat POST)
    measurable = [b for b in bursts if b["span_sec"] > 0]
    all_bursts_spans = [b["span_sec"] for b in bursts]
    all_posts = [b["n_chat"] for b in bursts]

    weekly_span: dict[str, list[float]] = defaultdict(list)
    weekly_posts: dict[str, list[int]] = defaultdict(list)
    weekly_n: dict[str, int] = defaultdict(int)
    for b in bursts:
        wk = week_key(b["start"])
        weekly_n[wk] += 1
        weekly_span[wk].append(b["span_sec"])
        weekly_posts[wk].append(b["n_chat"])

    n_assistant = sum(1 for r in convs if r["role"] == "assistant")
    n_chat_total = sum(1 for _, k in events if k == "chat")

    # Top 慢 case
    slow = sorted(measurable, key=lambda x: -x["span_sec"])[:30]
    cases = []
    for b in slow:
        pair = match_burst_to_conv(b, convs)
        if not pair:
            continue
        user_row, asst_row = pair
        cases.append(
            {
                "ts": b["start"].isoformat(timespec="seconds"),
                "span_sec": round(b["span_sec"], 1),
                "n_chat": b["n_chat"],
                "n_embed": b["n_embed"],
                "session_id": user_row["session_id"],
                "user": user_row["content"][:500],
                "assistant": asst_row["content"][:800],
            }
        )
        if len(cases) >= 6:
            break

    return {
        "instance": instance,
        "n_bursts": len(bursts),
        "n_measurable": len(measurable),
        "n_assistant_rows_db": n_assistant,
        "n_chat_posts_total": n_chat_total,
        "avg_chat_per_burst": round(statistics.mean(all_posts), 2) if all_posts else 0,
        "avg_chat_per_turn_db": round(n_chat_total / max(1, n_assistant), 2),
        "avg_span": round(statistics.mean(all_bursts_spans), 1) if all_bursts_spans else 0,
        "median_span": round(statistics.median(all_bursts_spans), 1) if all_bursts_spans else 0,
        "p90_span": round(
            statistics.quantiles([s for s in all_bursts_spans if s > 0], n=10)[8], 1
        ) if len(measurable) >= 10 else None,
        "max_span": round(max(all_bursts_spans), 1) if all_bursts_spans else 0,
        "weekly": {
            wk: {
                "n": weekly_n[wk],
                "avg_span": round(statistics.mean(weekly_span[wk]), 1),
                "median_span": round(statistics.median(weekly_span[wk]), 1),
                "max_span": round(max(weekly_span[wk]), 1),
                "avg_posts": round(statistics.mean(weekly_posts[wk]), 2),
            }
            for wk in sorted(weekly_span)
        },
        "cases": cases,
    }


def main():
    out = {inst: analyze(inst) for inst in ("me", "wife")}
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
