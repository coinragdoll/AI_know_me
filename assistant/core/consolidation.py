"""睡眠固化(仿人脑夜间记忆整理):把白天的零散经历整理成长期认知。

入口:
- `python main.py consolidate`        手动强制执行一次完整固化;
- `python main.py consolidate --auto` 用量驱动(建议挂计划任务每日清晨调):
  最近 24 小时对话超过阈值 → 本次跑;否则累计静默天数,超过阈值才跑。

六个步骤:
1. 潜伏盘点:统计有效强度已衰减到阈值以下的记忆(仅报告,不删除——
   衰减在读取时计算,潜伏记忆被检索命中仍可浮现);
2. 合并同类项:embedding 相似度 ≥ 阈值的档案聚类,LLM 逐组合并为一条;
3. 蒸馏情景:从情景记忆(episode)中提炼反复出现的稳定特质,
   蒸馏为语义记忆(semantic)——对应海马体→皮层的固化过程;
3.5 经验蒸馏:从多张同类方案卡中提炼通用解决套路,多次印证的经验升格;
4. 矛盾裁决:对登记的矛盾对,由 LLM 依据新旧与可信度裁决取舍;
5. 画像重建:距上一版画像超过 30 天且档案有足量增量时,自动重建核心画像。

所有写操作都走 MemoryStore(带进化日志与云端同步回调),每一步失败都不影响其余步骤。
"""
import json
import logging
from datetime import date, datetime

import numpy as np

from assistant.adapters.llm import LLMAdapter
from assistant.core.profile import generate_profile
from assistant.core.retrieval import MemoryRetriever, _unpack_embedding
from assistant.storage.db import DATA_DIR, Database
from assistant.storage.memory_store import DIMENSION_NAMES, NOT_PHOTO, MemoryStore

log = logging.getLogger("consolidate")

# 用量驱动阈值:最近 24 小时对话超过前者立即固化;否则累计静默天数,超过后者再固化。
# 计数窗口取"最近 24 小时"而非"当天":固化挂在计划任务 06:00 跑,若按自然日统计,
# 那个时刻"今天"才过去 6 小时,发言数必然接近 0,阈值永远不可能触发。
RECENT_TURN_THRESHOLD = 10
QUIET_DAYS_LIMIT = 10
STATE_FILE = DATA_DIR / "consolidate_state.json"
RUNS_FILE = DATA_DIR / "consolidation_runs.jsonl"

MERGE_SIM_THRESHOLD = 0.88  # 视为"同一件事"的相似度门槛
MERGE_CLUSTER_MAX = 4       # 单组最多合并条数,控制提示词长度
DISTILL_MIN_EPISODES = 3    # 至少这么多情景记忆才值得蒸馏
DISTILL_EPISODE_CAP = 40    # 单次蒸馏最多喂给 LLM 的情景条数
DISTILL_MIN_SOLUTIONS = 2   # 至少这么多方案卡才值得蒸馏通用套路
DISTILL_SOLUTION_CAP = 30   # 单次蒸馏最多喂给 LLM 的方案卡条数
PROFILE_STALE_DAYS = 30     # 画像超过多少天重建
PROFILE_MIN_NEW = 3         # 至少新增多少条档案才值得重建画像

MERGE_PROMPT = """下面几条档案记录说的是同一件事或高度相近的信息,请合并为一条最佳版本。
要求:第三人称;保留最具体、最新的细节;不超过 80 字;只输出合并后的正文,不要任何解释。

条目:
{entries}"""

DISTILL_PROMPT = """下面是这位用户近期的一些情景记忆(带时间场景的具体事件)。
请从中提炼出反复出现、可以稳定描述这个人的特质或规律,写成语义记忆。

要求:
1. 只提炼至少两条情景共同印证的规律,单次的孤立事件不提炼;
2. 每条用第三人称陈述,如"用户面对压力时倾向于先独处消化";
3. 与【既有语义记忆】重复的不要再输出;
4. 输出严格 JSON 数组,没有可提炼的就输出 []:
[{{"content":"...","dimension":"fact|preference|value|emotion|plan|style|other","importance":1或2}}]
只输出 JSON,不要任何额外文字。

【情景记忆】
{episodes}

【既有语义记忆】
{existing}"""

CONFLICT_PROMPT = """档案中登记了一对矛盾记录,请裁决。
A:{a}
B:{b}

判断哪条更符合现状(一般以更晚记录、更明确表态的为准),输出严格 JSON:
{{"resolution":"keep_a|keep_b|coexist","reason":"一句话依据"}}
- keep_a/keep_b:保留该条,另一条视为过时
- coexist:两者可能描述不同情境,都保留
只输出 JSON,不要任何额外文字。"""

SOLUTION_DISTILL_PROMPT = """下面是用户积累的"问题→方案"经验卡。请从中提炼出
跨越多个具体问题的通用解决套路(适用于同类问题的通用经验)。

要求:
1. 只提炼至少两张经验卡共同印证的套路,孤立的单张不提炼;
2. 每条写成"【问题】同类问题的症状特征 + 【方案】通用处理套路"的形式,
   保留关键工具名/错误码等特征词,方便将来检索命中;
3. 经验卡中若已有概括性的通用套路条目,不要基于它再重复提炼;
4. 输出严格 JSON 数组,没有可提炼的就输出 []:
[{{"content":"【问题】...【方案】...","importance":1或2}}]
只输出 JSON,不要任何额外文字。

【经验卡】
{cards}"""


def _record_run(mode: str, reason: str, stats: dict, report: list[str]) -> None:
    """固化运行留痕:供使用看板展示最近的梳理过程(纯文本 JSONL,可读可删)。"""
    entry = {
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": mode,
        "reason": reason,
        "stats": stats,
        "report": report,
    }
    try:
        RUNS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(RUNS_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        log.exception("固化运行记录写入失败")


def run_consolidation(mode: str = "manual", reason: str = "") -> str:
    """执行一次完整的睡眠固化,返回人类可读的报告。"""
    llm = LLMAdapter()
    db = Database()
    store = MemoryStore(db)
    retriever = MemoryRetriever(db)

    report = ["睡眠固化完成:"]
    stats: dict = {}

    # 1. 潜伏盘点
    latent = store.latent_count()
    stats["latent"] = latent
    report.append(f"- 潜伏记忆:{latent} 条(已淡出日常注入,未删除)")

    # 2. 合并同类项
    try:
        merged = _merge_similar(llm, db, store, retriever)
        stats["merged"] = merged
        report.append(f"- 合并同类项:{merged} 组")
    except Exception:
        log.exception("合并同类项失败")
        stats["merged"] = None
        report.append("- 合并同类项:失败(见日志)")

    # 3. 蒸馏情景 → 语义
    try:
        distilled = _distill_episodes(llm, db, store)
        stats["distilled"] = distilled
        report.append(f"- 蒸馏情景记忆:新增 {distilled} 条语义记忆")
    except Exception:
        log.exception("蒸馏情景失败")
        stats["distilled"] = None
        report.append("- 蒸馏情景:失败(见日志)")

    # 3.5 经验蒸馏:同类方案卡 → 通用解决套路
    try:
        distilled_sol = _distill_solutions(llm, db, store, retriever)
        stats["distilled_solutions"] = distilled_sol
        report.append(f"- 经验蒸馏:新增 {distilled_sol} 条通用套路")
    except Exception:
        log.exception("经验蒸馏失败")
        stats["distilled_solutions"] = None
        report.append("- 经验蒸馏:失败(见日志)")

    # 4. 矛盾裁决
    try:
        resolved = _resolve_conflicts(llm, db)
        stats["conflicts_resolved"] = resolved
        report.append(f"- 矛盾裁决:处理 {resolved} 对")
    except Exception:
        log.exception("矛盾裁决失败")
        stats["conflicts_resolved"] = None
        report.append("- 矛盾裁决:失败(见日志)")

    # 5. 画像重建
    try:
        if _should_rebuild_profile(db):
            profile = generate_profile(llm, db)
            stats["profile"] = "rebuilt" if profile else "failed"
            report.append("- 核心画像:已重建" if profile else "- 核心画像:重建失败")
        else:
            stats["profile"] = "skipped"
            report.append("- 核心画像:无需重建")
    except Exception:
        log.exception("画像重建失败")
        stats["profile"] = "failed"
        report.append("- 核心画像:失败(见日志)")

    summary = "\n".join(report)
    log.info("\n%s", summary)
    _record_run(mode, reason, stats, report)
    return summary


# ---------- 用量驱动的自动模式(--auto) ----------

def run_consolidation_auto() -> str:
    """按使用量决定要不要固化,返回决策与结果报告。

    规则:
    1. 最近 24 小时对话超过 RECENT_TURN_THRESHOLD 次 → 本次固化;
    2. 否则进入静默累计,连续超过 QUIET_DAYS_LIMIT 天才固化;
    每次固化后重新计数。状态存于 consolidate_state.json,纯文本可读。
    """
    state = _load_state()
    today = date.today().isoformat()
    turns = _recent_user_turns()

    # 静默累计起点:上一次成功固化时写入的是 pending_since=None(key 存在、值为空),
    # 所以必须按值判空,不能用 setdefault —— setdefault 只在 key 缺失时写入,
    # 对 None 值是空操作,会让累计天数永远停在 1、"静默 10 天"这条路径彻底失效。
    pending_since = state.get("pending_since")
    if pending_since:
        try:
            quiet_days = (date.today() - date.fromisoformat(pending_since)).days + 1
        except ValueError:
            pending_since = None
            quiet_days = 1
    else:
        quiet_days = 1

    if turns > RECENT_TURN_THRESHOLD:
        reason = f"最近24小时对话 {turns} 次(超过 {RECENT_TURN_THRESHOLD})"
    elif quiet_days > QUIET_DAYS_LIMIT:
        reason = f"对话偏少已累计 {quiet_days} 天(超过 {QUIET_DAYS_LIMIT})"
    else:
        # 未达条件:首次记录累计起点,之后延续原点不覆盖
        state["pending_since"] = pending_since or today
        state["last_check"] = today
        _save_state(state)
        msg = (
            f"跳过固化:最近24小时对话 {turns} 次(未超 {RECENT_TURN_THRESHOLD}),"
            f"静默累计 {quiet_days}/{QUIET_DAYS_LIMIT} 天"
        )
        log.info(msg)
        return msg

    summary = run_consolidation(mode="auto", reason=reason)
    _save_state(
        {"last_run": today, "last_reason": reason, "pending_since": None}
    )
    return f"触发条件:{reason}\n{summary}"


def _recent_user_turns(hours: int = 24) -> int:
    """最近 hours 小时内的用户发言条数(对话量计数口径)。

    用滚动窗口而不是自然日:固化任务固定在 06:00 触发,按 date(ts)=今天 统计
    只会数到凌晨那几个小时,活跃期全被切掉,导致阈值恒不达标。
    """
    db = Database()
    rows = db.query(
        "SELECT COUNT(*) AS n FROM conversations"
        " WHERE role='user' AND ts >= datetime('now','localtime',?)",
        (f"-{int(hours)} hours",),
    )
    return int(rows[0]["n"]) if rows else 0


def _load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_state(state: dict):
    try:
        STATE_FILE.write_text(
            json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError:
        log.exception("固化状态保存失败")


# ---------- 2. 合并同类项 ----------

def _merge_similar(
    llm: LLMAdapter, db: Database, store: MemoryStore, retriever: MemoryRetriever
) -> int:
    """贪心聚类高相似档案,LLM 逐组合并。返回合并的组数。"""
    rows = db.query(
        "SELECT m.id, m.content, m.dimension, m.importance, e.embedding"
        " FROM memories m INNER JOIN memory_embeddings e ON e.memory_id = m.id"
        " WHERE m.status = 'active'"
        # 相册条目不参与合并:图片说明被并进普通记忆就再也找不回原件了
        " AND m.dimension != 'photo'"
    )
    if len(rows) < 2:
        return 0
    vecs = []
    valid = []
    for r in rows:
        try:
            v = _unpack_embedding(r["embedding"]).astype(np.float32)
            n = np.linalg.norm(v)
            if n > 0:
                v /= n
            vecs.append(v)
            valid.append(r)
        except Exception:  # noqa: BLE001
            continue
    if len(valid) < 2:
        return 0
    mat = np.stack(vecs)
    sim = mat @ mat.T

    clustered = set()
    groups = []
    for i in range(len(valid)):
        if valid[i]["id"] in clustered:
            continue
        group = [i]
        for j in range(i + 1, len(valid)):
            if valid[j]["id"] in clustered:
                continue
            if sim[i][j] >= MERGE_SIM_THRESHOLD and len(group) < MERGE_CLUSTER_MAX:
                group.append(j)
        for idx in group:
            clustered.add(valid[idx]["id"])
        if len(group) >= 2:
            groups.append([valid[idx] for idx in group])

    merged_count = 0
    for group in groups:
        entries = "\n".join(f"- [id={r['id']}] {r['content']}" for r in group)
        try:
            best = llm.chat(
                [
                    {"role": "system", "content": "你是档案合并器,只输出合并后的正文。"},
                    {"role": "user", "content": MERGE_PROMPT.format(entries=entries)},
                ],
                simple=True,  # 夜间固化合并走 flash
            ).strip()
        except Exception:
            log.exception("合并调用失败,跳过该组")
            continue
        if not best:
            continue
        # 保留 id 最小的为正本,其余软删除
        keeper = min(group, key=lambda r: r["id"])
        losers = [r for r in group if r["id"] != keeper["id"]]
        store.update(
            keeper["id"],
            content=best,
            importance=max(int(r["importance"]) for r in group),
        )
        for r in losers:
            store.delete(r["id"])  # 软删除 + 同步回调(原始记录保留)
            db.execute("DELETE FROM memory_embeddings WHERE memory_id=?", (r["id"],))
        # 正本内容变了,重建 embedding
        db.execute(
            "DELETE FROM memory_embeddings WHERE memory_id=?", (keeper["id"],)
        )
        retriever.embed_memory(keeper["id"], best)
        store._log_evolution(
            best, keeper["dimension"], "consolidate"
        )
        merged_count += 1
        log.info(
            "合并 %d 条为一条(id=%d):%s", len(group), keeper["id"], best[:40]
        )
    return merged_count


# ---------- 3. 蒸馏情景 → 语义 ----------

def _distill_episodes(llm: LLMAdapter, db: Database, store: MemoryStore) -> int:
    episodes = db.query(
        "SELECT content FROM memories"
        " WHERE status='active' AND memory_type='episode' ORDER BY id DESC LIMIT ?",
        (DISTILL_EPISODE_CAP,),
    )
    if len(episodes) < DISTILL_MIN_EPISODES:
        return 0
    existing = db.query(
        "SELECT content FROM memories"
        " WHERE status='active' AND memory_type='semantic'"
        f"{NOT_PHOTO} ORDER BY id DESC LIMIT 60"
    )
    episode_text = "\n".join(f"- {e['content']}" for e in episodes)
    existing_text = "\n".join(f"- {e['content']}" for e in existing) or "(空)"

    raw = llm.chat(
        [
            {"role": "system", "content": "你是记忆蒸馏器,只输出 JSON。"},
            {
                "role": "user",
                "content": DISTILL_PROMPT.format(
                    episodes=episode_text, existing=existing_text
                ),
            },
        ],
        simple=True,  # 夜间固化蒸馏走 flash
    )
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end <= start:
        return 0
    try:
        items = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        log.warning("蒸馏结果无法解析: %s", raw[:200])
        return 0

    count = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        content = str(item.get("content", "")).strip()
        if not content:
            continue
        dim = str(item.get("dimension", "other"))
        importance = int(item.get("importance", 1) or 1)
        if store.add(
            content=content,
            dimension=dim if dim in DIMENSION_NAMES else "other",
            source="consolidate",
            importance=max(0, min(2, importance)),
            memory_type="semantic",
        ):
            count += 1
    return count


# ---------- 3.5 经验蒸馏:方案卡 → 通用套路 ----------

def _distill_solutions(
    llm: LLMAdapter, db: Database, store: MemoryStore, retriever: MemoryRetriever
) -> int:
    """从多张同类方案卡中蒸馏通用解决套路。

    多次被印证的经验才值得升格:至少 DISTILL_MIN_SOLUTIONS 张方案卡参与;
    已判无效(failed)的卡不进入蒸馏输入。蒸馏出的套路直接标记已验证。
    """
    cards = [
        c
        for c in store.active_solutions()
        if c.get("sol_status") != "failed"
    ][:DISTILL_SOLUTION_CAP]
    if len(cards) < DISTILL_MIN_SOLUTIONS:
        return 0

    def _flag(c):
        return {"verified": "已验证", "failed": "无效"}.get(
            c.get("sol_status", ""), "待验证"
        )

    card_text = "\n".join(f"- [{_flag(c)}] {c['content']}" for c in cards)
    raw = llm.chat(
        [
            {"role": "system", "content": "你是经验蒸馏器,只输出 JSON。"},
            {
                "role": "user",
                "content": SOLUTION_DISTILL_PROMPT.format(cards=card_text),
            },
        ],
        simple=True,  # 夜间固化经验蒸馏走 flash
    )
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end <= start:
        return 0
    try:
        items = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        log.warning("经验蒸馏结果无法解析: %s", raw[:200])
        return 0

    count = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        content = str(item.get("content", "")).strip()
        if not content:
            continue
        # 精确去重:跨次固化不重复写入同一条套路
        if db.query(
            "SELECT id FROM memories WHERE content LIKE ? AND status='active'",
            (f"%{content[:40]}%",),
        ):
            continue
        mid = store.upsert(
            content=content,
            dimension="solution",
            source="consolidate",
            importance=max(0, min(2, int(item.get("importance", 1) or 1))),
            memory_type="semantic",
        )
        if not mid:
            continue
        # 多张卡共同印证的套路视为已验证,提为高重要度常驻注入
        store.set_solution_status(mid, "verified")
        # 状态标记同步后正文有变化,embedding 以最终正文为准
        rows = db.query("SELECT content FROM memories WHERE id=?", (mid,))
        retriever.embed_memory(mid, rows[0]["content"] if rows else content)
        count += 1
        log.info("经验蒸馏新增通用套路(id=%d):%s", mid, content[:40])
    return count


# ---------- 4. 矛盾裁决 ----------

def _resolve_conflicts(llm: LLMAdapter, db: Database) -> int:
    conflicts = db.query(
        "SELECT * FROM conflicts WHERE status='active' ORDER BY id LIMIT 20"
    )
    resolved = 0
    for c in conflicts:
        rows = {
            r["id"]: r
            for r in db.query(
                "SELECT * FROM memories WHERE id IN (?,?)",
                (c["memory_a"], c["memory_b"]),
            )
        }
        a, b = rows.get(c["memory_a"]), rows.get(c["memory_b"])
        # 任一条已被删除/合并:矛盾自然消解
        if (
            not a
            or not b
            or a["status"] != "active"
            or b["status"] != "active"
        ):
            db.execute(
                "UPDATE conflicts SET status='resolved' WHERE id=?", (c["id"],)
            )
            resolved += 1
            continue
        try:
            raw = llm.chat(
                [
                    {"role": "system", "content": "你是档案裁决器,只输出 JSON。"},
                    {
                        "role": "user",
                        "content": CONFLICT_PROMPT.format(
                            a=f"[{a['ts']}] {a['content']}",
                            b=f"[{b['ts']}] {b['content']}",
                        ),
                    },
                ],
                simple=True,  # 夜间固化矛盾裁决走 flash
            )
            verdict = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
        except Exception:
            log.exception("矛盾裁决调用失败,保留待下次")
            continue
        resolution = str(verdict.get("resolution", "coexist"))
        if resolution == "keep_a":
            db.execute(
                "UPDATE memories SET status='deleted' WHERE id=?", (b["id"],)
            )
        elif resolution == "keep_b":
            db.execute(
                "UPDATE memories SET status='deleted' WHERE id=?", (a["id"],)
            )
        note = f"{c['note']} | 裁决:{resolution}({verdict.get('reason', '')})"
        db.execute(
            "UPDATE conflicts SET status='resolved', note=? WHERE id=?",
            (note, c["id"]),
        )
        resolved += 1
        log.info("矛盾 #%s 裁决:%s", c["id"], resolution)
    return resolved


# ---------- 5. 画像重建决策 ----------

def _should_rebuild_profile(db: Database) -> bool:
    from datetime import datetime

    rows = db.query("SELECT ts FROM core_profile ORDER BY id DESC LIMIT 1")
    if not rows:
        return bool(db.query("SELECT id FROM memories WHERE status='active' LIMIT 1"))
    try:
        last = datetime.fromisoformat(rows[0]["ts"])
    except (ValueError, TypeError):
        return True
    days = (datetime.now() - last).total_seconds() / 86400.0
    if days < PROFILE_STALE_DAYS:
        return False
    new_count = db.query(
        "SELECT COUNT(*) AS n FROM memories WHERE status='active'"
        f"{NOT_PHOTO} AND ts > ?",
        (rows[0]["ts"],),
    )[0]["n"]
    return new_count >= PROFILE_MIN_NEW
