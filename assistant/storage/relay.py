"""跨实例记忆中继:家人向"我的分身"透露的信息,回流到 TA 自己实例的记忆库。

两个实例是独立进程、独立数据库,不做跨实例直接写库——那会绕过目标实例
自己的去重/合并/embedding/多维表格同步管线。改用文件中转箱交接:
- 源实例把候选条目追加到 data/<目标实例>/inbox/pending.jsonl;
- 目标实例周期性认领(rename 抢占)后消费,走自己的完整入库管线;
- 消费完成归档到 inbox/processed/,原始记录保留(可追溯、可回滚)。
"""
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path

from assistant.storage.db import DATA_DIR

log = logging.getLogger("relay")

# 所有实例共享的数据根目录(data/me、data/wife 的父目录)
DATA_ROOT = Path(__file__).resolve().parents[2] / "data"

# 首次中继知情提示的状态记录(当前实例,按家人 union_id 去重)
_NOTIFIED_FILE = DATA_DIR / "relay_state.json"

# 主动转达的本地状态(当前实例):
# - delivered_ids:已送达的消息 id(防目标实例重复推送,保留最近 200 条)
# - outbox:已投递待回执的转达记录(回执到达时按 id 找到发起者同步结果)
_DELIVERED_KEY = "delivered_ids"
_DELIVERED_KEEP = 200
_OUTBOX_FILE = DATA_DIR / "relay_outbox.json"


def _inbox_dir(instance: str) -> Path:
    return DATA_ROOT / instance / "inbox"


def append_entry(target_instance: str, entry: dict) -> bool:
    """源实例投递:向目标实例的中转箱追加一条中继记录(一行 JSON)。"""
    inbox = _inbox_dir(target_instance)
    inbox.mkdir(parents=True, exist_ok=True)
    pending = inbox / "pending.jsonl"
    try:
        with open(pending, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return True
    except OSError:
        log.exception("写入记忆中继失败: %s", target_instance)
        return False


# 未消费遗留文件的新鲜度阈值(秒):新鲜的 processing 文件说明另有常驻进程
# 正在消费,不能碰(抢工会导致同一条转达被重复推送);只接管上次消费中断
# (进程崩溃)遗留的过期文件。常驻进程每 30 秒一轮、单轮消费仅数秒,120 秒
# 足以区分"活着但慢"与"已崩溃"。
_PROCESSING_STALE_SECONDS = 120


def claim_pending(instance: str) -> tuple[list, Path | None]:
    """目标实例认领中转箱:pending.jsonl 原子 rename 为进程专属的 processing 文件。

    上次消费中断的遗留文件仅在超过新鲜度阈值后才接管;新鲜文件说明另有
    常驻进程正在消费,跳过以免重复推送。多进程互斥全靠 rename 的原子性。
    返回 (条目列表, 认领文件路径);无可消费内容时返回 ([], None)。
    """
    inbox = _inbox_dir(instance)
    pending = inbox / "pending.jsonl"
    claimed = inbox / f"processing.{os.getpid()}-{time.time_ns()}.jsonl"
    path = None
    if pending.exists():
        try:
            pending.rename(claimed)
        except OSError:
            log.warning("认领中转箱失败(文件可能被占用),稍后重试")
            return [], None
        path = claimed
    else:
        # 崩溃恢复:扫描未消费遗留,只接管过期的(原子 rename,跨进程先到先得)
        legacy = inbox / "processing.jsonl"  # 旧版固定名遗留
        for leftover in [legacy, *sorted(inbox.glob("processing.*.jsonl"))]:
            if not leftover.exists():
                continue
            try:
                age = time.time() - leftover.stat().st_mtime
            except OSError:
                continue
            if age < _PROCESSING_STALE_SECONDS:
                continue  # 新鲜文件:另一进程正在消费,不抢工
            try:
                leftover.rename(claimed)
            except OSError:
                continue  # 已被别的进程抢走,看下一个
            path = claimed
            break
    if path is None or not path.exists():
        return [], None
    if path.stat().st_size == 0:
        try:
            path.unlink()
        except OSError:
            pass
        return [], None
    os.utime(path, None)  # mtime 刷新为认领时刻,新鲜度从消费开始算
    entries = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        log.exception("读取中转箱失败")
        return [], path
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            log.warning("中转箱存在无法解析的行,跳过: %s", line[:80])
    return entries, path


def finish_claimed(path: Path | None) -> None:
    """消费完成:归档已消费内容到 processed/,保留原始记录。"""
    if path is None or not path.exists():
        return
    try:
        processed = path.parent / "processed"
        processed.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest = processed / f"{stamp}.jsonl"
        n = 0
        while dest.exists() and n < 50:  # 多进程同秒归档防撞名
            n += 1
            dest = processed / f"{stamp}-{os.getpid()}-{n}.jsonl"
        path.rename(dest)
    except OSError:
        log.exception("中转箱归档失败")


def drop_pending_for_speaker(instance: str, union_id: str) -> bool:
    """豁免:删除该说话人最近一条尚未被认领的中继记录。

    供家人行使「这条不要记」:只来得及撤回未消费的内容,
    已入对方库的走对方库的正常纠正流程。
    """
    pending = _inbox_dir(instance) / "pending.jsonl"
    if not pending.exists():
        return False
    try:
        lines = pending.read_text(encoding="utf-8").splitlines()
    except OSError:
        return False
    idx = None
    for i in range(len(lines) - 1, -1, -1):
        try:
            entry = json.loads(lines[i])
        except json.JSONDecodeError:
            continue
        if (entry.get("speaker") or {}).get("union_id") == union_id:
            idx = i
            break
    if idx is None:
        return False
    lines.pop(idx)
    tmp = pending.with_name("pending.tmp")
    tmp.write_text(
        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
    )
    os.replace(tmp, pending)
    return True


# ---------- 首次中继知情提示状态(当前实例) ----------

def is_relay_notified(union_id: str) -> bool:
    if not union_id or not _NOTIFIED_FILE.exists():
        return False
    try:
        data = json.loads(_NOTIFIED_FILE.read_text(encoding="utf-8"))
        return union_id in (data.get("notified") or {})
    except (json.JSONDecodeError, OSError):
        return False


def mark_relay_notified(union_id: str) -> None:
    if not union_id:
        return
    data = {"notified": {}}
    if _NOTIFIED_FILE.exists():
        try:
            loaded = json.loads(_NOTIFIED_FILE.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("notified"), dict):
                data = loaded
        except (json.JSONDecodeError, OSError):
            pass
    data["notified"][union_id] = datetime.now().isoformat(timespec="seconds")
    _NOTIFIED_FILE.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ---------- 已送达消息去重(当前实例,目标侧消费用) ----------

def is_message_delivered(msg_id: str) -> bool:
    if not msg_id or not _NOTIFIED_FILE.exists():
        return False
    try:
        data = json.loads(_NOTIFIED_FILE.read_text(encoding="utf-8"))
        return msg_id in (data.get(_DELIVERED_KEY) or [])
    except (json.JSONDecodeError, OSError):
        return False


def mark_message_delivered(msg_id: str) -> None:
    if not msg_id:
        return
    data: dict = {}
    if _NOTIFIED_FILE.exists():
        try:
            loaded = json.loads(_NOTIFIED_FILE.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (json.JSONDecodeError, OSError):
            pass
    ids = data.get(_DELIVERED_KEY) or []
    if msg_id in ids:
        return
    ids.append(msg_id)
    data[_DELIVERED_KEY] = ids[-_DELIVERED_KEEP:]
    _NOTIFIED_FILE.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ---------- 主动转达发件箱(当前实例,发起侧回执用) ----------

def _load_outbox() -> list:
    if _OUTBOX_FILE.exists():
        try:
            data = json.loads(_OUTBOX_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except (json.JSONDecodeError, OSError):
            pass
    return []


def _save_outbox(entries: list) -> None:
    _OUTBOX_FILE.write_text(
        json.dumps(entries[-_DELIVERED_KEEP:], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def add_outbox(record: dict) -> None:
    """记录一次已投递的主动转达,等待对方实例回执。"""
    entries = _load_outbox()
    entries.append(record)
    _save_outbox(entries)


def get_outbox(msg_id: str) -> dict | None:
    for e in _load_outbox():
        if e.get("id") == msg_id:
            return e
    return None


def update_outbox(msg_id: str, **fields) -> None:
    entries = _load_outbox()
    changed = False
    for e in entries:
        if e.get("id") == msg_id:
            e.update(fields)
            changed = True
            break
    if changed:
        _save_outbox(entries)
