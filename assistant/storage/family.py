"""家庭身份簿:记录主人与家人的通道身份,支撑"分身模式"。

每个实例一份 data/<instance>/family.json:
{
  "owner":   {"name": "张三", "relation": "", "union_id": "on_...", "open_id": "ou_..."},
  "members": [{"name": "李四", "relation": "妻子", "union_id": "...", "open_id": "..."}],
  "pending_family": {"name": "...", "relation": "..."}   // 等待下一位陌生发送者绑定
}

认人优先用 union_id:它在同一租户的所有飞书应用间一致,
而 open_id 按应用隔离(同一人在两个机器人下 open_id 不同)。
"""
import json
import logging
import threading
from pathlib import Path

log = logging.getLogger("family")

# 所有实例共享的数据根目录(data/me、data/wife 的父目录)
DATA_ROOT = Path(__file__).resolve().parents[2] / "data"


def find_sibling_instance_by_owner(union_id: str, exclude: str = "") -> str | None:
    """扫描兄弟实例的身份簿:某实例的 owner 与本实例某家人 union_id 相同,
    说明这位家人有自己的实例,返回该实例名;否则返回 None。

    union_id 在同一租户的所有飞书应用间一致,是跨实例认人的可靠键。
    """
    if not union_id:
        return None
    try:
        children = sorted(DATA_ROOT.iterdir())
    except OSError:
        return None
    for child in children:
        if not child.is_dir() or child.name == exclude:
            continue
        fpath = child / "family.json"
        if not fpath.exists():
            continue
        try:
            data = json.loads(fpath.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        owner = data.get("owner") or {}
        if owner.get("union_id") == union_id:
            return child.name
    return None


class FamilyBook:
    """身份簿读写。单进程个人助理规模,文件锁从简。"""

    def __init__(self, data_dir: Path):
        self.path = Path(data_dir) / "family.json"
        self._lock = threading.Lock()

    # ---------- 读写 ----------

    def _read(self) -> dict:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data.setdefault("owner", None)
                    data.setdefault("members", [])
                    data.setdefault("pending_family", None)
                    return data
            except (json.JSONDecodeError, OSError):
                log.exception("family.json 损坏,按空簿处理")
        return {"owner": None, "members": [], "pending_family": None}

    def _write(self, data: dict) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    # ---------- 认人 ----------

    def resolve(self, union_id: str = "", open_id: str = "") -> tuple[str, dict | None]:
        """返回 (role, info):owner / member / guest(主人已绑定) / stranger(尚无主人)。"""
        data = self._read()
        owner = data.get("owner")

        def match(p: dict) -> bool:
            return bool(
                (union_id and p.get("union_id") == union_id)
                or (open_id and p.get("open_id") == open_id)
            )

        if owner and match(owner):
            return "owner", owner
        for m in data.get("members", []):
            if match(m):
                return "member", m
        return ("guest", None) if owner else ("stranger", None)

    def owner_name(self) -> str:
        owner = self._read().get("owner") or {}
        return owner.get("name", "") or "主人"

    def has_pending(self) -> bool:
        return bool(self._read().get("pending_family"))

    # ---------- 绑定 ----------

    def bind_owner(self, name: str, union_id: str = "", open_id: str = "") -> None:
        data = self._read()
        data["owner"] = {
            "name": name,
            "relation": "",
            "union_id": union_id,
            "open_id": open_id,
        }
        self._write(data)
        log.info("绑定主人: %s", name)

    def arm_pending(self, name: str, relation: str = "") -> None:
        """主人发起:等下一位陌生发送者绑定为家人。"""
        data = self._read()
        data["pending_family"] = {"name": name, "relation": relation}
        self._write(data)
        log.info("待绑定家人: %s(%s)", name, relation or "未注明")

    def bind_pending(self, union_id: str = "", open_id: str = "") -> dict | None:
        """陌生发送者认领待定身份;成功返回 member,无待定返回 None。"""
        data = self._read()
        pending = data.get("pending_family")
        if not pending:
            return None
        member = {
            "name": pending.get("name", ""),
            "relation": pending.get("relation", ""),
            "union_id": union_id,
            "open_id": open_id,
        }
        data["members"] = [
            m for m in data.get("members", []) if m.get("name") != member["name"]
        ]
        data["members"].append(member)
        data["pending_family"] = None
        self._write(data)
        log.info("绑定家人: %s(%s)", member["name"], member["relation"] or "未注明")
        return member
