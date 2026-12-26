"""SQLite 持久化层。

设计遵循 PRD 第 7 条:
- 数据全部落在本地 data/ 目录;
- 时间戳用本地时间 ISO 字符串,自描述、人类可读,保证百年可解读;
- 配合 memory_store.export() 可随时导出为纯文本(JSON/Markdown)。
"""
import logging
import os
import sqlite3
import threading
from pathlib import Path

from assistant.config import INSTANCE

log = logging.getLogger("db")

# 数据按实例隔离:每个实例一个独立数据库与档案目录
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / INSTANCE
DB_PATH = DATA_DIR / "assistant.db"

_SCHEMA = """
-- 完整对话日志:档案的原始素材,原则上永不删除
CREATE TABLE IF NOT EXISTS conversations(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL,
  role TEXT NOT NULL,              -- user / assistant
  content TEXT NOT NULL,
  recorded INTEGER NOT NULL DEFAULT 1,   -- 0 = 用户行使了"这条不要记"豁免
  ts TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);

-- 灵魂档案条目(F1.3):结构化的"关于我"的知识
CREATE TABLE IF NOT EXISTS memories(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  content TEXT NOT NULL,           -- 第三人称描述,如"用户害怕当众发言"
  dimension TEXT NOT NULL DEFAULT 'other',  -- fact/preference/value/emotion/plan/style/other
  source TEXT NOT NULL DEFAULT 'daily',     -- daily(日常沉淀) / interview(访谈) / manual / consolidate(夜间固化) / family_relay(家人转述中继) / group_chat(群聊蒸馏)
  emotion TEXT NOT NULL DEFAULT '',         -- 情绪色彩
  confidence REAL NOT NULL DEFAULT 0.8,     -- 置信度 0~1
  inheritable INTEGER NOT NULL DEFAULT 1,   -- F5.2 隐私分级:1=可传承 0=仅本人可见
  importance INTEGER NOT NULL DEFAULT 1,    -- 重要度 0=低 / 1=普通 / 2=高(常驻注入)
  strength REAL NOT NULL DEFAULT 1.0,       -- 记忆强度基线:被确认/使用加固,被纠正削弱;
                                            -- 时间衰减在读取时按 last_used_ts 计算,不直接改此值
  memory_type TEXT NOT NULL DEFAULT 'semantic',  -- episode(情景:具体事件)/semantic(语义:稳定认知)
  last_used_ts TEXT NOT NULL DEFAULT '',    -- 最近一次注入/加固时间,用于计算衰减
  sol_status TEXT NOT NULL DEFAULT '',      -- 方案卡验证状态:''=待验证 / verified=已验证 / failed=无效
  status TEXT NOT NULL DEFAULT 'active',
  ts TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);

-- 访谈进度:已问过的问题,避免重复
CREATE TABLE IF NOT EXISTS interview_progress(
  question TEXT PRIMARY KEY,
  dimension TEXT NOT NULL,
  asked_ts TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);

-- 访谈会话持久化:进程重启后恢复进行中的访谈
CREATE TABLE IF NOT EXISTS interview_sessions(
  session_id TEXT PRIMARY KEY,
  question TEXT NOT NULL,
  engine TEXT NOT NULL,
  answers TEXT NOT NULL DEFAULT '[]',      -- JSON 数组
  followups_left INTEGER NOT NULL DEFAULT 2,
  started_ts TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);

-- 核心画像(F3.2):由 LLM 基于全部档案定期重建,版本化归档
CREATE TABLE IF NOT EXISTS core_profile(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  version TEXT NOT NULL,                  -- 版本号,如 2026-08
  content TEXT NOT NULL,                  -- 画像文本(第三人称,<500字)
  ts TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);

-- 档案 embedding(F3.1):用于语义检索,替代纯时间排序
-- 1024 维 float32,SQLite BLOB 存储
CREATE TABLE IF NOT EXISTS memory_embeddings(
  memory_id INTEGER PRIMARY KEY,
  embedding BLOB NOT NULL,
  model TEXT NOT NULL DEFAULT 'text-embedding-v3',
  ts TEXT NOT NULL DEFAULT (datetime('now','localtime')),
  FOREIGN KEY(memory_id) REFERENCES memories(id)
);

-- 多维表格同步映射:本地档案 id -> 云端 record_id(幂等 upsert 的键)
CREATE TABLE IF NOT EXISTS bitable_sync(
  memory_id INTEGER PRIMARY KEY,
  record_id TEXT NOT NULL
);

-- 矛盾检测(F1.4):记录档案条目之间的矛盾关系
CREATE TABLE IF NOT EXISTS conflicts(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  memory_a INTEGER NOT NULL,
  memory_b INTEGER NOT NULL,
  note TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'active',
  ts TEXT NOT NULL DEFAULT (datetime('now','localtime')),
  UNIQUE(memory_a, memory_b)
);

-- 通道联系人:记录主人在各通道的身份,供跨通道主动触达(如飞书推送)
CREATE TABLE IF NOT EXISTS contacts(
  channel TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  ts TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);

-- 群聊消息暂存:群消息先原样落这里(无论机器人接不接话),后台批量蒸馏进主人档案。
-- 不逐条调 LLM,活跃群也能把"群里说过的事"沉淀下来而不烧调用量。
-- message_id 唯一:飞书事件重推时 INSERT OR IGNORE 直接跳过。
CREATE TABLE IF NOT EXISTS group_messages(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  chat_id TEXT NOT NULL,
  message_id TEXT NOT NULL UNIQUE,
  sender_name TEXT NOT NULL DEFAULT '',
  sender_open_id TEXT NOT NULL DEFAULT '',
  sender_union_id TEXT NOT NULL DEFAULT '',
  content TEXT NOT NULL,
  state INTEGER NOT NULL DEFAULT 0,   -- 0=待蒸馏 / 1=已蒸馏 / 2=蒸馏中(已被某个进程认领)
  ts TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);

CREATE INDEX IF NOT EXISTS idx_group_messages_state
  ON group_messages(state, chat_id, id);
"""


class Database:
    """线程安全的极简封装:单连接 + 锁,个人助理规模绰绰有余。"""

    # 跨进程等锁的耐心值(毫秒):同一实例的 feishu 与 web 两个进程共用一个库,
    # 启动时两边的后台线程(多维表格对账、会话恢复、夜间固化)会撞在一起。
    # sqlite3 默认只等 5 秒就抛 "database is locked",实测启动对账就是这么挂的。
    BUSY_TIMEOUT_MS = int(os.getenv("DB_BUSY_TIMEOUT_MS", "30000"))

    def __init__(self, path: Path = DB_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(f"PRAGMA busy_timeout={self.BUSY_TIMEOUT_MS}")
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()
        self._migrate_memories()

    def _migrate_memories(self):
        """轻量迁移:旧库补新列(SQLite ALTER TABLE ADD COLUMN,幂等)。

        存量回填:访谈/手动录入的条目视为高重要度。
        """
        cols = {r["name"] for r in self.query("PRAGMA table_info(memories)")}
        pending = {
            "importance": "INTEGER NOT NULL DEFAULT 1",
            "strength": "REAL NOT NULL DEFAULT 1.0",
            "memory_type": "TEXT NOT NULL DEFAULT 'semantic'",
            "last_used_ts": "TEXT NOT NULL DEFAULT ''",
            "sol_status": "TEXT NOT NULL DEFAULT ''",
        }
        for col, decl in pending.items():
            if col not in cols:
                self.execute(f"ALTER TABLE memories ADD COLUMN {col} {decl}")
                log.info("memories 表迁移:新增列 %s", col)
        self.execute(
            "UPDATE memories SET importance = 2"
            " WHERE source IN ('interview','manual') AND importance < 2"
        )

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur

    def query(self, sql: str, params: tuple = ()) -> list:
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]
