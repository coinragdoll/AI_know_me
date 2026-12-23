"""通道联系人:记录主人在各通道的身份标识。

用途:跨通道主动触达。例如在网页聊天时,助理可通过已记录的
飞书 open_id,让飞书机器人主动给主人发消息(提醒、转发等)。
"""
from assistant.storage.db import Database


def save_contact(db: Database, channel: str, user_id: str) -> None:
    db.execute(
        "INSERT INTO contacts(channel, user_id) VALUES(?, ?) "
        "ON CONFLICT(channel) DO UPDATE SET user_id=excluded.user_id, "
        "ts=datetime('now','localtime')",
        (channel, user_id),
    )


def get_contact(db: Database, channel: str) -> str | None:
    rows = db.query("SELECT user_id FROM contacts WHERE channel=?", (channel,))
    return rows[0]["user_id"] if rows else None
