"""核心画像(F3.2):基于全部档案生成"我是谁"的浓缩画像。

机制:
- 手动触发("更新画像"命令),每月最多一次(避免成本失控);
- LLM 基于全部 active 档案生成第三人称画像(<500字),版本化存储;
- 始终注入 system prompt,作为"关于我的最浓缩知识"。
"""
import logging
from datetime import datetime

from assistant.adapters.llm import LLMAdapter
from assistant.storage.db import Database
from assistant.storage.memory_store import DIMENSION_NAMES, NOT_PHOTO

log = logging.getLogger("profile")

PROFILE_PROMPT = """你正在为一位用户生成"核心画像"——一份浓缩的、关于这个人的摘要。

下面是用户的全部档案条目(来自日常对话和深度访谈)。请基于这些信息,用第三人称写成一份画像,要求:
1. 不超过 500 字,精炼、具体,不空泛;
2. 覆盖:基本信息(姓名/家人/职业)、核心价值观、当前阶段目标、性格特征、说话风格;
3. 保留具体细节(人名、地名、原话风味),不要变成简历;
4. 如果档案中有矛盾之处(如"喜欢安静"又"喜欢热闹"),如实记录,不要抹平;
5. 只输出画像正文,不要任何标题或说明文字。

档案条目:
{memories}"""


def generate_profile(llm: LLMAdapter, db: Database) -> str:
    """生成最新画像,返回画像文本。"""
    memories = db.query(
        "SELECT content, dimension, source FROM memories WHERE status='active'"
        # 相册条目是"去哪里找图"的索引,不是关于主人的记忆,不进画像
        f"{NOT_PHOTO} ORDER BY id"
    )
    if not memories:
        return ""

    memory_text = "\n".join(
        f"- [{DIMENSION_NAMES.get(m['dimension'], m['dimension'])}] {m['content']}"
        for m in memories
    )

    try:
        raw = llm.chat(
            [
                {"role": "system", "content": "你是人物画像师,输出简洁有力的第三人称画像。"},
                {"role": "user", "content": PROFILE_PROMPT.format(memories=memory_text)},
            ]
        )
    except Exception:
        log.exception("画像生成调用失败")
        return ""

    profile = raw.strip()
    if not profile:
        return ""

    # 版本化存储
    version = datetime.now().strftime("%Y-%m")
    db.execute(
        "INSERT INTO core_profile(version, content) VALUES(?,?)",
        (version, profile),
    )
    log.info("核心画像已更新:版本 %s, %d 字", version, len(profile))
    return profile


def latest_profile(db: Database) -> str:
    """获取最新版本画像,没有则返回空字符串。"""
    rows = db.query(
        "SELECT content FROM core_profile ORDER BY id DESC LIMIT 1"
    )
    return rows[0]["content"] if rows else ""


def profile_history(db: Database) -> list:
    """画像版本历史,新→旧。"""
    return db.query(
        "SELECT version, content, ts FROM core_profile ORDER BY id DESC"
    )