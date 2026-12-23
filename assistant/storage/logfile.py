"""为常驻进程附加文件日志。

计划任务等无控制台环境下,控制台输出不可见,
此处在根 logger 上追加 FileHandler,日志落到项目根的 logs/ 目录。
"""

import logging
from pathlib import Path

from assistant.config import INSTANCE

# 日志按实例隔离,与数据目录一致
LOG_DIR = Path(__file__).resolve().parents[2] / "logs" / INSTANCE


def attach_file_log(channel: str) -> None:
    LOG_DIR.mkdir(exist_ok=True)
    handler = logging.FileHandler(LOG_DIR / f"{channel}.log", encoding="utf-8")
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(name)s] %(levelname)s %(message)s")
    )
    logging.getLogger().addHandler(handler)
