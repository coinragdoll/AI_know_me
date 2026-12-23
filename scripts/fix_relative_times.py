"""一次性修复脚本:把存量记忆里的相对时间("昨天/今天早上"等)换算成绝对日期。

背景:早期被动采集未把对话时间传给提取模型,导致部分记忆正文保留了
相对时间表述,日后注入时模型会把它当成"当下"发生的事。
本脚本按每条记忆的记录时间(ts)为基准,用 LLM 改写正文。

用法(在项目根目录执行):
    .venv\\Scripts\\python.exe scripts\\fix_relative_times.py me
    .venv\\Scripts\\python.exe scripts\\fix_relative_times.py wife
    加 --dry-run 只预览不落库。
"""
import argparse
import os
import re
import sys
from pathlib import Path

# 从 scripts/ 执行时项目根不在 sys.path,先补上
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

parser = argparse.ArgumentParser(description="修复存量记忆中的相对时间表述")
parser.add_argument("instance", nargs="?", default=os.getenv("INSTANCE") or "me")
parser.add_argument("--dry-run", action="store_true", help="只预览,不写库")
args = parser.parse_args()

# 先固化实例名,再导入 assistant.*:config 在导入期按 INSTANCE 加载数据路径
os.environ["INSTANCE"] = args.instance

sys.stdout.reconfigure(encoding="utf-8")

from assistant.adapters.llm import LLMAdapter  # noqa: E402
from assistant.storage.db import Database  # noqa: E402

# 可回溯到具体日期的相对时间词("最近"这类无法锚定的不处理)
RELATIVE_RE = re.compile(
    r"昨天|昨日|前天|今天|今早|今儿|今晚|明天|明早|后天|昨天|上周|上礼拜|这周|本周|下周"
)

REWRITE_PROMPT = """你正在修复个人档案里的一条记忆,它写于过去,正文中的相对时间容易引起误读。
这条记忆的记录时间是:{ts}(正文里的"昨天/今天早上"等以此为准)。
正文:{content}

请把其中指向具体日期的相对时间换算成绝对日期(如"昨天"→记录时间的前一天),
其余文字保持原样、原意不变。如果没有需要换算的相对时间,原样输出。
只输出处理后的正文,不要任何解释或前后缀。"""


def main():
    db = Database()
    llm = LLMAdapter()
    rows = db.query(
        "SELECT id, content, ts FROM memories WHERE status = 'active'"
    )
    targets = [r for r in rows if RELATIVE_RE.search(r["content"] or "")]
    print(f"实例 {args.instance}:active 记忆 {len(rows)} 条,命中相对时间 {len(targets)} 条")

    changed = 0
    for r in targets:
        try:
            new_content = llm.chat(
                [
                    {"role": "system", "content": "你是档案校对器,只输出处理后的正文。"},
                    {
                        "role": "user",
                        "content": REWRITE_PROMPT.format(ts=r["ts"], content=r["content"]),
                    },
                ]
            ).strip()
        except Exception as e:  # noqa: BLE001
            print(f"  [跳过] id={r['id']} LLM 调用失败:{e}")
            continue
        # 防御:模型输出异常(过短/复述了指令)时不动原文
        if not new_content or len(new_content) < len(r["content"]) * 0.5:
            print(f"  [跳过] id={r['id']} 输出异常,保持原文")
            continue
        if new_content == r["content"].strip():
            print(f"  [无变化] id={r['id']}")
            continue
        changed += 1
        print(f"  [改写] id={r['id']}(记录于 {r['ts']})")
        print(f"    旧:{r['content'][:80]}")
        print(f"    新:{new_content[:80]}")
        if not args.dry_run:
            db.execute(
                "UPDATE memories SET content = ? WHERE id = ?",
                (new_content, r["id"]),
            )

    print(f"\n完成:改写 {changed} 条{'(dry-run,未落库)' if args.dry_run else ''}")


if __name__ == "__main__":
    main()
