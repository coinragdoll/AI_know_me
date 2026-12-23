"""入口:
    python main.py cli           # 命令行对话(本地调试)
    python main.py cli --once "你好"
    python main.py web           # 网页版(http://127.0.0.1:8000)
    python main.py feishu        # 飞书机器人(需 .env 凭证)
    python main.py wecom         # 企业微信机器人(需 .env 凭证)
    python main.py sync          # 多维表格全量对账(手动补齐/纠偏)
    python main.py consolidate   # 睡眠固化:合并同类项/蒸馏情景/矛盾裁决/画像重建(手动强制)
    python main.py consolidate --auto  # 用量驱动:最近24小时对话>10次就跑,否则静默累计>10天才跑(建议挂计划任务)
    python main.py backup          # 语音原件+数据库快照增量备份到阿里云 OSS(需 .env 配置 OSS_*)
    python main.py voice-clone     # 从已有语音自动挑样本拼接、注册 CosyVoice 克隆音色(需 OSS_*)
    python main.py voice-clone --dry-run   # 只看样本拼接计划,不实际注册
    python main.py photos          # 相册补跑:给 data/<实例>/images/ 里没写说明的旧图补上
    python main.py photos --limit 10       # 一次只补 10 张

多实例:
    python main.py feishu --instance wife   # 家人实例(数据 data/wife/,人格 profiles/wife/)
    python main.py web --instance wife      # 网页版自动用 8001 端口
    python main.py voice-clone --instance wife   # 给家人实例注册其本人音色
    每个实例读自己的 .env.<instance>(未覆盖项回落公共 .env)。
"""
import argparse
import os


def main():
    parser = argparse.ArgumentParser(description="个人 AI 助理")
    parser.add_argument(
        "channel",
        nargs="?",
        default="cli",
        choices=["cli", "web", "feishu", "wecom", "sync", "consolidate", "backup", "voice-clone", "photos"],
    )
    parser.add_argument("--once", help="单轮问答后退出(仅 cli 通道)")
    parser.add_argument(
        "--auto",
        action="store_true",
        help="consolidate 通道:按使用量自动决策,不满足条件则跳过",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="voice-clone 通道:只展示样本拼接计划,不实际上传 OSS/注册音色",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="photos 通道:一次最多补写几张相册说明(默认 50,可反复跑)",
    )
    parser.add_argument(
        "--instance",
        default=os.getenv("INSTANCE") or "me",
        help="实例名(如 me/wife):决定数据目录、人格与凭证文件,默认 me",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="web 通道端口(me 默认 8000,其他实例默认 8001)",
    )
    args = parser.parse_args()

    # 先固化实例名,再导入任何 assistant.* 模块:
    # config 在导入期按 INSTANCE 加载 .env.<instance> 并推导数据路径。
    os.environ["INSTANCE"] = args.instance
    if args.port is None:
        args.port = 8000 if args.instance == "me" else 8001

    if args.channel == "feishu":
        from assistant.channels.feishu import FeishuChannel

        FeishuChannel().run()
    elif args.channel == "sync":
        import logging

        from assistant.sync.bitable import run_reconcile

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
        )
        run_reconcile()
    elif args.channel == "consolidate":
        import logging

        from assistant.core.consolidation import (
            run_consolidation,
            run_consolidation_auto,
        )

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
        )
        if args.auto:
            print(run_consolidation_auto())
        else:
            print(run_consolidation())
    elif args.channel == "backup":
        import logging

        from assistant.sync.oss_backup import run_backup

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
        )
        print(run_backup())
    elif args.channel == "voice-clone":
        import logging

        from assistant.core.voice_clone import register_voice

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
        )
        result = register_voice(dry_run=args.dry_run)
        if args.dry_run:
            print(
                f"[dry-run] 拼接计划: {len(result.sample_files)} 条,"
                f" 预计 {result.sample_duration_sec:.1f} 秒"
            )
            for f in result.sample_files:
                print(f"  - {f}")
            print("去掉 --dry-run 即可实际注册音色。")
        else:
            print(f"✓ 注册成功: voice_id = {result.voice_id}")
            print(f"  绑定模型   : {result.target_model}")
            print(f"  样本拼接   : {len(result.sample_files)} 条, {result.sample_duration_sec:.1f} 秒")
            print(f"  OSS Key    : {result.oss_key}")
            print(f"  缓存到     : data/{args.instance}/voice_clone.json")
            print("下一步:在 .env 里设置 TTS_ENABLED=true 启用语音回复。")
    elif args.channel == "photos":
        import logging

        from assistant.adapters.llm import LLMAdapter
        from assistant.core.retrieval import MemoryRetriever
        from assistant.storage.db import Database
        from assistant.storage.memory_store import MemoryStore
        from assistant.storage.photos import PhotoAlbum, pending_caption

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
        )
        db = Database()
        album = PhotoAlbum(db, MemoryStore(db), MemoryRetriever(db))
        todo = len(pending_caption(limit=10**6))
        print(f"相册共 {album.count()} 张,其中 {todo} 张还没写说明")
        if not todo:
            print("没有要补的。")
            return
        done = album.backfill(limit=args.limit)
        print(
            f"✓ 本次补写 {done} 张,还剩 {len(pending_caption(limit=10**6))} 张"
            "(可再跑一次继续)"
        )
    elif args.channel == "wecom":
        from assistant.channels.wecom import WeComChannel

        WeComChannel().run()
    elif args.channel == "web":
        from assistant.channels.web import run

        run(port=args.port)
    else:
        from assistant.channels.cli import run

        run(once=args.once)


if __name__ == "__main__":
    main()
