# -*- coding: utf-8 -*-
"""阿里云 OSS 异地备份:语音原件 + 图片原件 + 视频原件 + 数据库快照,增量上传。

策略:
- 语音原件(.amr/.wav 等)、图片原件(data/images/)与视频原件(data/videos/)
  都是不可再生的一手材料,永久保留;按大小+修改时间判断是否已上传过,
  未变化则跳过(增量);
- voice_log.json / image_log.json / video_log.json 与 assistant.db 每次覆盖上传
  (db 用 SQLite backup API 在线快照,避免与运行中的服务抢文件);
- 每次备份生成带 sha256 的清单 JSON 一并上传,将来恢复时可逐文件校验;
- 上传状态记录在 data/<instance>/backup_state.json。

用法:
    python main.py backup                # 手动跑一次
    计划任务「知我-OSS备份」每天 06:30 自动执行

.env 需配置:
    OSS_ENDPOINT=https://oss-cn-xxx.aliyuncs.com
    OSS_BUCKET=你的桶名
    OSS_ACCESS_KEY_ID / OSS_ACCESS_KEY_SECRET(建议 RAM 子账号,只授权该桶)
"""
import hashlib
import json
import logging
import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path

from assistant.storage.db import DATA_DIR

log = logging.getLogger("oss_backup")

BUCKET = os.getenv("OSS_BUCKET", "")
ENDPOINT = os.getenv("OSS_ENDPOINT", "")
STATE_FILE = DATA_DIR / "backup_state.json"
MANIFEST_FILE = DATA_DIR / "backup_manifest.json"
PREFIX = f"ai-life/{os.getenv('INSTANCE', 'me')}/"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {"uploaded": {}}


def _save_state(state: dict) -> None:
    STATE_FILE.write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _db_snapshot() -> Path:
    """用 SQLite backup API 生成一致快照,服务运行中也可安全执行。"""
    src = DATA_DIR / "assistant.db"
    dst = DATA_DIR / "assistant_backup.db"
    if not src.exists():
        return dst if dst.exists() else None
    s = sqlite3.connect(str(src))
    try:
        d = sqlite3.connect(str(dst))
        try:
            s.backup(d)
        finally:
            d.close()
    finally:
        s.close()
    return dst


def run_backup() -> str:
    if not (BUCKET and ENDPOINT and os.getenv("OSS_ACCESS_KEY_ID")):
        return "OSS 备份未配置:请在 .env 设置 OSS_ENDPOINT / OSS_BUCKET / OSS_ACCESS_KEY_ID / OSS_ACCESS_KEY_SECRET"
    try:
        import oss2
    except ImportError:
        return "oss2 未安装:pip install oss2"

    bucket = oss2.Bucket(
        oss2.Auth(os.getenv("OSS_ACCESS_KEY_ID"), os.getenv("OSS_ACCESS_KEY_SECRET")),
        ENDPOINT,
        BUCKET,
    )
    state = _load_state()
    uploaded = state.setdefault("uploaded", {})
    manifest = []
    stats = {"new": 0, "skip": 0, "overwrite": 0}

    voice_dir = DATA_DIR / "voice"
    image_dir = DATA_DIR / "images"
    video_dir = DATA_DIR / "videos"
    # 语音、图片与视频原件都是不可再生的一手材料,一起增量上传
    # (视频收到时已经为了换签名 URL 传过一次,同 key 重传是幂等覆盖)
    for sub, media_dir in (
        ("voice", voice_dir),
        ("images", image_dir),
        ("videos", video_dir),
    ):
        files = sorted(media_dir.glob("*")) if media_dir.exists() else []
        for p in files:
            if not p.is_file():
                continue
            st = p.stat()
            key = f"{PREFIX}{sub}/{p.name}"
            # 语音沿用纯文件名做状态键,兼容已有的 backup_state.json(免全量重传)
            state_key = p.name if sub == "voice" else f"{sub}/{p.name}"
            rec = uploaded.get(state_key)
            if rec and rec.get("size") == st.st_size and rec.get("mtime") == int(st.st_mtime):
                stats["skip"] += 1
                manifest.append({"file": key, "sha256": rec["sha256"], "size": st.st_size})
                continue
            digest = _sha256(p)
            bucket.put_object_from_file(key, str(p))
            uploaded[state_key] = {
                "size": st.st_size,
                "mtime": int(st.st_mtime),
                "sha256": digest,
                "uploaded_ts": datetime.now().isoformat(timespec="seconds"),
            }
            stats["new"] += 1
            manifest.append({"file": key, "sha256": digest, "size": st.st_size})

    # 索引与 db 快照:体积小,每次覆盖上传保证最新
    for path, key in [
        (voice_dir / "voice_log.json", f"{PREFIX}voice/voice_log.json"),
        (image_dir / "image_log.json", f"{PREFIX}images/image_log.json"),
        (video_dir / "video_log.json", f"{PREFIX}videos/video_log.json"),
        (_db_snapshot(), f"{PREFIX}db/assistant.db"),
    ]:
        if not path or not path.exists():
            continue
        digest = _sha256(path)
        bucket.put_object_from_file(key, str(path))
        stats["overwrite"] += 1
        manifest.append({"file": key, "sha256": digest, "size": path.stat().st_size})

    MANIFEST_FILE.write_text(
        json.dumps(
            {
                "instance": os.getenv("INSTANCE", "me"),
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "files": manifest,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    bucket.put_object_from_file(
        f"{PREFIX}manifests/manifest_{time.strftime('%Y%m%d_%H%M%S')}.json",
        str(MANIFEST_FILE),
    )
    _save_state(state)
    return (
        f"OSS 备份完成:新增 {stats['new']} 个语音/图片/视频文件,跳过 {stats['skip']} 个未变化文件,"
        f"覆盖 {stats['overwrite']} 个索引/快照 → oss://{BUCKET}/{PREFIX}"
    )
