"""相册索引:让存下来的图片可检索、可再发出去。

通道层收到图片后把原件存进 data/<实例>/images/,本模块负责剩下的事:
- 索引:image_log.json 逐张留档(文件名、大小、sha256、发送者、看图方式);
- 描述:用视觉模型给每张图写一段"相册说明"(人物、年代、场景、关键词),
  回填索引,同时作为一条 dimension='photo' 的档案入库——图片因此直接复用
  现成的 embedding 语义检索,不必另建一套向量索引;
- 取用:把文件名安全地解析回原件路径(只认 images/ 目录内的白名单后缀),
  供通道上传发出。

photo 维度的档案是"相册目录页",不是关于主人的记忆本身:不进对话注入、
不参与夜间固化与云端镜像,只在 search_photos 工具里被检索到。
"""
import json
import logging
import re
import threading
from datetime import datetime
from pathlib import Path

from assistant.adapters.vision import MAX_IMAGE_BYTES, find_ffmpeg, shrink_image
from assistant.config import SEMANTIC_MIN_SCORE, VisionConfig
from assistant.storage.db import DATA_DIR

log = logging.getLogger("photos")

IMAGE_DIR = DATA_DIR / "images"
IMAGE_LOG = IMAGE_DIR / "image_log.json"
# 以「文件」形式发来的图片:后缀在白名单里才按图片看
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".heic", ".heif"}

PHOTO_DIMENSION = "photo"
PHOTO_SOURCE = "photo"
# 一条回复最多附几张图:再多就是刷屏,而且飞书逐张上传会拖长回复
MAX_PHOTOS_PER_REPLY = 3
# 相册检索的候选放大倍数:先多召回一些,再按文件名去重、截断
SEARCH_POOL = 3

_HEAD = "[照片 "
_FILENAME_RE = re.compile(r"^\[照片 ([^|\]]+)")
# 视觉模型判定为隐私时,在说明末尾单独一行写「隐私」
_PRIVATE_MARK = "隐私"

# image_log.json 是整文件读写,同进程内并发写会互相覆盖,统一上锁
_log_lock = threading.Lock()


# ---------- 索引文件 ----------


def ensure_dir() -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)


def load_log() -> list:
    """读取图片索引;文件缺失或损坏都当作空索引(不影响对话)。"""
    ensure_dir()
    if IMAGE_LOG.exists():
        try:
            entries = json.loads(IMAGE_LOG.read_text(encoding="utf-8"))
            return entries if isinstance(entries, list) else []
        except (json.JSONDecodeError, OSError):
            log.exception("图片索引读取失败,按空索引处理: %s", IMAGE_LOG)
            return []
    return []


def _write_log(entries: list) -> None:
    IMAGE_LOG.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def append_entry(
    filename: str,
    size_bytes: int,
    sha256: str,
    description: str = "",
    sender_name: str = "",
    sender_open_id: str = "",
    mode: str = "native",
    timestamp: str = "",
) -> None:
    """图片索引留档:原件 + 发送者 + 看图方式,与语音索引一致。

    mode=native  :原图直接入主模型,当场没有转述文字,description 先留空,
                   由 PhotoAlbum.caption_batch_async 在后台补写;
    mode=describe:主模型不能看图,由视觉模型转述,description 存转述全文;
    mode=skipped :VISION_ENABLED=false,只存盘不看图。
    """
    with _log_lock:
        entries = load_log()
        entries.append(
            {
                "filename": filename,
                "size_bytes": size_bytes,
                "mode": mode,
                "description": description,
                "sha256": sha256,
                "sender_name": sender_name,
                "sender_open_id": sender_open_id,
                "timestamp": timestamp
                or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
        _write_log(entries)


def index_batch(saved: list, descriptions: list, sender: dict, mode: str) -> None:
    """把这一批图片写进索引;descriptions 只在退化转述路径下非空。

    saved 每项为 (文件名, 字节数, sha256)。
    """
    for i, (filename, size, digest) in enumerate(saved):
        append_entry(
            filename=filename,
            size_bytes=size,
            sha256=digest,
            description=descriptions[i] if i < len(descriptions) else "",
            sender_name=(sender or {}).get("name", ""),
            sender_open_id=(sender or {}).get("open_id", ""),
            mode=mode,
        )


def set_caption(filename: str, caption: str) -> bool:
    """把后台生成的相册说明回填进索引。返回是否命中条目。"""
    with _log_lock:
        entries = load_log()
        hit = False
        for e in entries:
            if e.get("filename") == filename:
                e["description"] = caption
                e["captioned"] = True
                hit = True
        if hit:
            _write_log(entries)
        return hit


def entry(filename: str) -> dict | None:
    for e in load_log():
        if e.get("filename") == filename:
            return e
    return None


def resolve(filename: str) -> Path | None:
    """文件名 → images/ 目录内的原件路径;越界、不存在、后缀不符都返回 None。

    模型给出的文件名一律当不可信输入:只取纯文件名,任何带路径分隔符的
    一律拒绝,免得被诱导读到目录外的文件。
    """
    name = (filename or "").strip().replace("\\", "/")
    if not name or "/" in name or name in (".", ".."):
        return None
    if Path(name).suffix.lower() not in IMAGE_EXTS:
        return None
    path = IMAGE_DIR / name
    return path if path.is_file() else None


def pending_caption(limit: int = 50) -> list:
    """索引里还没有说明的条目(补跑相册索引用),按入库先后返回。"""
    out = []
    for e in load_log():
        if (e.get("description") or "").strip():
            continue
        if not resolve(e.get("filename", "")):
            continue  # 原件不在了,补不了
        out.append(e)
        if len(out) >= limit:
            break
    return out


# ---------- 档案正文格式 ----------


def photo_text(
    filename: str, caption: str, sender_name: str = "", timestamp: str = ""
) -> str:
    """相册档案正文:方括号里放可定位的元信息,后面跟画面说明。

    元信息进正文而不只放索引,是为了"某年某月的照片""谁发来的那张"这类
    问法在语义检索和关键词兜底里都能命中。
    """
    meta = [filename]
    if timestamp:
        meta.append(str(timestamp)[:16])
    if sender_name:
        meta.append(f"来自{sender_name}")
    return f"{_HEAD}{'|'.join(meta)}] {caption.strip()}"


def parse_filename(content: str) -> str:
    m = _FILENAME_RE.match((content or "").strip())
    return m.group(1).strip() if m else ""


def parse_caption(content: str) -> str:
    """从档案正文里取出画面说明(去掉方括号元信息)。"""
    text = (content or "").strip()
    idx = text.find("] ")
    return text[idx + 2 :].strip() if text.startswith(_HEAD) and idx > 0 else text


def split_privacy(raw: str) -> tuple:
    """拆出视觉模型的隐私判定:返回 (说明正文, 是否隐私)。

    判定行是末尾单独一行的「隐私」,拆掉后不进说明正文。
    """
    lines = [ln.strip() for ln in (raw or "").splitlines() if ln.strip()]
    private = False
    if lines and lines[-1] == _PRIVATE_MARK:
        private = True
        lines = lines[:-1]
    # 说明里可能带「关键词:」尾行,保留(有利于关键词兜底检索)
    return "\n".join(lines).strip(), private


# ---------- 相册 ----------


class PhotoAlbum:
    """相册:生成说明、语义检索、按名取图。

    db/store/retriever 都由 AssistantCore 传入,复用现成的档案仓储与向量索引;
    视觉模型懒加载,VISION_ENABLED=false 或缺凭证时只是不生成说明,检索仍可用
    (退化到索引里已有的文字)。
    """

    def __init__(self, db, store, retriever=None):
        self.db = db
        self.store = store
        self.retriever = retriever
        self._vision = None
        self._vision_tried = False

    # ---------- 说明生成 ----------

    def _get_vision(self):
        """懒加载视觉适配器;未启用、缺凭证或初始化失败均返回 None。"""
        if self._vision_tried:
            return self._vision
        self._vision_tried = True
        if not VisionConfig().enabled:
            return None
        try:
            from assistant.adapters.vision import VisionAdapter

            self._vision = VisionAdapter()
        except Exception as e:  # noqa: BLE001
            log.warning("相册说明不可用(视觉模型初始化失败): %s", e)
            self._vision = None
        return self._vision

    def caption_one(self, filename: str, size_bytes: int = 0, hint: str = "") -> str:
        """给一张图写相册说明并入库;失败返回空串(索引里说明保持为空,可再补跑)。"""
        path = resolve(filename)
        if path is None:
            log.warning("相册说明跳过:找不到原件 %s", filename)
            return ""
        vision = self._get_vision()
        if vision is None:
            return ""
        if not size_bytes:
            try:
                size_bytes = path.stat().st_size
            except OSError:
                size_bytes = 0
        shrunk: Path | None = None
        try:
            target = path
            if size_bytes > MAX_IMAGE_BYTES:
                shrunk = shrink_image(path, find_ffmpeg())
                if shrunk is None:
                    log.warning("图片过大且无法压缩,跳过说明: %s", filename)
                    return ""
                target = shrunk
            raw = vision.caption(target, hint=hint)
        except Exception:  # noqa: BLE001
            log.exception("生成相册说明失败: %s", filename)
            return ""
        finally:
            if shrunk is not None:
                shrunk.unlink(missing_ok=True)
        caption, private = split_privacy(raw)
        if not caption:
            return ""
        self.adopt(filename, caption, private=private)
        return caption

    def adopt(self, filename: str, caption: str, private: bool = False) -> int | None:
        """把一段现成的画面说明落进索引与档案,返回档案 id。

        退化转述路径已经有视觉模型的描述了,直接拿来当相册说明,不再多调一次模型。
        """
        caption = (caption or "").strip()
        if not caption:
            return None
        set_caption(filename, caption)
        e = entry(filename) or {}
        return self._remember(
            filename,
            caption,
            private=private,
            sender_name=e.get("sender_name", ""),
            timestamp=e.get("timestamp", ""),
        )

    def caption_batch(self, items: list, hint: str = "") -> int:
        """给一批图写说明。items=[(文件名, 字节数)],返回成功张数。"""
        done = 0
        for filename, size in items:
            if self.caption_one(filename, size, hint=hint):
                done += 1
        if done:
            log.info("相册说明已补写 %d/%d 张", done, len(items))
        return done

    def caption_batch_async(self, items: list, hint: str = "") -> None:
        """后台写说明,不拖慢当前这轮回复。"""
        if not items:
            return
        if self._get_vision() is None:
            return
        threading.Thread(
            target=self._caption_batch_safe, args=(list(items), hint), daemon=True
        ).start()

    def _caption_batch_safe(self, items: list, hint: str) -> None:
        try:
            self.caption_batch(items, hint=hint)
        except Exception:  # noqa: BLE001
            log.exception("后台补写相册说明失败")

    def adopt_batch_async(self, items: list) -> None:
        """后台把现成的画面说明收进相册。items=[(文件名, 说明)]。

        退化转述路径已经调过视觉模型了,不必再调一次;但落库与 embedding 是
        网络调用,放后台做,免得拖慢当前这轮回复。
        """
        todo = [(str(f or "").strip(), str(c or "").strip()) for f, c in items]
        todo = [(f, c) for f, c in todo if f and c]
        if not todo:
            return
        threading.Thread(target=self._adopt_batch_safe, args=(todo,), daemon=True).start()

    def _adopt_batch_safe(self, items: list) -> None:
        try:
            done = sum(1 for f, c in items if self.adopt(f, c))
            if done:
                log.info("相册说明已收录 %d/%d 张", done, len(items))
        except Exception:  # noqa: BLE001
            log.exception("后台收录相册说明失败")

    def backfill(self, limit: int = 50) -> int:
        """补跑历史图片:索引里还没有说明的,逐张生成。返回新增条数。"""
        todo = pending_caption(limit=limit)
        if not todo:
            return 0
        log.info("相册索引补跑:%d 张待写说明", len(todo))
        return self.caption_batch(
            [(e["filename"], e.get("size_bytes", 0)) for e in todo]
        )

    # ---------- 档案 ----------

    def _row_of(self, filename: str) -> dict | None:
        rows = self.db.query(
            "SELECT * FROM memories WHERE status='active' AND dimension='photo'"
            " AND content LIKE ? ORDER BY id DESC LIMIT 1",
            (f"{_HEAD}{filename}%",),
        )
        return rows[0] if rows else None

    def _remember(
        self,
        filename: str,
        caption: str,
        private: bool = False,
        sender_name: str = "",
        timestamp: str = "",
    ) -> int | None:
        """写/更新这张图的相册档案,并同步 embedding。

        同一张图重复补写说明时更新原条目,不新增,免得相册里出现重复项。
        """
        content = photo_text(filename, caption, sender_name, timestamp)
        inheritable = 0 if private else 1
        old = self._row_of(filename)
        if old:
            self.store.update(
                old["id"],
                content=content,
                dimension=PHOTO_DIMENSION,
                inheritable=inheritable,
            )
            mid = old["id"]
        else:
            mid = self.store.upsert(
                content,
                dimension=PHOTO_DIMENSION,
                source=PHOTO_SOURCE,
                inheritable=inheritable,
                # 相册条目不常驻注入,重要度给 0;它只靠检索被想起
                importance=0,
                memory_type="semantic",
            )
        if mid and self.retriever is not None:
            try:
                self.retriever.embed_memory(mid, content)
            except Exception:  # noqa: BLE001
                log.exception("相册 embedding 失败(不影响索引): %s", filename)
        if private:
            log.info("相册标记为隐私(不对家人开放): %s", filename)
        return mid

    # ---------- 检索与取用 ----------

    def _rows(self, family: bool) -> list:
        """全部相册档案;family=True 时只留可对家人开放的。"""
        rows = self.db.query(
            "SELECT * FROM memories WHERE status='active' AND dimension='photo'"
            " ORDER BY id DESC"
        )
        if family:
            rows = [r for r in rows if r.get("inheritable", 1)]
        return rows

    def search(self, query: str, limit: int = 5, family: bool = False) -> list:
        """按自然语言找照片,返回 [{filename, timestamp, sender_name, caption, score}]。

        优先走 embedding 语义检索(限定在 photo 子集内,免得被海量常规记忆挤出
        Top-K);向量不可用或一条没中时,退回正文关键词匹配。

        注意:相册条目少,相似度分数拉不开差距(毫不相关的问法也能过
        min_score),所以这里只负责排序召回,"到底相不相关"交给调用方拿着
        caption 自己判断。别试图靠提高阈值解决,那会连真命中一起滤掉。
        """
        query = (query or "").strip()
        rows = self._rows(family)
        if not rows or not query:
            return []
        limit = max(1, min(int(limit or 5), 10))
        pool = limit * SEARCH_POOL
        hits: list = []
        if self.retriever is not None and self.retriever.ready():
            try:
                hits = self.retriever.search_subset(
                    query,
                    {r["id"] for r in rows},
                    top_k=pool,
                    min_score=SEMANTIC_MIN_SCORE,
                )
            except Exception:  # noqa: BLE001
                log.exception("相册语义检索失败,退回关键词匹配")
        if not hits:
            hits = _keyword_hits(query, rows, pool)
        out, seen = [], set()
        for row in hits:
            filename = parse_filename(row.get("content", ""))
            if not filename or filename in seen:
                continue
            if resolve(filename) is None:
                continue  # 原件不在了,发不出去就不推荐
            seen.add(filename)
            e = entry(filename) or {}
            out.append(
                {
                    "filename": filename,
                    "timestamp": e.get("timestamp", ""),
                    "sender_name": e.get("sender_name", ""),
                    "caption": parse_caption(row.get("content", "")),
                    "inheritable": row.get("inheritable", 1),
                    "score": row.get("_score"),
                }
            )
            if len(out) >= limit:
                break
        return out

    def get(self, filename: str, family: bool = False) -> dict | None:
        """按文件名取一张照片的档案;不存在或(分身模式下)不对家人开放时返回 None。"""
        name = (filename or "").strip()
        if resolve(name) is None:
            return None
        row = self._row_of(name)
        if row is None:
            # 有原件但还没写说明:也允许发,只是没有画面描述
            e = entry(name) or {}
            return {
                "filename": name,
                "timestamp": e.get("timestamp", ""),
                "sender_name": e.get("sender_name", ""),
                "caption": (e.get("description") or "").strip(),
                "inheritable": 1,
            }
        if family and not row.get("inheritable", 1):
            return None
        e = entry(name) or {}
        return {
            "filename": name,
            "timestamp": e.get("timestamp", "") or str(row.get("ts", ""))[:16],
            "sender_name": e.get("sender_name", ""),
            "caption": parse_caption(row.get("content", "")),
            "inheritable": row.get("inheritable", 1),
        }

    def count(self) -> int:
        """索引里的图片张数(有原件的)。"""
        return sum(1 for e in load_log() if resolve(e.get("filename", "")))


def _keyword_hits(query: str, rows: list, limit: int) -> list:
    """关键词兜底:二字片段与英数词在正文里出现的次数排序。

    与 find_similar 同一路子的近似匹配,只在向量检索不可用或没命中时兜底。
    """
    kws = {query[i : i + 2] for i in range(len(query) - 1)}
    kws |= {w.lower() for w in re.findall(r"[A-Za-z0-9]+", query)}
    kws = {k for k in kws if len(k) >= 2}
    if not kws:
        return rows[:limit]
    scored = []
    for row in rows:
        content = (row.get("content") or "").lower()
        n = sum(1 for k in kws if k in content)
        if n:
            scored.append((n, row))
    scored.sort(key=lambda x: (-x[0], -x[1].get("id", 0)))
    return [row for _, row in scored[:limit]]
