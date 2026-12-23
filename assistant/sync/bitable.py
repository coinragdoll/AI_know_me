"""飞书多维表格云端镜像:灵魂档案单向推送(本地 SQLite 为唯一事实源)。

机制:
- 事件驱动:MemoryStore 每次写入(add/update/delete)后回调,后台线程推送单行;
- 全量对账:启动时与手动 `python main.py sync` 时执行,重建映射、补漏、纠偏;
- 幂等键:「本地ID」字段,record_id 映射存 bitable_sync 表;
- 相册条目(dimension='photo')不镜像:它是图片的本地索引,正文里的文件名
  在云端没有意义,而且「维度」是单选字段,旧 Base 上没有「照片」这个选项;
- 所有网络失败只记日志,绝不阻塞对话主流程。

表未配置时自动创建:
- FEISHU_BITABLE_APP_TOKEN 留空 → 机器人自动新建「灵魂档案」多维表格,
  app_token/table_id 持久化到 data/bitable_sync.json;
- 只配 APP_TOKEN 不配 TABLE_ID → 取该 Base 的第一张表。
"""
import json
import logging
import threading
from datetime import datetime

import lark_oapi as lark
from lark_oapi.api.bitable.v1 import (
    AppTableField,
    AppTableFieldProperty,
    AppTableFieldPropertyOption,
    AppTableRecord,
    BatchCreateAppTableRecordRequest,
    BatchCreateAppTableRecordRequestBody,
    BatchDeleteAppTableRecordRequest,
    BatchDeleteAppTableRecordRequestBody,
    BatchUpdateAppTableRecordRequest,
    BatchUpdateAppTableRecordRequestBody,
    CreateAppRequest,
    CreateAppTableFieldRequest,
    CreateAppTableRecordRequest,
    DeleteAppTableFieldRequest,
    ListAppTableFieldRequest,
    ListAppTableRecordRequest,
    ListAppTableRequest,
    ReqApp,
    UpdateAppTableFieldRequest,
    UpdateAppTableRecordRequest,
)

from assistant.config import FeishuConfig, FeishuSyncConfig
from assistant.storage.db import DATA_DIR, Database
from assistant.storage.memory_store import DIMENSION_NAMES

log = logging.getLogger("bitable_sync")

ARCHIVE_NAME = "灵魂档案"
SYNC_STATE_FILE = DATA_DIR / "bitable_sync.json"
BASE_URL = "https://feishu.cn/base"

# 字段常量
FIELD_CONTENT = "内容"
FIELD_LOCAL_ID = "本地ID"

SOURCE_NAMES = {"daily": "日常沉淀", "interview": "访谈", "manual": "手动"}

# 「记录时间」用多行文本而非日期字段存储:飞书日期字段的 date_formatter
# 枚举最细只到分钟,无法满足"精确到秒"的要求,故直接存 "yyyy-MM-dd HH:mm:ss" 字符串。

# 新建 Base 默认表自带的无用字段,初始化时尽力清理(主字段会被改名为「内容」)

DEFAULT_LEFTOVER_FIELDS = ("单选", "日期", "附件")

# 字段规格:(字段名, 多维表格字段类型, 单选选项)
# 类型:1=多行文本 2=数字 3=单选 5=日期 7=复选框
FIELD_SPECS = [
    (FIELD_LOCAL_ID, 2, None),
    ("维度", 3, list(DIMENSION_NAMES.values())),
    ("来源", 3, list(SOURCE_NAMES.values())),
    # 情绪色彩用多行文本而非单选:取值可能自由,避免写入未知选项报错
    ("情绪色彩", 1, None),
    ("置信度", 2, None),
    ("可传承", 7, None),
    ("状态", 3, ["有效", "已删除"]),
    ("记录时间", 1, None),
]


class BitableSyncer:
    """多维表格同步器。enabled=False 时所有方法均为空操作。"""

    def __init__(self, db: Database | None = None):
        feishu = FeishuConfig()
        sync = FeishuSyncConfig()
        self.db = db or Database()
        self.enabled = sync.enabled and bool(feishu.app_id and feishu.app_secret)
        if not self.enabled:
            return
        self.api = (
            lark.Client.builder()
            .app_id(feishu.app_id)
            .app_secret(feishu.app_secret)
            .build()
        )
        self.app_token = sync.bitable_app_token
        self.table_id = sync.bitable_table_id
        self._setup_done = threading.Event()
        self._setup_lock = threading.Lock()

    # ---------- 事件回调(实时推送) ----------

    def on_change(self, event: str, memory_id: int):
        """MemoryStore 写入回调:转后台线程推送,绝不抛错、绝不阻塞。"""
        if not self.enabled:
            return
        threading.Thread(
            target=self._safe_upsert, args=(memory_id,), daemon=True
        ).start()

    def _safe_upsert(self, memory_id: int):
        try:
            self._ensure_setup()
            self.upsert(memory_id)
        except Exception:  # noqa: BLE001
            log.exception("多维表格同步失败(memory_id=%s),将由对账补齐", memory_id)

    def upsert(self, memory_id: int):
        """按本地ID幂等推送一条档案到云端。"""
        rows = self.db.query("SELECT * FROM memories WHERE id = ?", (memory_id,))
        if not rows:
            return
        row = rows[0]
        if row.get("dimension") == "photo":
            return  # 相册条目不上云(见模块注释)
        record_id = self._mapped_record_id(memory_id)
        if record_id and self._update_record(record_id, row):
            return
        self._create_record(row)

    # ---------- 全量对账(兜底) ----------

    def reconcile(self):
        """全量对账:重建映射、补建缺失、刷新全部字段、清理孤儿记录。"""
        if not self.enabled:
            log.info("多维表格同步未启用,跳过对账")
            return
        self._ensure_setup()
        remote, strays = self._list_all_records()  # {本地ID: record_id}, 脏记录ID列表
        # 相册条目不参与同步;已上过云的会被当成孤儿记录清理掉
        local_rows = self.db.query(
            "SELECT * FROM memories WHERE dimension != 'photo'"
        )
        local_ids = {r["id"] for r in local_rows}

        to_create, to_update = [], []
        for row in local_rows:
            fields = self._record_fields(row)
            record_id = remote.get(row["id"])
            if record_id:
                to_update.append(
                    AppTableRecord.builder()
                    .record_id(record_id)
                    .fields(fields)
                    .build()
                )
            else:
                to_create.append(AppTableRecord.builder().fields(fields).build())

        # 孤儿记录(本地已不存在) + 脏记录(无本地ID的空行/同ID重复行)一并清理
        orphans = [rid for lid, rid in remote.items() if lid not in local_ids]
        orphans.extend(strays)

        # 以云端实况重建本地映射(OR REPLACE 容忍多进程并发对账)
        self.db.execute("DELETE FROM bitable_sync")
        for lid, rid in remote.items():
            if lid in local_ids:
                self.db.execute(
                    "INSERT OR REPLACE INTO bitable_sync(memory_id, record_id) VALUES(?,?)",
                    (lid, rid),
                )

        for i in range(0, len(to_update), 500):
            self._batch_update(to_update[i : i + 500])
        for i in range(0, len(to_create), 500):
            self._batch_create(to_create[i : i + 500])
        for i in range(0, len(orphans), 500):
            self._batch_delete(orphans[i : i + 500])
        log.info(
            "多维表格对账完成:补建 %d 条,刷新 %d 条,清理孤儿/脏记录 %d 条",
            len(to_create),
            len(to_update),
            len(orphans),
        )

    def reconcile_safe(self):
        try:
            self.reconcile()
        except Exception:  # noqa: BLE001
            log.exception("多维表格对账失败")

    # ---------- 初始化:解析/自建表与字段 ----------

    def _ensure_setup(self):
        if self._setup_done.is_set():
            return
        with self._setup_lock:
            if self._setup_done.is_set():
                return
            if not self.app_token:
                state = self._load_state()
                self.app_token = state.get("app_token", "")
                self.table_id = state.get("table_id", "")
            if not self.app_token:
                self._bootstrap()
            elif not self.table_id:
                self.table_id = self._first_table_id()
            self._ensure_fields()
            self._setup_done.set()

    def _bootstrap(self):
        """机器人自动新建多维表格(首次运行)。"""
        req = (
            CreateAppRequest.builder()
            .request_body(
                ReqApp.builder().name(ARCHIVE_NAME).time_zone("Asia/Shanghai").build()
            )
            .build()
        )
        resp = self.api.bitable.v1.app.create(req)
        if not resp.success():
            raise RuntimeError(
                f"自动创建多维表格失败: code={resp.code} msg={resp.msg}"
                " | 请检查应用已开通多维表格权限并已发布版本"
            )
        self.app_token = resp.data.app.app_token
        self.table_id = self._first_table_id()  # 新建 Base 自带一张默认表,直接复用
        self._rename_table()
        self._save_state()
        log.info("已自动创建飞书多维表格:%s/%s", BASE_URL, self.app_token)
        log.info(
            "若该表在飞书里不可见,可自建一张多维表格、把机器人加为协作者,"
            "再把 app_token 配入 FEISHU_BITABLE_APP_TOKEN"
        )

    def _rename_table(self):
        """尽力把默认表名改成「灵魂档案」;失败不影响功能。"""
        try:
            from lark_oapi.api.bitable.v1 import (
                PatchAppTableRequest,
                PatchAppTableRequestBody,
            )

            req = (
                PatchAppTableRequest.builder()
                .app_token(self.app_token)
                .table_id(self.table_id)
                .request_body(PatchAppTableRequestBody.builder().name(ARCHIVE_NAME).build())
                .build()
            )
            self.api.bitable.v1.app_table.patch(req)
        except Exception:  # noqa: BLE001
            log.debug("重命名数据表失败,不影响同步")

    def _first_table_id(self) -> str:
        req = (
            ListAppTableRequest.builder()
            .app_token(self.app_token)
            .page_size(20)
            .build()
        )
        resp = self.api.bitable.v1.app_table.list(req)
        if not resp.success() or not resp.data.items:
            raise RuntimeError(
                f"无法读取多维表格的数据表列表: code={getattr(resp, 'code', '-')} "
                f"msg={getattr(resp, 'msg', '-')} | 请确认机器人已被加为该表协作者"
            )
        return resp.data.items[0].table_id

    def _ensure_fields(self):
        """字段幂等初始化:主字段改名为「内容」,缺失字段按规格创建。"""
        req = (
            ListAppTableFieldRequest.builder()
            .app_token(self.app_token)
            .table_id(self.table_id)
            .page_size(100)
            .build()
        )
        resp = self.api.bitable.v1.app_table_field.list(req)
        if not resp.success():
            raise RuntimeError(
                f"无法读取字段列表: code={resp.code} msg={resp.msg}"
                " | 请检查多维表格权限已发布、机器人已是协作者"
            )
        existing = {f.field_name: f for f in (resp.data.items or [])}

        # 表主字段(新建表自带)复用为「内容」
        primary = next(
            (f for f in existing.values() if getattr(f, "is_primary", False)), None
        )
        if primary and primary.field_name != FIELD_CONTENT:
            if self._rename_field(primary.field_id, FIELD_CONTENT, primary.type):
                existing[FIELD_CONTENT] = existing.pop(primary.field_name)
        if FIELD_CONTENT not in existing:
            self._create_field(FIELD_CONTENT, 1, None)

        for name, ftype, options in FIELD_SPECS:
            if name not in existing:
                self._create_field(name, ftype, options)

        # 迁移:早期版本把「记录时间」建为日期字段(显示只能精确到分钟),
        # 改为多行文本并重建;旧字段删除后记录暂缺该列,下次对账统一回填。
        dt = existing.get("记录时间")
        if dt is not None and dt.type == 5:
            self._delete_field(dt.field_id, "记录时间(日期型,重建为文本)")
            self._create_field("记录时间", 1, None)

        # 清理默认表残留的无用列(单选/日期/附件),失败不影响功能
        for f in list(existing.values()):
            if (
                f.field_name in DEFAULT_LEFTOVER_FIELDS
                and not getattr(f, "is_primary", False)
            ):
                self._delete_field(f.field_id, f.field_name)

    def _rename_field(self, field_id: str, name: str, ftype: int | None = None) -> bool:
        try:
            builder = AppTableField.builder().field_name(name)
            if ftype is not None:
                builder = builder.type(ftype)  # 主字段改名必须同时带 type,否则 API 拒绝
            req = (
                UpdateAppTableFieldRequest.builder()
                .app_token(self.app_token)
                .table_id(self.table_id)
                .field_id(field_id)
                .request_body(builder.build())
                .build()
            )
            resp = self.api.bitable.v1.app_table_field.update(req)
            return resp.success()
        except Exception:  # noqa: BLE001
            return False

    def _create_field(self, name: str, ftype: int, options):
        builder = AppTableField.builder().field_name(name).type(ftype)
        if options:
            builder = builder.property(
                AppTableFieldProperty.builder()
                .options(
                    [
                        AppTableFieldPropertyOption.builder().name(o).build()
                        for o in options
                    ]
                )
                .build()
            )
        req = (
            CreateAppTableFieldRequest.builder()
            .app_token(self.app_token)
            .table_id(self.table_id)
            .request_body(builder.build())
            .build()
        )
        resp = self.api.bitable.v1.app_table_field.create(req)
        if not resp.success():
            log.warning("创建字段「%s」失败: code=%s msg=%s", name, resp.code, resp.msg)

    def _delete_field(self, field_id: str, name: str) -> None:
        try:
            req = (
                DeleteAppTableFieldRequest.builder()
                .app_token(self.app_token)
                .table_id(self.table_id)
                .field_id(field_id)
                .build()
            )
            resp = self.api.bitable.v1.app_table_field.delete(req)
            if resp.success():
                log.info("已清理默认残留字段「%s」", name)
            else:
                log.debug("删除字段「%s」失败: code=%s msg=%s", name, resp.code, resp.msg)
        except Exception:  # noqa: BLE001
            log.debug("删除字段「%s」异常,不影响同步", name)

    # ---------- 记录读写 ----------

    def _record_fields(self, row: dict) -> dict:
        """本地档案行 -> 多维表格记录字段。"""
        fields = {
            FIELD_LOCAL_ID: row["id"],
            FIELD_CONTENT: row["content"],
            "维度": DIMENSION_NAMES.get(row["dimension"], "其他"),
            "来源": SOURCE_NAMES.get(row["source"], row["source"]),
            "置信度": row["confidence"],
            "可传承": bool(row["inheritable"]),
            "状态": "有效" if row["status"] == "active" else "已删除",
        }
        if row["emotion"]:
            fields["情绪色彩"] = row["emotion"]
        # 记录时间精确到秒:直接存 "yyyy-MM-dd HH:mm:ss" 字符串
        if row["ts"]:
            fields["记录时间"] = row["ts"]
        return fields

    @staticmethod
    def _ts_to_millis(ts: str):
        try:
            return int(datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").timestamp() * 1000)
        except (ValueError, TypeError):
            return None

    def _mapped_record_id(self, memory_id: int):
        rows = self.db.query(
            "SELECT record_id FROM bitable_sync WHERE memory_id = ?", (memory_id,)
        )
        return rows[0]["record_id"] if rows else None

    def _update_record(self, record_id: str, row: dict) -> bool:
        req = (
            UpdateAppTableRecordRequest.builder()
            .app_token(self.app_token)
            .table_id(self.table_id)
            .record_id(record_id)
            .request_body(
                AppTableRecord.builder().fields(self._record_fields(row)).build()
            )
            .build()
        )
        resp = self.api.bitable.v1.app_table_record.update(req)
        if not resp.success():
            # 记录可能已被手动删除:丢弃映射,由调用方改走新建
            log.debug(
                "更新云端记录失败(或将改走新建): code=%s msg=%s", resp.code, resp.msg
            )
            self.db.execute(
                "DELETE FROM bitable_sync WHERE memory_id = ?", (row["id"],)
            )
        return resp.success()

    def _create_record(self, row: dict):
        req = (
            CreateAppTableRecordRequest.builder()
            .app_token(self.app_token)
            .table_id(self.table_id)
            .request_body(
                AppTableRecord.builder().fields(self._record_fields(row)).build()
            )
            .build()
        )
        resp = self.api.bitable.v1.app_table_record.create(req)
        if resp.success():
            self.db.execute(
                "INSERT OR REPLACE INTO bitable_sync(memory_id, record_id) VALUES(?,?)",
                (row["id"], resp.data.record.record_id),
            )
        else:
            log.error("新建云端记录失败: code=%s msg=%s", resp.code, resp.msg)

    def _list_all_records(self) -> tuple[dict, list]:
        """拉取云端全部记录,返回 ({本地ID: record_id}, 脏记录ID列表)。

        脏记录:无本地ID的记录(历史竞态遗留的空行)与同一本地ID的重复记录
        (并发对账竞态产物,仅保留首条),交由对账统一删除。
        """
        remote = {}
        strays = []
        page_token = None
        while True:
            builder = (
                ListAppTableRecordRequest.builder()
                .app_token(self.app_token)
                .table_id(self.table_id)
                .page_size(500)
            )
            if page_token:
                builder = builder.page_token(page_token)
            resp = self.api.bitable.v1.app_table_record.list(builder.build())
            if not resp.success():
                raise RuntimeError(
                    f"无法读取云端记录: code={resp.code} msg={resp.msg}"
                )
            for rec in resp.data.items or []:
                local_id = (rec.fields or {}).get(FIELD_LOCAL_ID)
                if local_id is None:
                    strays.append(rec.record_id)
                    continue
                lid = int(local_id)
                if lid in remote:
                    strays.append(rec.record_id)
                else:
                    remote[lid] = rec.record_id
            if not resp.data.has_more:
                break
            page_token = resp.data.page_token
        return remote, strays

    def _batch_update(self, records: list):
        req = (
            BatchUpdateAppTableRecordRequest.builder()
            .app_token(self.app_token)
            .table_id(self.table_id)
            .request_body(
                BatchUpdateAppTableRecordRequestBody.builder()
                .records(records)
                .build()
            )
            .build()
        )
        resp = self.api.bitable.v1.app_table_record.batch_update(req)
        if not resp.success():
            log.error("批量更新云端记录失败: code=%s msg=%s", resp.code, resp.msg)

    def _batch_create(self, records: list):
        req = (
            BatchCreateAppTableRecordRequest.builder()
            .app_token(self.app_token)
            .table_id(self.table_id)
            .request_body(
                BatchCreateAppTableRecordRequestBody.builder()
                .records(records)
                .build()
            )
            .build()
        )
        resp = self.api.bitable.v1.app_table_record.batch_create(req)
        if not resp.success():
            log.error("批量新建云端记录失败: code=%s msg=%s", resp.code, resp.msg)
            return
        for rec in resp.data.records or []:
            local_id = (rec.fields or {}).get(FIELD_LOCAL_ID)
            if local_id is not None:
                self.db.execute(
                    "INSERT OR REPLACE INTO bitable_sync(memory_id, record_id)"
                    " VALUES(?,?)",
                    (int(local_id), rec.record_id),
                )

    def _batch_delete(self, record_ids: list):
        req = (
            BatchDeleteAppTableRecordRequest.builder()
            .app_token(self.app_token)
            .table_id(self.table_id)
            .request_body(
                BatchDeleteAppTableRecordRequestBody.builder()
                .records(record_ids)
                .build()
            )
            .build()
        )
        resp = self.api.bitable.v1.app_table_record.batch_delete(req)
        if not resp.success():
            log.error("批量清理孤儿记录失败: code=%s msg=%s", resp.code, resp.msg)

    # ---------- 自建表状态持久化 ----------

    @staticmethod
    def _load_state() -> dict:
        try:
            return json.loads(SYNC_STATE_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _save_state(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        SYNC_STATE_FILE.write_text(
            json.dumps(
                {"app_token": self.app_token, "table_id": self.table_id},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


def run_reconcile():
    """手动对账入口(python main.py sync)。"""
    syncer = BitableSyncer()
    if not syncer.enabled:
        print("多维表格同步未启用:请在 .env 中设置 FEISHU_SYNC_ENABLED=true")
        return
    syncer.reconcile()
    print("对账完成。")

