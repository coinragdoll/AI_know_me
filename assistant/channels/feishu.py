"""飞书通道:自建应用机器人,长连接(WebSocket)模式。

- 无需公网服务器,程序主动向飞书开放平台发起 WebSocket 连接;
- 依赖官方 SDK(lark-oapi),订阅 im.message.receive_v1 事件;
- 事件要求 3 秒内返回,故生成回复放到独立线程,事件回调立即返回;
- 本通道只做消息搬运,对话逻辑全部委托给 AssistantCore;
- 语音消息:下载原始文件 → ffmpeg 转 WAV → 存 data/voice/ → 记录索引;
- 图片消息:下载原图 → 存 data/images/ → 原图与文字一起送主模型(原生看图),
  并后台补写相册说明,以后问起"我小时候长什么样"能检索到;
- 图片回复:模型调 send_photo 指定相册里的文件名,回复完上传原图逐张发出;
- 视频消息:下载原片 → 存 data/videos/ → 传 OSS 换签名 URL → video_url 送主模型
  (模型不看视频里的声音,音轨另外抽出来走 Paraformer 转写);
- 语音回复:默认按需触发(卡片上的「听语音」按钮 或 回一句「语音」),
  长回复按时长切成多段,分多条语音气泡依次发出(单条过长会被截断);
- 长文字回复同样拆开发:边生成边按 FEISHU_SEGMENT_CHARS 切段,写满一段就发一条
  (见 _reply_streamed 与 assistant.channels.chunking),第一段不必等全文写完。
"""
import io
import json
import contextvars
import hashlib
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

import lark_oapi as lark
from lark_oapi.api.im.v1 import (
    CreateFileRequest,
    CreateFileRequestBody,
    CreateImageRequest,
    CreateImageRequestBody,
    CreateMessageReactionRequest,
    CreateMessageReactionRequestBody,
    CreateMessageRequest,
    CreateMessageRequestBody,
    DeleteMessageReactionRequest,
    Emoji,
    GetMessageResourceRequest,
    ListMessageRequest,
    PatchMessageRequest,
    PatchMessageRequestBody,
    ReplyMessageRequest,
    ReplyMessageRequestBody,
)
from lark_oapi.event.callback.model.p2_card_action_trigger import (
    P2CardActionTrigger,
    P2CardActionTriggerResponse,
)

from assistant.adapters.vision import MAX_IMAGE_BYTES, guess_image_ext, shrink_image
from assistant.channels.chunking import StreamSegmenter
from assistant.channels.stream_card import StreamCardSender
from assistant.config import (
    INSTANCE,
    FEISHU_CARD_STREAMING,
    FeishuConfig,
    LLMConfig,
    TTSConfig,
    VideoConfig,
    VisionConfig,
)
from assistant.core.assistant import AssistantCore
from assistant.storage.contacts import get_contact, save_contact
from assistant.storage.db import DATA_DIR, Database
from assistant.storage.family import find_sibling_instance_by_owner
from assistant.storage.logfile import attach_file_log
from assistant.storage.photos import (
    IMAGE_DIR,
    IMAGE_EXTS,
    ensure_dir as _ensure_image_dir,
    index_batch as _index_images,
)
from assistant.storage.relay import is_relay_notified, mark_relay_notified

log = logging.getLogger("feishu")

VOICE_DIR = DATA_DIR / "voice"
VOICE_LOG = VOICE_DIR / "voice_log.json"

# 图片目录、后缀白名单与索引读写都在 assistant.storage.photos(通道无关)
# 一条消息里最多看几张图(飞书图文混排可能塞很多张,防止一次对话耗时过长)
MAX_IMAGES_PER_MESSAGE = 4

VIDEO_DIR = DATA_DIR / "videos"
VIDEO_LOG = VIDEO_DIR / "video_log.json"
# 以「文件」形式发来的视频:后缀在白名单里才按视频看
VIDEO_EXTS = {
    ".mp4",
    ".mov",
    ".m4v",
    ".avi",
    ".mkv",
    ".flv",
    ".wmv",
    ".webm",
    ".3gp",
}
# 抽帧兜底时最多抽几张(百炼图像列表最少 4 张、qwen3.8 系最多 8000 张)
MAX_VIDEO_FRAMES = 12

# 语音转文字模型(百炼 Paraformer 实时识别,同一 API Key,无需额外配置)
ASR_MODEL = "paraformer-realtime-v2"

# 长回复切分成多条语音时,两条气泡之间的间隔(秒):保证到达顺序不乱
VOICE_SEGMENT_GAP_SEC = 0.6

# 长回复切分成多条卡片时,两条之间的间隔(秒):飞书发消息限频 5 QPS/用户,
# 图片/视频路径是全文攒齐后一口气拆段发的,不隔一下十几段会被丢
SEGMENT_GAP_SEC = 0.4

# 这一轮一个字都没生成时给用户看的说法
REPLY_FAILED_HINT = "抱歉,刚才生成回复时出了点问题,请稍后再试。"
# 生成中途断掉、但前面已经发出去几段时补在末段的说明(发走的收不回来)
GEN_BROKEN_NOTICE = "(刚才生成中断了,上面可能没说完。)"

# 段号(1/4 这种):回填时写进卡片开头,朗读稿里要剔掉,免得念成"四分之四"
_SEGMENT_MARK = re.compile(r"^\*\*\d+(?:/\d+)?\*\*\s*\n+")

# 按需语音(audio_on_demand):卡片按钮的回传标记,口令匹配规则与缓存上限
TTS_BUTTON_ACTION = "tts"
# 整句只说这几个词才算口令,免得「语音转写错了吗」这种正常聊天被当成指令
VOICE_COMMAND = re.compile(
    r"^(?:语音|语音版|要语音|发语音|转语音|读一下|读一遍|读出来|念一下|念一遍|"
    r"念出来|读给我听|念给我听|说给我听|讲给我听|听一下|听听)[\s。.!！~～]*$"
)
# 待朗读文本只缓存在内存:条数封顶防涨,超期条目按飞书卡片交互有效期(30 天)淘汰
VOICE_CACHE_MAX = 200
VOICE_CACHE_TTL_SEC = 30 * 24 * 3600
# 同一条回复的语音防抖:连点按钮、点完又喊口令,只合成一次
VOICE_COOLDOWN_SEC = 15

# 群聊中 @机器人 的消息会带 @_user_N 占位符,回复前剔除
_AT_PLACEHOLDER = re.compile(r"@_user_\d+\s*")

# 群里没 @ 机器人的消息该不该接话:交给 flash 判一句。
# 尺度偏主动——这个群基本只用来问 AI(家人之间聊天走微信/单聊),
# 宁可偶尔插一句,也别让人每次都得先 @ 一下。
GROUP_JUDGE_PROMPT = """你在一个家庭群里当 AI 助理。结合上下文判断最后这条群消息是不是在跟你说话、需要你搭把手。

上下文里标「AI:」的是你自己之前说过的话,标人名的是群友说的。

输出 1(要接话):
- 提问、求助,或让你查、算、写、翻译、总结、出主意
- 在回应你刚才说的话:同意、否决、调侃、道谢、补充、追问
  (「先放一放吧」「你个小机灵鬼」「行,就按你说的办」都算在跟你说话)
- 接着上文继续聊,哪怕没点名
- 明显是在跟 AI 说话,或者只有 AI 答得上来
- 拿不准,但读起来像个问题,或像在跟你搭话

输出 0(不接话):
- 家人之间寒暄、约饭、报备行程、彼此叮嘱,且跟你刚才说的话无关
- 明显在叫群里某个具体的人
- 没头没尾的附和或表情式短句,上下文也看不出是在跟你说话(「哈哈」「收到」)

只输出一个数字,1 或 0,不要解释。"""


def _group_text(text: str, sender: dict) -> str:
    """群聊:前缀发送者名字,让 AI 知道谁在说话。私聊原样返回。"""
    if sender.get("chat_type") != "group":
        return text
    name = sender.get("name") or "群友"
    content = text.strip()
    return f"{name}: {content}" if content else f"{name} 发来一条消息"

# 表情回复:收到消息先贴「思考中」,跑完撤下;失败换成「错误」留个标记。
# emoji_type 取值见飞书开放平台「表情文案说明」。
REACTION_PROCESSING = "THINKING"
REACTION_ERROR = "ERROR"


def _get_ffmpeg() -> str | None:
    """获取 ffmpeg 可执行文件路径,优先使用 imageio-ffmpeg 内置二进制。"""
    try:
        import imageio_ffmpeg  # noqa: F401
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    # 回退到系统 PATH 中的 ffmpeg
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            timeout=5,
        )
        return "ffmpeg"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None


def _ensure_voice_dir() -> None:
    VOICE_DIR.mkdir(parents=True, exist_ok=True)


def _load_voice_log() -> list:
    _ensure_voice_dir()
    if VOICE_LOG.exists():
        try:
            return json.loads(VOICE_LOG.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []
    return []


def _save_voice_log(entries: list) -> None:
    _ensure_voice_dir()
    VOICE_LOG.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _append_voice_entry(
    filename: str,
    original_format: str,
    size_bytes: int,
    converted: bool,
    transcript: str = "",
    sha256: str = "",
    sender_name: str = "",
    sender_open_id: str = "",
) -> None:
    entries = _load_voice_log()
    entries.append(
        {
            "filename": filename,
            "original_format": original_format,
            "size_bytes": size_bytes,
            "converted_to_wav": converted,
            "transcript": transcript,
            "sha256": sha256,
            "sender_name": sender_name,
            "sender_open_id": sender_open_id,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    _save_voice_log(entries)


def _ignore_event(data) -> None:
    """已订阅但无需处理的事件(消息已读、进入单聊等),静默吞掉避免 SDK 报错。"""


def _parse_json(raw: str) -> dict:
    """安全解析消息 content;不是 JSON 对象时返回空 dict。"""
    try:
        data = json.loads(raw or "{}")
    except (json.JSONDecodeError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


# ---------------------------------------------------------------------------
# 消息到达时间
#
# 核心层要靠这个时间算"对方隔了多久"、给历史消息打时间标签、换算记忆里的
# 相对时间。用 contextvars 而不是层层传参:_on_message 到 core.respond 中间隔着
# _spawn、_process_voice/_process_image/_process_video、_respond_images 等五六个
# 函数,而"这条消息什么时候到的"跟 message_id 一样是整条处理链共享的上下文。
# _spawn 开线程时用 copy_context() 手动带过去(threading 不自动传播)。
# ---------------------------------------------------------------------------
_MSG_TIME: contextvars.ContextVar = contextvars.ContextVar(
    "feishu_msg_time", default=None
)


def current_msg_time():
    """取当前处理链上的消息到达时间;取不到返回 None(核心层回落到当下)。"""
    return _MSG_TIME.get()


def _msg_epoch(value) -> datetime | None:
    """飞书 create_time → 本地 datetime。

    SDK 里字段声明是 int,实测可能是数字串,单位是毫秒;超过 1e12 就当毫秒除。
    解析不出来一律返回 None,绝不拿脏数据去污染时间锚定——宁可退化到"取当下",
    也不能给模型一个错的"现在"。
    """
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num <= 0:
        return None
    if num > 1e12:
        num /= 1000.0
    try:
        return datetime.fromtimestamp(num)
    except (OverflowError, OSError, ValueError):
        return None


def _ensure_video_dir() -> None:
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)


def _load_video_log() -> list:
    _ensure_video_dir()
    if VIDEO_LOG.exists():
        try:
            return json.loads(VIDEO_LOG.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []
    return []


# video_log.json 与 image_log.json 一样是整文件读写,同进程内并发写会互相覆盖
# (一次发好几段视频就会撞上),统一上锁
_video_log_lock = threading.Lock()


def _append_video_entry(
    filename: str,
    size_bytes: int,
    duration_sec: float,
    sha256: str,
    mode: str,
    transcript: str = "",
    oss_key: str = "",
    sender_name: str = "",
    sender_open_id: str = "",
) -> None:
    """视频索引留档:原件 + 时长 + 音轨转写 + 看图方式,与语音/图片索引一致。

    mode=native :视频以 video_url 送主模型(靠 OSS 签名 URL);
    mode=frames :OSS 不可用或原生没出结果,抽帧成图片序列送入;
    mode=saved  :只存盘没入模(VIDEO_ENABLED=false、体积超限或处理失败)。
    """
    with _video_log_lock:
        entries = _load_video_log()
        entries.append(
            {
                "filename": filename,
                "size_bytes": size_bytes,
                "duration_sec": round(duration_sec or 0.0, 2),
                "mode": mode,
                "transcript": transcript,
                "oss_key": oss_key,
                "sha256": sha256,
                "sender_name": sender_name,
                "sender_open_id": sender_open_id,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
        _ensure_video_dir()
        VIDEO_LOG.write_text(
            json.dumps(entries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def _compose_image_text(caption: str, descriptions: list) -> str:
    """退化路径用:把视觉模型的转述拼成主模型读得懂的用户输入。

    转述用「(图片内容:…)」标注,与用户随图说的话分开,免得主模型把客观描述
    当成用户的原话;这段文字同时会进对话记录与被动采集。
    """
    parts = []
    if caption.strip():
        parts.append(caption.strip())
    multi = len(descriptions) > 1
    for i, desc in enumerate(descriptions, 1):
        label = f"图片{i}" if multi else "图片"
        parts.append(f"({label}内容:{desc})")
    return "\n".join(parts)


def _compose_video_text(transcript: str, note: str = "") -> str:
    """把音轨转写与提示拼成主模型读得懂的用户输入。

    百炼不理解视频里的声音,转写用「(视频里的声音:…)」标注,免得模型把视频里
    别人说的话当成用户对我说的;这段文字同时会进对话记录与被动采集。
    """
    parts = []
    if transcript and transcript.strip():
        parts.append(f"(视频里的声音:{transcript.strip()})")
    if note:
        parts.append(note)
    return "\n".join(parts)


def _video_duration(path: Path, ffmpeg_exe: str | None) -> float:
    """用 ffmpeg 读视频时长(秒);读不出来返回 0。

    imageio-ffmpeg 只带 ffmpeg 不带 ffprobe,所以解析 `ffmpeg -i` 的 stderr:
    里面那行 `Duration: 00:00:12.04` 就是时长(该命令不带输出参数,退出码非零是正常的)。
    """
    if not ffmpeg_exe:
        return 0.0
    try:
        r = subprocess.run([ffmpeg_exe, "-i", str(path)], capture_output=True, timeout=60)
    except (subprocess.SubprocessError, OSError):
        log.exception("读取视频时长失败: %s", path.name)
        return 0.0
    m = re.search(
        r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)",
        r.stderr.decode(errors="replace"),
    )
    if not m:
        return 0.0
    h, mm, ss = m.groups()
    return int(h) * 3600 + int(mm) * 60 + float(ss)


def _pick_fps(duration: float, cfg: VideoConfig) -> float:
    """按视频时长挑抽帧密度:总帧数压在 target_frames 内,长视频自动抽稀。

    百炼 fps 取值范围 [0.1, 10]、默认 2.0;帧数直接决定 video token
    (实测 12 秒视频 fps=2 → 约 7200 tokens、48 秒),长视频不抽稀又贵又慢。
    """
    if not duration or duration <= 0:
        return round(min(2.0, cfg.max_fps), 2)
    return round(max(0.1, min(cfg.max_fps, cfg.target_frames / duration)), 2)


def _cut_video(src: Path, ffmpeg_exe: str | None, seconds: int) -> Path | None:
    """截取前 seconds 秒并重编码成 720p MP4(丢音轨),输出到临时文件。

    只在视频超过 VIDEO_MAX_SECONDS 时用到:顺手把分辨率与体积压下来,上传更快、
    模型抽帧也更省 token。音轨已经单独转写过,这里可以丢。
    调用方负责删除返回的临时文件;失败返回 None(那就把原片整个传上去)。
    """
    if not ffmpeg_exe:
        return None
    fd, tmp = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    dst = Path(tmp)
    try:
        subprocess.run(
            [
                ffmpeg_exe, "-y",
                "-i", str(src),
                "-t", str(seconds),
                "-vf", "scale=1280:-2",
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "28",
                "-an",
                str(dst),
            ],
            capture_output=True,
            timeout=900,
            check=True,
        )
        if dst.exists() and dst.stat().st_size > 0:
            log.info(
                "视频已截取前 %d 秒: %s (%.1f → %.1f MB)",
                seconds,
                src.name,
                src.stat().st_size / 1048576,
                dst.stat().st_size / 1048576,
            )
            return dst
    except (subprocess.SubprocessError, OSError):
        log.exception("视频截取失败: %s", src.name)
    dst.unlink(missing_ok=True)
    return None


def _fmt_size(size_bytes: int) -> str:
    """给用户看的体积:不到 1MB 说 KB,免得出现「0MB」这种像出了错的说法。"""
    mb = (size_bytes or 0) / 1048576
    if mb >= 1:
        return f"{mb:.1f}MB"
    return f"{max((size_bytes or 0) // 1024, 1)}KB"


def _fmt_duration(seconds: float) -> str:
    """给用户看的时长:「45 秒」「3 分 20 秒」「1 小时 5 分」。

    不能直接写「N 分钟」:VIDEO_MAX_SECONDS 调到 600 以下时
    「只看了前 0 分钟」会让用户以为根本没看。
    """
    s = int(seconds or 0)
    if s < 60:
        return f"{s} 秒"
    if s < 3600:
        return f"{s // 60} 分" + (f" {s % 60} 秒" if s % 60 else "")
    rest = s % 3600 // 60
    return f"{s // 3600} 小时" + (f" {rest} 分" if rest else "")


def _markdown_card(text: str, voice_button: bool = False) -> str:
    """构造含 markdown 元素的交互卡片 JSON(飞书会渲染其中的 Markdown)。

    一律用卡片 JSON 2.0:1.0 的 markdown 组件不渲染表格和标题(# 与竖线原样
    显示),2.0 才渲染(单个组件最多 4 张表格,保险丝见 chunking)。
    「听语音」按钮同样依赖 2.0:按钮点击走 card.action.trigger 回调,而旧版
    卡片的回调只能配公网 webhook,本项目没有公网服务,只有 2.0 结构的回调
    能用长连接接收。
    """
    elements: list[dict] = [{"tag": "markdown", "content": text}]
    if voice_button:
        elements.append(
            {
                "tag": "button",
                "text": {"tag": "plain_text", "content": "🔊 听语音"},
                "type": "default",
                "size": "small",
                "behaviors": [
                    {"type": "callback", "value": {"action": TTS_BUTTON_ACTION}}
                ],
            }
        )
    card = {
        "schema": "2.0",
        "config": {"width_mode": "fill"},
        "body": {"elements": elements},
    }
    return json.dumps(card, ensure_ascii=False)


def _card_markdown(raw: str) -> str:
    """从卡片消息的 content JSON 里抠出 markdown 正文(1.0/2.0 两种结构都认)。

    进程重启后内存缓存没了,按钮回调只能靠这个从飞书回查卡片内容兜底。
    """
    data = _parse_json(raw)
    body = data.get("body") if isinstance(data.get("body"), dict) else {}
    elements = body.get("elements") or data.get("elements") or []
    parts = [
        str(e.get("content") or "")
        for e in elements
        if isinstance(e, dict) and e.get("tag") == "markdown"
    ]
    return _SEGMENT_MARK.sub("", "\n\n".join(p for p in parts if p).strip()).strip()


def _card_toast(kind: str, content: str) -> P2CardActionTriggerResponse:
    """卡片回调的 toast 响应:3 秒内必须回,耗时的 TTS 一律丢后台线程。"""
    return P2CardActionTriggerResponse({"toast": {"type": kind, "content": content}})


class _CardCallbackWsClient(lark.ws.Client):
    """补上 SDK 漏掉的卡片回调分发。

    lark-oapi 1.7.2 的长连接客户端里 `MessageType.CARD` 分支直接 return,
    卡片按钮的 card.action.trigger 帧根本到不了业务代码。这里把帧头的 type
    从 card 改成 event 再交回 SDK 走原路径:分发器按 schema+type 查处理器,
    卡片回调注册的就是 p2.card.action.trigger,回包格式与事件帧一致。
    """

    async def _handle_data_frame(self, frame) -> None:
        for header in frame.headers:
            if header.key == "type" and header.value == "card":
                header.value = "event"
                break
        await super()._handle_data_frame(frame)


class FeishuChannel:
    def __init__(self, core: AssistantCore | None = None):
        cfg = FeishuConfig()
        if not cfg.app_id or not cfg.app_secret:
            raise RuntimeError(
                "缺少飞书凭证:请在 .env 中配置 FEISHU_APP_ID / FEISHU_APP_SECRET"
            )
        self._cfg = cfg
        self.core = core or AssistantCore()
        # 飞书能发图片消息:打开后核心才会给模型 send_photo 工具,
        # 并在本轮文字回复之后把附图逐张发出(见 _flush_photos)
        self.core.supports_image_reply = True
        # API 客户端,用于回复消息和下载文件
        self.api = (
            lark.Client.builder()
            .app_id(cfg.app_id)
            .app_secret(cfg.app_secret)
            .build()
        )
        # 消息去重:长连接超时重推会带重复事件
        self._seen = deque(maxlen=200)
        # ffmpeg 可用性(懒检测)
        self._ffmpeg_checked = False
        self._ffmpeg_path: str | None = None
        # TTS 合成器(懒加载,首次需要语音回复时初始化;失败后本轮不再重试)
        self._synth = None
        self._synth_tried = False
        # 视觉模型(懒加载,首次收到图片时初始化;未配置或失败则只存图不转述)
        self._vision = None
        self._vision_tried = False
        # 表情回复:message_id → 「处理中」表情的 reaction_id,结束时据此撤下。
        # 不同消息各自独立,dict 的 pop/赋值在 GIL 下原子,无需额外加锁。
        self._reactions: dict[str, str] = {}
        # 按需语音:机器人卡片 message_id → (存入时间, 可朗读文本);
        # 会话 open_id → 最近一条回复的 (卡片 message_id, 可朗读文本),供口令触发。
        # 每条消息各起一个线程处理,这几张表的读写统一过 _voice_lock。
        self._voice_lock = threading.Lock()
        self._voice_by_msg: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._voice_by_session: dict[str, tuple[str, str]] = {}
        self._voice_last_at: dict[str, float] = {}

        event_handler = (
            lark.EventDispatcherHandler.builder("", "")
            .register_p2_im_message_receive_v1(self._on_message)
            .register_p2_card_action_trigger(self._on_card_action)
            .register_p2_im_message_message_read_v1(_ignore_event)
            .register_p2_im_chat_access_event_bot_p2p_chat_entered_v1(_ignore_event)
            .build()
        )
        # 卡片按钮的回调帧要靠子类导进分发器(见 _CardCallbackWsClient)
        self.client = _CardCallbackWsClient(
            cfg.app_id,
            cfg.app_secret,
            event_handler=event_handler,
            log_level=lark.LogLevel.INFO,
        )

    def _on_message(self, data: lark.im.v1.P2ImMessageReceiveV1) -> None:
        """事件回调:快速校验后立即转线程处理,确保 3 秒内返回。"""
        try:
            event = data.event
            msg = event.message
            if msg.message_id in self._seen:
                return
            self._seen.append(msg.message_id)
            # 记下这条消息的真实到达时间:语音要先转写、图片要先下载看图,
            # 等走到 core.respond 已经晚了几十秒到几分钟;而核心层要靠这个
            # 时间算"对方隔了多久"、换算记忆里的相对时间。_spawn 会把上下文
            # 拷进处理线程,整条链上都读得到。
            _MSG_TIME.set(_msg_epoch(getattr(msg, "create_time", None)))

            # 群聊 vs 私聊:群聊时用 chat_id 做会话 ID(共享上下文)。
            # 群里被 @ 的消息直接回;没被 @ 的交给 _group_wants_me 判一句
            # 是不是在问 AI(见 _spawn 的 gate)。
            # 前提:应用要开通「获取群组中所有消息」(im:message.group_msg,
            # 敏感权限),否则飞书只推送 @机器人 的那几条,没 @ 的消息根本到不了这里。
            # 注意:sender_open_id 保留发送者本人的 open_id(用于身份簿解析),
            # session_id 在群聊中替换为 chat_id(用于对话历史共享)。
            sender_open_id = event.sender.sender_id.open_id
            chat_type = getattr(msg, "chat_type", "") or ""
            mentioned = bool(getattr(msg, "mentions", None))
            if chat_type == "group":
                if not self._cfg.group_chat_enabled:
                    return
                session_id = getattr(msg, "chat_id", "") or ""
                if not session_id:
                    return
            else:
                session_id = sender_open_id
            union_id = getattr(event.sender.sender_id, "union_id", "") or ""

            # 认人:身份簿按 union_id(跨应用一致)优先、open_id 兜底。
            # 陌生人若正好有待绑定名额(主人刚说过「绑定家人 …」),当场认领。
            role, info = self.core.family.resolve(union_id, sender_open_id)
            if role in ("guest", "stranger") and self.core.family.has_pending():
                member = self.core.family.bind_pending(union_id, sender_open_id)
                if member:
                    role, info = "member", member
                    self._reply(
                        msg.message_id,
                        f"{member['name']},记住你了。以后你来找我,"
                        f"我就以{self.core.family.owner_name()}的身份陪你聊。",
                    )
            sender = {
                "role": role,
                "name": (info or {}).get("name", ""),
                "relation": (info or {}).get("relation", ""),
                "union_id": union_id,
                "open_id": sender_open_id,
                "chat_type": chat_type,
                "chat_id": session_id if chat_type == "group" else "",
                "mentioned": mentioned,
            }

            # 记住主人在飞书的身份(仅主人),供其他通道跨通道推送
            if role == "owner" and sender_open_id:
                try:
                    save_contact(self.core.db, "feishu", sender_open_id)
                except Exception:
                    log.exception("保存飞书联系人失败")

            # 群里没 @ 机器人的消息:拿读得到的文字判一句该不该接话。
            # 私聊、被 @、以及没文字可判的情况 _group_wants_me 一律放行。
            def gate_for(judge_text: str):
                return lambda: self._group_wants_me(
                    judge_text, sender, session_id, msg.message_id
                )

            # 语音消息(audio):下载保存
            if msg.message_type == "audio":
                self._spawn(self._process_voice, msg.message_id, session_id, sender)
                return

            # 视频消息(media,或以「文件」形式发来的视频):下载存盘 → 送主模型
            if msg.message_type == "media" or (
                msg.message_type == "file"
                and Path(
                    str(_parse_json(msg.content).get("file_name") or "")
                ).suffix.lower()
                in VIDEO_EXTS
            ):
                self._spawn(self._process_video, msg.message_id, session_id, sender)
                return

            # 图片(image / 图文混排 post / 图片文件 file):下载存盘 → 原生看图
            if msg.message_type in ("image", "post", "file"):
                caption, images = self._extract_images(
                    msg.message_type, _parse_json(msg.content)
                )
                # image 一律进图片处理线程(事件里 content 缺失时线程内会回查);
                # file 只在后缀确认是图片时才进,否则归为读不了的附件
                if images or msg.message_type == "image":
                    self._spawn(
                        self._process_image,
                        msg.message_id,
                        session_id,
                        sender,
                        images,
                        caption,
                        msg.message_type,
                        gate=gate_for(caption),
                    )
                    return
                if caption:
                    # 纯文字的富文本(没带图):按普通文字消息处理
                    self._record_group_message(sender, msg.message_id, caption)
                    self._spawn(
                        self._process,
                        msg.message_id,
                        session_id,
                        caption,
                        sender,
                        gate=gate_for(caption),
                    )
                    return
                # 群里没人叫机器人时,不为读不了的附件插话
                if chat_type != "group" or mentioned:
                    self._reply(
                        msg.message_id,
                        "这种附件我还读不了。发图片、视频、语音或打字跟我说吧~",
                    )
                return

            # 其他消息(表情包、名片、合并转发等):暂不支持
            if msg.message_type != "text":
                if chat_type != "group" or mentioned:
                    self._reply(
                        msg.message_id,
                        "我现在能读文字、语音、图片和视频,其他的还看不懂,换个方式跟我说吧~",
                    )
                return

            text = _AT_PLACEHOLDER.sub("", json.loads(msg.content).get("text", ""))
            text = text.strip()
            if not text:
                return
            self._record_group_message(sender, msg.message_id, text)
            self._spawn(
                self._process,
                msg.message_id,
                session_id,
                text,
                sender,
                gate=gate_for(text),
            )
        except Exception:
            log.exception("处理飞书消息事件失败")

    # ------------------------------------------------------------------
    # 表情回复:收到消息先贴「思考中」,跑完撤下;失败换成「错误」
    # ------------------------------------------------------------------

    def _spawn(self, target, message_id: str, *args, gate=None) -> None:
        """启动处理线程:先贴「处理中」表情,结束后按成败撤下或换成错误标记。

        target 约定:正常跑完返回 None/True,失败路径显式返回 False;
        抛出异常一律按失败处理。表情接口出错只记日志,绝不拖垮主流程。

        gate 非空 → 贴表情之前先问一句该不该接话,返回假值就整个跳过。
        群里没 @ 机器人的消息走这条路:判定为「不是在问我」时连表情都不留,
        免得家人每聊一句都被机器人点一下。

        「处理中」表情在线程内贴(不放在事件回调里),避免 reaction 接口
        偶发变慢拖累回调的 3 秒返回时限;线程启动是毫秒级,用户几乎无感。
        """

        def run() -> None:
            if gate is not None and not gate():
                return
            self._mark_processing(message_id)
            ok = True
            try:
                if target(message_id, *args) is False:
                    ok = False
            except Exception:
                log.exception("处理线程异常: %s", message_id)
                ok = False
            finally:
                if ok:
                    self._mark_done(message_id)
                else:
                    self._mark_error(message_id)

        # threading.Thread 不自动传播 contextvars,得手动拷一份当前上下文
        # 再在新线程里 run,否则消息到达时间传不到 core.respond。
        ctx = contextvars.copy_context()
        threading.Thread(target=lambda: ctx.run(run), daemon=True).start()

    def _add_reaction(self, message_id: str, emoji_type: str) -> str | None:
        """给消息贴一个表情,返回 reaction_id;失败返回 None(只记日志)。"""
        try:
            request = (
                CreateMessageReactionRequest.builder()
                .message_id(message_id)
                .request_body(
                    CreateMessageReactionRequestBody.builder()
                    .reaction_type(Emoji.builder().emoji_type(emoji_type).build())
                    .build()
                )
                .build()
            )
            response = self.api.im.v1.message_reaction.create(request)
            if response.success() and response.data:
                return response.data.reaction_id
            log.warning(
                "添加表情失败(%s): code=%s msg=%s",
                emoji_type, response.code, response.msg,
            )
        except Exception:
            log.exception("添加表情异常(%s): %s", emoji_type, message_id)
        return None

    def _delete_reaction(self, message_id: str, reaction_id: str) -> None:
        """删掉之前贴的表情;失败只记日志。"""
        try:
            request = (
                DeleteMessageReactionRequest.builder()
                .message_id(message_id)
                .reaction_id(reaction_id)
                .build()
            )
            response = self.api.im.v1.message_reaction.delete(request)
            if not response.success():
                log.warning(
                    "删除表情失败: code=%s msg=%s", response.code, response.msg
                )
        except Exception:
            log.exception("删除表情异常: %s", message_id)

    def _mark_processing(self, message_id: str) -> None:
        """收到消息后立刻贴「处理中」表情,记下 reaction_id 供结束时撤下。"""
        reaction_id = self._add_reaction(message_id, REACTION_PROCESSING)
        if reaction_id:
            self._reactions[message_id] = reaction_id

    def _mark_done(self, message_id: str) -> None:
        """处理成功:撤下「处理中」表情,历史消息不留痕迹。"""
        reaction_id = self._reactions.pop(message_id, None)
        if reaction_id:
            self._delete_reaction(message_id, reaction_id)

    def _mark_error(self, message_id: str) -> None:
        """处理失败:撤下「处理中」,换上「错误」表情留个标记。"""
        reaction_id = self._reactions.pop(message_id, None)
        if reaction_id:
            self._delete_reaction(message_id, reaction_id)
        self._add_reaction(message_id, REACTION_ERROR)

    def _process_voice(self, message_id: str, session_id: str, sender: dict) -> bool:
        """处理语音消息:下载原始文件,转 WAV,记录索引。

        返回 False 表示处理失败,_spawn 据此把「处理中」表情换成「错误」。
        """
        self._prepare_group_context(sender, session_id, message_id)
        try:
            # 解析 file_key
            content = json.loads(
                self._get_message_content(message_id)
            )
            file_key = content.get("file_key", "")
            if not file_key:
                self._reply(message_id, "收到语音但无法提取文件,请重试。")
                return False

            # 下载原始文件
            raw_data, file_name = self._download_resource(message_id, file_key)
            if raw_data is None:
                self._reply(message_id, "语音下载失败,请稍后重试。")
                return False

            # 确定格式
            original_format = Path(file_name).suffix.lstrip(".").lower() or "amr"
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")

            # 保存原始文件
            raw_filename = f"{ts}.{original_format}"
            raw_path = VOICE_DIR / raw_filename
            _ensure_voice_dir()
            raw_path.write_bytes(raw_data)
            log.info("语音已保存: %s (%d bytes)", raw_filename, len(raw_data))

            # 尝试转 WAV
            converted = False
            wav_path = None
            ffmpeg_exe = self._check_ffmpeg()
            if ffmpeg_exe:
                wav_filename = f"{ts}.wav"
                wav_path = VOICE_DIR / wav_filename
                try:
                    subprocess.run(
                        [
                            ffmpeg_exe,
                            "-y",  # 覆盖已有文件
                            "-i", str(raw_path),
                            "-ar", "16000",  # 16kHz 采样率,语音克隆常用
                            "-ac", "1",      # 单声道
                            "-sample_fmt", "s16",
                            str(wav_path),
                        ],
                        capture_output=True,
                        timeout=30,
                        check=True,
                    )
                    converted = True
                    log.info("语音已转 WAV: %s", wav_filename)
                except subprocess.CalledProcessError as e:
                    log.warning(
                        "ffmpeg 转换失败: %s", e.stderr.decode(errors="replace")[:200]
                    )
                    wav_path = None
            else:
                log.info("ffmpeg 不可用,仅保存原始文件")

            # 语音转文字(Paraformer):听懂语音内容,同时为声音克隆积累带文本的语料
            transcript = self._transcribe(
                wav_path if wav_path else raw_path,
                fmt="wav" if wav_path else original_format,
            )
            if transcript:
                log.info("语音转写: %s", transcript)

            # 记录索引(含转写文本与发送者身份:同一实例里主人和家人都可能发语音)
            _append_voice_entry(
                filename=raw_filename,
                original_format=original_format,
                size_bytes=len(raw_data),
                converted=converted,
                transcript=transcript,
                sha256=hashlib.sha256(raw_data).hexdigest(),
                sender_name=(sender or {}).get("name", ""),
                sender_open_id=(sender or {}).get("open_id", ""),
            )

            # 语料已经存下,回不回话另说:群里没 @ 机器人的语音,
            # 拿转写文字判一句是不是在问 AI(转不出来时放行,走「没听清」提示)。
            if transcript:
                self._record_group_message(sender, message_id, transcript)
            if not self._group_wants_me(transcript, sender, session_id, message_id):
                return True

            if transcript:
                # 听懂了:把转写文本当正常对话处理(带发送者身份)
                # 文字里保留转写标注便于核对,语音只朗读主体回复
                text = _group_text(transcript, sender)
                self._reply_streamed(
                    message_id,
                    self.core.respond(
                        session_id,
                        text,
                        sender=sender,
                        msg_time=current_msg_time(),
                    ),
                    prefix=f"(语音转写:{transcript})",
                    session_id=session_id,
                )
            else:
                # 没听懂(转写失败或空语音):只告知已保存
                entries = _load_voice_log()
                total = len(entries)
                self._reply(
                    message_id,
                    f"已保存你的语音 #{total},但没听清内容。能再说一遍或打字吗?",
                )

        except Exception:
            log.exception("处理语音消息失败")
            self._reply(message_id, "处理语音时出了点问题,请稍后重试。")
            return False

    def _transcribe(self, audio_path: Path, fmt: str = "wav") -> str:
        """语音转文字:百炼 Paraformer 实时识别,支持本地文件。失败返回空串。"""
        if not audio_path or not audio_path.exists():
            return ""
        try:
            import dashscope
            from dashscope.audio.asr import Recognition

            dashscope.api_key = os.getenv("DASHSCOPE_API_KEY", "")
            rec = Recognition(
                model=ASR_MODEL,
                format=fmt if fmt in ("wav", "mp3", "opus", "amr", "pcm") else "wav",
                sample_rate=16000,
                callback=None,
            )
            result = rec.call(str(audio_path))
            if result.status_code != 200:
                log.warning(
                    "语音转写失败: status=%s msg=%s",
                    result.status_code,
                    getattr(result, "message", ""),
                )
                return ""
            sentence = result.get_sentence()
            if not sentence:
                return ""
            parts = sentence if isinstance(sentence, list) else [sentence]
            return " ".join(p.get("text", "") for p in parts).strip()
        except Exception:
            log.exception("语音转写异常")
            return ""

    @staticmethod
    def _extract_images(message_type: str, content: dict) -> tuple[str, list]:
        """从消息体里抽出随图文字与图片列表 [(file_key, 资源类型, 文件名)]。

        - image:单图,content = {"image_key": ...},下载时资源类型必为 image;
        - post :图文混排,content = {"title":…, "content": [[{"tag":"text"|"a"|"at"|"img"}…]]};
        - file :文件名带图片后缀时按图片看,下载时资源类型仍是 file。
        """
        if message_type == "image":
            key = content.get("image_key") or content.get("file_key") or ""
            return "", [(key, "image", "")] if key else ("", [])

        if message_type == "post":
            body = content.get("content")
            title = str(content.get("title") or "").strip()
            # 少数场景 post 会多套一层语言包装:{"zh_cn": {"title":…, "content": […]}}
            while isinstance(body, dict) and "content" not in body:
                body = next(iter(body.values()), None)
            if isinstance(body, dict):
                title = title or str(body.get("title") or "").strip()
                body = body.get("content", [])
            texts = []
            if title:
                texts.append(title)
            images = []
            for line in body if isinstance(body, list) else []:
                for el in line if isinstance(line, list) else []:
                    if not isinstance(el, dict):
                        continue
                    tag = el.get("tag")
                    if tag in ("text", "a"):
                        piece = str(el.get("text") or "").strip()
                        if piece:
                            texts.append(piece)
                    elif tag == "at":
                        piece = str(el.get("user_name") or "").strip()
                        if piece:
                            texts.append("@" + piece)
                    elif tag == "img":
                        key = el.get("image_key") or ""
                        if key:
                            images.append((key, "image", ""))
            caption = _AT_PLACEHOLDER.sub("", " ".join(texts)).strip()
            return caption, images

        if message_type == "file":
            file_name = str(content.get("file_name") or "")
            key = content.get("file_key") or ""
            if key and Path(file_name).suffix.lower() in IMAGE_EXTS:
                return "", [(key, "file", file_name)]
            return "", []

        return "", []

    def _process_image(
        self,
        message_id: str,
        session_id: str,
        sender: dict,
        images: list,
        caption: str = "",
        message_type: str = "image",
    ) -> bool:
        """处理图片消息:下载存盘 → 原图与随图文字一起送主模型对话。

        返回 False 表示处理失败,_spawn 据此把「处理中」表情换成「错误」。

        主模型 qwen4-max 原生能看图,所以图片直接入模,不经转述、细节不失真。
        两条退化路径:LLM_VISION=false(主模型换成纯文本模型)或原生调用没出
        结果时,改由视觉模型转述成文字再对话;VISION_ENABLED=false 则只存盘不看图。
        """
        self._prepare_group_context(sender, session_id, message_id)
        try:
            if not images:
                # 事件里没带 content(极少数情况):回查消息详情再抽一次
                caption, images = self._extract_images(
                    message_type, _parse_json(self._get_message_content(message_id))
                )
            if not images:
                self._reply(message_id, "图片没能读到,麻烦再发一次?")
                return False
            ffmpeg_exe = self._check_ffmpeg()
            saved: list = []  # [(文件名, 字节数, sha256)]
            paths: list = []  # 与 saved 一一对应的本地路径
            for idx, (file_key, res_type, file_name) in enumerate(
                images[:MAX_IMAGES_PER_MESSAGE], 1
            ):
                raw, got_name = self._download_resource(message_id, file_key, res_type)
                if raw is None:
                    continue
                ext = (
                    Path(file_name or got_name).suffix.lower()
                    or guess_image_ext(raw)
                )
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{ts}_{idx}{ext}" if len(images) > 1 else f"{ts}{ext}"
                _ensure_image_dir()
                path = IMAGE_DIR / filename
                path.write_bytes(raw)
                log.info("图片已保存: %s (%d bytes)", filename, len(raw))
                saved.append((filename, len(raw), hashlib.sha256(raw).hexdigest()))
                paths.append(path)

            if not saved:
                self._reply(message_id, "图片没能下载下来,麻烦再发一次?")
                return False

            # 看图总开关关着:一手材料照样存盘留档,只是不入模
            if not VisionConfig().enabled:
                _index_images(saved, [], sender, mode="skipped")
                self._reply(
                    message_id,
                    f"图片我收下了(存了 {len(saved)} 张),不过看图功能现在关着。"
                    "你打字跟我说说图里是什么?",
                )
                return

            if LLMConfig().vision:
                # 主路径:原图 + 随图文字一起入模,人格、记忆注入、工具、采集全部照旧
                final = self._respond_images(session_id, caption, sender, paths)
                if final:
                    _index_images(saved, [], sender, mode="native")
                    # 相册说明后台补写:回复先发出去,检索晚几秒就位没关系
                    self.core.album.caption_batch_async(
                        [(name, size) for name, size, _ in saved], hint=caption
                    )
                    self._reply_streamed(
                        message_id, iter([final]), session_id=session_id
                    )
                    return
                log.warning("原生看图没出结果,退回视觉模型转述: %s", message_id)

            self._reply_by_description(
                message_id,
                session_id,
                sender,
                saved,
                paths,
                caption,
                ffmpeg_exe,
            )
        except Exception:
            log.exception("处理图片消息失败")
            self._reply(message_id, "处理图片时出了点问题,请稍后重试。")
            return False

    def _respond_images(
        self, session_id: str, caption: str, sender: dict, paths: list
    ) -> str:
        """原图入模对话;返回空串表示这一轮一个字都没拿到(由调用方决定退化)。

        只在完全没产出时退化:已经流出去半截再重试会变成两条重复回复。
        """
        try:
            return "".join(
                self.core.respond(
                    session_id,
                    _group_text(caption, sender),
                    sender=sender,
                    images=paths,
                    msg_time=current_msg_time(),
                )
            ).strip()
        except Exception:
            log.exception("图片原生入模失败")
            return ""

    def _reply_by_description(
        self,
        message_id: str,
        session_id: str,
        sender: dict,
        saved: list,
        paths: list,
        caption: str,
        ffmpeg_exe: str | None,
    ) -> None:
        """退化路径:视觉模型把图片转述成文字,再当普通用户输入走对话。

        图片索引在这条路径里按 mode=describe 写,转述全文一并存档。
        """
        descriptions = [
            # 随图的话作为提示交给视觉模型,让它优先转述与问题相关的细节
            self._describe_image(path, size, ffmpeg_exe, hint=caption if i == 0 else "")
            for i, (path, (_name, size, _digest)) in enumerate(zip(paths, saved))
        ]
        _index_images(saved, descriptions, sender, mode="describe")
        # 转述已经调过视觉模型了,直接当相册说明收进去,不再多花一次调用
        self.core.album.adopt_batch_async(
            [
                (name, desc)
                for (name, _size, _digest), desc in zip(saved, descriptions)
                if desc
            ]
        )
        seen = [d for d in descriptions if d]
        if not seen:
            self._reply(
                message_id,
                f"图片我收下了(存了 {len(saved)} 张),但没看清内容。"
                "你打字跟我说说图里是什么?",
            )
            return

        # 转述当成用户输入走正常对话:人格、记忆注入、工具、被动采集全部生效
        text = _group_text(_compose_image_text(caption, seen), sender)
        # 文字里附转述摘要(取开头一句)便于核对,看错了当场就能纠正;
        # 语音只朗读主体回复
        preview = next((ln.strip() for ln in seen[0].splitlines() if ln.strip()), "")
        if len(preview) > 120:
            preview = preview[:120] + "…"
        if len(seen) > 1:
            preview += f"(共 {len(seen)} 张)"
        self._reply_streamed(
            message_id,
            self.core.respond(
                session_id, text, sender=sender, msg_time=current_msg_time()
            ),
            prefix=f"(图片我看到的是:{preview})",
            session_id=session_id,
        )

    # ---------- 视频 ----------

    def _process_video(self, message_id: str, session_id: str, sender: dict) -> bool:
        """处理视频消息:下载存盘 → 传 OSS 换签名 URL → video_url 与音轨转写一起送主模型。

        返回 False 表示处理失败,_spawn 据此把「处理中」表情换成「错误」。

        主模型 qwen4-max 原生支持 video_url(公网 URL、2 秒~2 小时、≤2GB),画面直接
        入模不经转述;但百炼明确不理解视频里的声音,所以音轨另外抽出来走 Paraformer
        转写,与视频同一条消息送入,画面和说话内容都不丢。

        退化路径:OSS 没配/上传失败/原生没出结果 → 抽帧成图片序列走 image_url
        (慢得多,实测 129s vs 48s,但不需要公网 URL);
        VIDEO_ENABLED=false 或体积超 VIDEO_MAX_MB → 只存盘留档,如实告知看不了。
        """
        self._prepare_group_context(sender, session_id, message_id)
        cfg = VideoConfig()
        cut: Path | None = None
        frames_dir: Path | None = None
        try:
            content = _parse_json(self._get_message_content(message_id))
            file_key = content.get("file_key") or content.get("image_key") or ""
            if not file_key:
                self._reply(message_id, "收到视频但没能提取文件,麻烦再发一次。")
                return False

            raw, file_name = self._download_resource(message_id, file_key)
            if not raw:
                # media 的资源类型偶尔对不上,换 image 再试一次
                raw, file_name = self._download_resource(message_id, file_key, "image")
            if not raw:
                self._reply(message_id, "视频下载失败,请稍后重试。")
                return False

            ext = Path(file_name or "video.mp4").suffix.lower()
            if ext not in VIDEO_EXTS:
                ext = ".mp4"
            filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}{ext}"
            _ensure_video_dir()
            path = VIDEO_DIR / filename
            path.write_bytes(raw)
            size_bytes = len(raw)
            digest = hashlib.sha256(raw).hexdigest()
            del raw  # 原件已落盘,尽早放掉这块内存
            size_mb = size_bytes / 1048576
            ffmpeg_exe = self._check_ffmpeg()
            duration = _video_duration(path, ffmpeg_exe)
            log.info("视频已保存: %s (%.1f MB, %.1f 秒)", filename, size_mb, duration)

            meta = {
                "filename": filename,
                "size_bytes": size_bytes,
                "duration_sec": duration,
                "sha256": digest,
                "sender_name": (sender or {}).get("name", ""),
                "sender_open_id": (sender or {}).get("open_id", ""),
            }

            # 开关关着或体积超限:一手材料照样存盘留档,只是不入模
            if not cfg.enabled:
                _append_video_entry(**meta, mode="saved")
                self._reply(
                    message_id,
                    f"视频我收下了({_fmt_size(size_bytes)}),不过看视频的功能现在关着。"
                    "你打字跟我说说视频里是什么?",
                )
                return
            if size_mb > cfg.max_mb:
                _append_video_entry(**meta, mode="saved")
                self._reply(
                    message_id,
                    f"视频有点大({_fmt_size(size_bytes)},我这边上限 {cfg.max_mb}MB),没能看。"
                    "原件我存下来了。要不剪短一点再发,或者打字跟我说说里面是什么?",
                )
                return

            # 即时回执:看视频要几十秒起(实测 12 秒视频约 48 秒),不先说一声像是卡死了
            dur_label = f",{_fmt_duration(duration)}" if duration else ""
            self._reply(
                message_id,
                f"视频收到了({_fmt_size(size_bytes)}{dur_label}),正在看,这个要等一会儿…",
            )

            # 音轨转写(模型听不见视频里的声音,这一步补上)
            transcript = ""
            if cfg.transcribe_audio:
                transcript = self._transcribe_video_audio(path, ffmpeg_exe)
                if transcript:
                    log.info("视频音轨转写: %s", transcript[:120])

            # 超长视频只看前一段:顺手压到 720p,上传与抽帧都省
            note = ""
            upload_path = path
            if duration and duration > cfg.max_seconds:
                cut = _cut_video(path, ffmpeg_exe, cfg.max_seconds)
                if cut:
                    upload_path = cut
                    note = (
                        f"(这段视频有 {_fmt_duration(duration)},太长了,"
                        f"我只看了前 {_fmt_duration(cfg.max_seconds)})"
                    )
                    duration = float(cfg.max_seconds)
            text = _group_text(_compose_video_text(transcript, note), sender)

            # 主路径:传 OSS 换签名 URL,视频原生入模
            url, oss_key = self._upload_video(upload_path, filename)
            if url:
                final = self._respond_videos(
                    session_id,
                    text,
                    sender,
                    videos=[
                        {
                            "url": url,
                            "fps": _pick_fps(duration, cfg),
                            "name": filename,
                        }
                    ],
                )
                if final:
                    _append_video_entry(
                        **meta, mode="native", transcript=transcript, oss_key=oss_key
                    )
                    self._reply_streamed(
                        message_id, iter([final]), session_id=session_id
                    )
                    return
                log.warning("视频原生入模没出结果,退回抽帧: %s", message_id)
            else:
                log.warning("视频没能传上 OSS,退回抽帧: %s", message_id)

            # 退化:抽帧成图片序列(不需要公网 URL)
            frames, frames_dir = self._extract_frames(path, ffmpeg_exe, duration)
            if frames:
                final = self._respond_videos(session_id, text, sender, images=frames)
                if final:
                    _append_video_entry(
                        **meta, mode="frames", transcript=transcript, oss_key=oss_key
                    )
                    self._reply_streamed(
                        message_id, iter([final]), session_id=session_id
                    )
                    return

            _append_video_entry(
                **meta, mode="saved", transcript=transcript, oss_key=oss_key
            )
            self._reply(
                message_id,
                "视频我存下来了,但这次没能看懂。你打字跟我说说里面是什么?",
            )
        except Exception:
            log.exception("处理视频消息失败")
            self._reply(message_id, "处理视频时出了点问题,请稍后重试。")
            return False
        finally:
            # 截取件与抽帧目录都是中间产物,用完就删(videos/ 里的原件不动)
            if cut is not None:
                cut.unlink(missing_ok=True)
            if frames_dir is not None:
                shutil.rmtree(frames_dir, ignore_errors=True)

    def _respond_videos(
        self,
        session_id: str,
        text: str,
        sender: dict,
        videos: list | None = None,
        images: list | None = None,
    ) -> str:
        """视频(或兜底帧序列)入模对话;返回空串表示这一轮一个字都没拿到。

        只在完全没产出时退化:已经流出去半截再重试会变成两条重复回复。
        """
        try:
            return "".join(
                self.core.respond(
                    session_id,
                    text,
                    sender=sender,
                    images=images,
                    videos=videos,
                    msg_time=current_msg_time(),
                )
            ).strip()
        except Exception:
            log.exception("视频入模失败")
            return ""

    def _upload_video(self, path: Path, filename: str) -> tuple[str, str]:
        """上传视频到 OSS 换 1 小时签名 URL,返回 (url, oss_key);失败返回 ("", "")。

        video_url 必须是模型能公网 GET 的地址:本地路径不行,base64 上限只有 10MB
        而视频随便就超。key 与每日 OSS 备份用同一套规则(ai-life/<实例>/videos/),
        所以这次上传顺手也把原件送到了异地,备份任务再扫到会幂等覆盖。
        """
        endpoint = os.getenv("OSS_ENDPOINT", "")
        bucket_name = os.getenv("OSS_BUCKET", "")
        ak = os.getenv("OSS_ACCESS_KEY_ID", "")
        sk = os.getenv("OSS_ACCESS_KEY_SECRET", "")
        if not (endpoint and bucket_name and ak and sk):
            log.warning("OSS 未配置,视频换不到公网 URL")
            return "", ""
        try:
            import oss2
        except ImportError:
            log.warning("oss2 未安装,视频换不到公网 URL")
            return "", ""
        key = f"ai-life/{INSTANCE}/videos/{filename}"
        try:
            bucket = oss2.Bucket(oss2.Auth(ak, sk), endpoint, bucket_name)
            bucket.put_object_from_file(key, str(path))
            # slash_safe=True 保留 key 里的斜杠不转义,签名 URL 才能被正确 GET
            url = bucket.sign_url("GET", key, 3600, slash_safe=True)
            log.info(
                "视频已上传 OSS: %s (%.1f MB)", key, path.stat().st_size / 1048576
            )
            return url, key
        except Exception:
            log.exception("视频上传 OSS 失败: %s", key)
            return "", ""

    def _transcribe_video_audio(self, path: Path, ffmpeg_exe: str | None) -> str:
        """抽出视频音轨转 16k 单声道 WAV 再走 Paraformer;没音轨或失败返回空串。

        录屏、静音视频根本没有音轨,ffmpeg 会以「输出文件不含任何流」非零退出——
        这是常态不是故障,所以不用 check=True,统一按退出码 + 文件大小判定,
        免得每收到一段无声视频就往日志里写一条 warning。
        """
        if not ffmpeg_exe:
            return ""
        fd, tmp = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        wav = Path(tmp)
        try:
            r = subprocess.run(
                [
                    ffmpeg_exe, "-y",
                    "-i", str(path),
                    "-vn",
                    "-ar", "16000",
                    "-ac", "1",
                    "-sample_fmt", "s16",
                    str(wav),
                ],
                capture_output=True,
                timeout=300,
            )
            # 44 字节就是个空 WAV 头,和退出码非零一样,都说明这片子没音轨
            if r.returncode != 0 or not wav.exists() or wav.stat().st_size <= 44:
                log.info("视频没有音轨,跳过转写: %s", path.name)
                return ""
            return self._transcribe(wav, fmt="wav")
        except (subprocess.SubprocessError, OSError):
            log.warning("抽取视频音轨失败: %s", path.name)
            return ""
        finally:
            wav.unlink(missing_ok=True)

    def _extract_frames(
        self, path: Path, ffmpeg_exe: str | None, duration: float
    ) -> tuple[list, Path | None]:
        """退化路径:从视频里均匀抽几帧存成 JPG,返回 (帧路径列表, 临时目录)。

        不需要公网 URL,所以 OSS 没配或原生调用失败时能兜住;代价是丢掉帧与帧
        之间的连续动作,而且实测比 video_url 慢得多。百炼图像列表最少要 4 张,
        凑不够就不如不送。临时目录由调用方清理。
        """
        if not ffmpeg_exe:
            return [], None
        count = MAX_VIDEO_FRAMES
        if duration and duration > 0:
            # 短视频没必要抽满:大约 1 秒 1 帧,但至少 4 张(百炼下限)
            count = max(4, min(MAX_VIDEO_FRAMES, int(duration)))
        out_dir = Path(tempfile.mkdtemp(prefix="vframes_"))
        step = (duration / count) if duration and duration > 0 else 1.0
        frames: list = []
        for i in range(count):
            at = min(i * step, max(duration - 0.2, 0.0)) if duration else float(i)
            dst = out_dir / f"frame_{i:02d}.jpg"
            try:
                subprocess.run(
                    [
                        ffmpeg_exe, "-y",
                        "-ss", f"{at:.2f}",
                        "-i", str(path),
                        "-frames:v", "1",
                        "-vf", "scale=1280:-2",
                        "-q:v", "4",
                        str(dst),
                    ],
                    capture_output=True,
                    timeout=120,
                    check=True,
                )
            except (subprocess.SubprocessError, OSError):
                continue
            if dst.exists() and dst.stat().st_size > 0:
                frames.append(dst)
        if len(frames) < 4:
            log.warning("只抽出 %d 帧(少于百炼下限 4 张),放弃抽帧兜底", len(frames))
            return [], out_dir
        log.info("视频已抽 %d 帧(约每 %.1f 秒一帧)", len(frames), step)
        return frames, out_dir

    def _get_vision(self):
        """懒加载视觉适配器:未启用、缺凭证或初始化失败均返回 None。"""
        if self._vision_tried:
            return self._vision
        self._vision_tried = True
        cfg = VisionConfig()
        if not cfg.enabled:
            log.info("图像理解未启用(VISION_ENABLED=false),图片只存盘不转述")
            return None
        try:
            from assistant.adapters.vision import VisionAdapter

            self._vision = VisionAdapter()
            log.info("图像理解已启用: model=%s", cfg.model)
        except Exception as e:
            log.warning("图像理解不可用: %s", e)
            self._vision = None
        return self._vision

    def _describe_image(
        self, path: Path, size: int, ffmpeg_exe: str | None, hint: str = ""
    ) -> str:
        """调视觉模型转述图片;任何失败只记日志返回空串,不影响图片存盘。"""
        vision = self._get_vision()
        if not vision:
            return ""
        shrunk: Path | None = None
        try:
            target = path
            if size > MAX_IMAGE_BYTES:
                shrunk = shrink_image(path, ffmpeg_exe)
                if shrunk is None:
                    log.warning("图片过大且无法压缩,跳过转述: %s", path.name)
                    return ""
                target = shrunk
            return vision.describe(target, hint=hint)
        except Exception:
            log.exception("图片转述失败: %s", path.name)
            return ""
        finally:
            if shrunk is not None:
                shrunk.unlink(missing_ok=True)

    def _get_message_content(self, message_id: str) -> str:
        """获取消息的 content 字段(飞书 SDK 事件里可能不直接包含)。"""
        # 飞书 WebSocket 事件里 message.content 通常是完整 JSON
        # 但如果拿不到,就通过 API 获取
        try:
            from lark_oapi.api.im.v1 import GetMessageRequest

            req = (
                GetMessageRequest.builder()
                .message_id(message_id)
                .build()
            )
            resp = self.api.im.v1.message.get(req)
            if resp.success():
                items = resp.data.items or []
                if items:
                    return items[0].body.content
            return "{}"
        except Exception:
            log.exception("获取消息内容失败")
            return "{}"

    def _download_resource(
        self, message_id: str, file_key: str, res_type: str = "file"
    ) -> tuple[bytes | None, str]:
        """下载飞书消息附件(语音文件/图片),返回 (二进制数据, 文件名)。

        res_type 必须与消息类型对上:图片消息传 image,其他附件传 file。
        """
        try:
            req = (
                GetMessageResourceRequest.builder()
                .message_id(message_id)
                .file_key(file_key)
                .type(res_type)
                .build()
            )
            resp = self.api.im.v1.message_resource.get(req)
            if resp.success():
                # resp.file 可能是 bytes 或 BytesIO,统一转 bytes
                raw = resp.file
                if hasattr(raw, "read"):
                    raw = raw.read()
                return raw, resp.file_name or ""
            log.error(
                "下载消息附件失败: code=%s msg=%s type=%s", resp.code, resp.msg, res_type
            )
            return None, ""
        except Exception:
            log.exception("下载消息附件异常")
            return None, ""

    def _check_ffmpeg(self) -> str | None:
        """懒检测 ffmpeg 路径,返回路径或 None。"""
        if not self._ffmpeg_checked:
            self._ffmpeg_path = _get_ffmpeg()
            self._ffmpeg_checked = True
            if self._ffmpeg_path:
                log.info("ffmpeg 可用: %s, 语音将自动转 WAV", self._ffmpeg_path)
            else:
                log.info("ffmpeg 不可用, 语音将仅保存原始格式")
        return self._ffmpeg_path

    def _reply(self, message_id: str, text: str, voice_button: bool = False) -> str:
        """回复一条卡片消息,返回机器人这条卡片的 message_id(失败返回空串)。

        voice_button=True 时卡片改用 JSON 2.0 并挂上「听语音」回传按钮。
        返回的 message_id 是按需语音的索引键:按钮回调只能拿到卡片自己的
        message_id,靠它才能找回该朗读哪段文本。
        """
        # 用交互卡片的 markdown 元素回复,让 LLM 输出在飞书中渲染 Markdown;
        # 卡片发送失败时回退纯文本,保证消息必达。
        request = (
            ReplyMessageRequest.builder()
            .message_id(message_id)
            .request_body(
                ReplyMessageRequestBody.builder()
                .msg_type("interactive")
                .content(_markdown_card(text, voice_button=voice_button))
                .build()
            )
            .build()
        )
        response = self.api.im.v1.message.reply(request)
        if response.success():
            data = response.data
            return (getattr(data, "message_id", "") or "") if data else ""
        log.warning(
            "卡片回复失败,回退纯文本: code=%s msg=%s", response.code, response.msg
        )
        fallback = (
            ReplyMessageRequest.builder()
            .message_id(message_id)
            .request_body(
                ReplyMessageRequestBody.builder()
                .msg_type("text")
                .content(json.dumps({"text": text}, ensure_ascii=False))
                .build()
            )
            .build()
        )
        fallback_resp = self.api.im.v1.message.reply(fallback)
        if not fallback_resp.success():
            log.error(
                "回复消息失败: code=%s msg=%s", fallback_resp.code, fallback_resp.msg
            )
            return ""
        data = fallback_resp.data
        return (getattr(data, "message_id", "") or "") if data else ""

    # ------------------------------------------------------------------
    # 图片回复(相册里的原图 → 飞书图片消息)
    # ------------------------------------------------------------------

    def _flush_photos(self, message_id: str) -> int:
        """把这一轮 send_photo 攒下的附图逐张发出去,返回成功张数。

        文字回复先发,图片随后逐张上传;哪张传不上去只记日志,不影响
        已经发出去的那条回复。
        """
        pending = self.core.take_pending_images()
        sent = 0
        for idx, path in enumerate(pending, 1):
            if self._send_image(message_id, path):
                sent += 1
            else:
                log.warning("附图 %d/%d 发送失败: %s", idx, len(pending), path.name)
        if sent:
            log.info("附图已发出 %d/%d 张", sent, len(pending))
        return sent

    def _send_image(self, message_id: str, path: Path) -> bool:
        """上传一张图拿到 image_key,再以图片消息回复。

        飞书图片消息只认上传后的 image_key,塞不进本地路径或外链;超过
        体积上限先用入模时同一套 shrink_image 压一遍。
        """
        tmp: Path | None = None
        try:
            data = path.read_bytes()
            if len(data) > MAX_IMAGE_BYTES:
                tmp = shrink_image(path, self._check_ffmpeg())
                if tmp is None:
                    log.warning("图片过大且无法压缩,跳过: %s", path.name)
                    return False
                data = tmp.read_bytes()
            req = (
                CreateImageRequest.builder()
                .request_body(
                    CreateImageRequestBody.builder()
                    .image_type("message")
                    .image(io.BytesIO(data))
                    .build()
                )
                .build()
            )
            resp = self.api.im.v1.image.create(req)
            if not resp.success():
                log.warning("图片上传失败: code=%s msg=%s", resp.code, resp.msg)
                return False
            reply = (
                ReplyMessageRequest.builder()
                .message_id(message_id)
                .request_body(
                    ReplyMessageRequestBody.builder()
                    .msg_type("image")
                    .content(json.dumps({"image_key": resp.data.image_key}))
                    .build()
                )
                .build()
            )
            out = self.api.im.v1.message.reply(reply)
            if not out.success():
                log.warning("图片回复失败: code=%s msg=%s", out.code, out.msg)
                return False
            return True
        except Exception:  # noqa: BLE001
            log.exception("发送图片消息失败: %s", path.name)
            return False
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # 语音回复(CosyVoice 克隆音色 → 飞书语音气泡)
    # ------------------------------------------------------------------

    def _get_synth(self):
        """懒加载 TTS 合成器;未启用、未注册音色或初始化失败均返回 None。"""
        if self._synth_tried:
            return self._synth
        self._synth_tried = True
        cfg = TTSConfig()
        # text_only 才是真不要语音;audio_on_demand 虽然不自动发,
        # 但点按钮/喊口令时还得靠它合成,所以不能在这里短掉
        if not cfg.enabled or cfg.reply_mode == "text_only":
            return None
        try:
            from assistant.adapters.tts import VoiceSynthesizer

            self._synth = VoiceSynthesizer(cache_path=DATA_DIR / "voice_clone.json")
            log.info(
                "语音回复已启用: model=%s voice_id=%s... 单段上限=%ss/最多%s条",
                cfg.model,
                self._synth.voice_id[:24],
                int(cfg.max_segment_sec),
                cfg.max_segments,
            )
        except Exception as e:
            log.warning("语音回复未启用: %s", e)
            self._synth = None
        return self._synth

    def _upload_voice_file(
        self, opus_bytes: bytes, duration_sec: float, seq: int = 1
    ) -> str:
        """上传 opus 音频到飞书 im/v1/files,返回 file_key(失败返回空串)。

        seq 是本段在整条回复里的序号,只用于文件名去重(同一秒内会切出多段)。
        """
        try:
            req = (
                CreateFileRequest.builder()
                .request_body(
                    CreateFileRequestBody.builder()
                    .file_type("opus")
                    .file_name(f"reply_{int(time.time())}_{seq}.opus")
                    # 飞书这个字段要的是毫秒,传秒会让气泡上的时长全错
                    .duration(max(1, int(round(duration_sec * 1000))))
                    .file(io.BytesIO(opus_bytes))
                    .build()
                )
                .build()
            )
            resp = self.api.im.v1.file.create(req)
            if resp.success():
                return resp.data.file_key
            log.error(
                "上传语音失败: code=%s msg=%s", resp.code, resp.msg
            )
            return ""
        except Exception:
            log.exception("上传语音异常")
            return ""

    def _send_voice_bubble(self, message_id: str, file_key: str) -> bool:
        """把已上传的语音发成一条语音气泡。"""
        req = (
            ReplyMessageRequest.builder()
            .message_id(message_id)
            .request_body(
                ReplyMessageRequestBody.builder()
                .msg_type("audio")
                .content(json.dumps({"file_key": file_key}))
                .build()
            )
            .build()
        )
        resp = self.api.im.v1.message.reply(req)
        if not resp.success():
            log.error(
                "发送语音气泡失败: code=%s msg=%s", resp.code, resp.msg
            )
            return False
        return True

    def _reply_voice(self, message_id: str, text: str) -> bool:
        """合成并用语音气泡回复;内容长时按时长切成多条依次发出。

        返回是否至少发出了一条(一条都没发出时,由调用方回退文字)。
        部分段落失败不回头补发全文,避免内容重复。
        任何环节失败都只记录日志,不影响已发的文字。
        """
        synth = self._get_synth()
        if not synth:
            return False
        try:
            segments = synth.synthesize_segments(text)
        except Exception:
            log.exception("TTS 合成失败")
            return False
        if not segments:
            return False
        total = len(segments)
        if total > 1:
            log.info(
                "语音回复切为 %d 条: 共 %.0fs / %d 字",
                total,
                sum(s.duration for s in segments),
                sum(len(s.text) for s in segments),
            )
        sent = 0
        for idx, seg in enumerate(segments, start=1):
            file_key = self._upload_voice_file(seg.opus, seg.duration, seq=idx)
            if not file_key:
                log.error("语音第 %d/%d 段上传失败,剩下的不再发", idx, total)
                break
            if not self._send_voice_bubble(message_id, file_key):
                log.error("语音第 %d/%d 段发送失败,剩下的不再发", idx, total)
                break
            sent += 1
            log.info(
                "语音回复 %d/%d 已发出: %.1fs / %d 字",
                idx, total, seg.duration, len(seg.text),
            )
            if idx < total:
                time.sleep(VOICE_SEGMENT_GAP_SEC)
        return sent > 0

    def _reply_with_voice(
        self,
        message_id: str,
        text: str,
        voice_text: str | None = None,
        session_id: str = "",
    ) -> None:
        """整段一次发:按 TTS_REPLY_MODE 发文字卡片和/或语音气泡。

        对话回复的主路径已经改走 _reply_streamed(长回复拆段发);
        这里只剩纯语音模式在用——它不发文字卡片,拆段没意义。

        voice_text 缺省时与 text 相同;当文字里带了不宜朗读的前缀(如"语音转写:")
        或后缀(如中继知情提示)时,可单独传干净的 voice_text。
        audio_on_demand:只发文字,卡片上挂「听语音」按钮,并把干净的
        voice_text 按卡片 message_id 与会话存起来,等按钮回调或口令来取。
        语音过长时会自动切成多条气泡依次发出。
        """
        cfg = TTSConfig()
        mode = cfg.reply_mode if cfg.enabled else "text_only"
        spoken = (voice_text or text).strip()
        if mode == "audio_on_demand":
            # 音色没注册/TTS 没开时不挂按钮:点了必然失败,不如不给
            button = bool(cfg.on_demand_button and spoken and self._get_synth())
            bot_msg_id = self._reply(message_id, text, voice_button=button)
            if bot_msg_id and spoken:
                self._remember_voice(bot_msg_id, session_id, spoken)
            self._flush_photos(message_id)
            return
        if mode in ("text_only", "audio_and_text"):
            self._reply(message_id, text)
        # 附图紧跟文字之后、语音之前:文字和图对着看,语音当收尾
        self._flush_photos(message_id)
        if mode in ("audio_only", "audio_and_text"):
            ok = self._reply_voice(message_id, voice_text or text)
            # audio_only 模式下如果语音一条都没发出,补发文字保证消息必达
            if not ok and mode == "audio_only":
                log.warning("audio_only 模式语音发送失败,回退文字卡片")
                self._reply(message_id, text)

    # ------------------------------------------------------------------
    # 分段流式回复(长回复拆成多条卡片边生成边发)
    # ------------------------------------------------------------------

    def _reply_streamed(
        self,
        message_id: str,
        pieces: Iterable[str],
        *,
        prefix: str = "",
        suffix: str = "",
        session_id: str = "",
    ) -> tuple[bool, str]:
        """默认走 CardKit 流式卡片(打字机);FEISHU_CARD_STREAMING 关闭或
        CardKit 失败时回落分段发送:每写满 FEISHU_SEGMENT_CHARS 就发一条卡片。

        返回 (这一轮有没有正常产出, 生成的全文);全文不含 prefix/suffix。

        与 _reply_with_voice 的分工:那边等全文攒齐一次发,这边每满一段发一段。
        输出上限放开后(LLM_MAX_TOKENS=0)长回复可能写一两分钟,靠这里把首段
        时延压回十几秒——不必等全文写完才看到东西。(思考时长另由
        LLM_THINKING_BUDGET 掐住,否则模型会一直想不出正文。)

        图片/视频主路径传 iter([全文]) 也能走这里:它们要先看有没有产出才能
        决定要不要退化重试(已经流出去半截再重试会变成两条重复回复),
        所以只能全文攒齐后再拆段发,丢掉首段时延这个好处,但拆段行为一致。

        prefix/suffix 是系统旁白(语音转写标注、图片转述摘要、中继知情提示):
        不进朗读稿、也不参与分段;prefix 拼首段开头,suffix 拼末段末尾。
        「听语音」按钮只挂末段,缓存里存整条正文:挂到前面几段上的话,
        点哪段都只读到那一段,不如一条读全。
        """
        cfg = TTSConfig()
        mode = cfg.reply_mode if cfg.enabled else "text_only"
        if mode == "audio_only":
            # 纯语音不发文字卡片,拆段没有意义:攒齐直接合成(语音自己会切多条)
            try:
                full = "".join(pieces).strip()
            except Exception:
                log.exception("回复生成失败")
                full = ""
            self._reply_with_voice(
                message_id, full or REPLY_FAILED_HINT, session_id=session_id
            )
            return bool(full), full

        sender = (
            StreamCardSender(
                self.api, message_id, lead=prefix.strip(), final_json=_markdown_card
            )
            if FEISHU_CARD_STREAMING
            else None
        )
        seg = StreamSegmenter()
        ids: list[str] = []
        texts: list[str] = []
        chunks: list[str] = []
        lead = prefix.strip()
        broken = False

        def emit(body: str, marker: str = "", voice_button: bool = False) -> None:
            """发一段。lead(系统旁白)跟着首段一起走,发成了才清。"""
            nonlocal lead
            text = body.strip()
            if lead:
                text = f"{lead}\n\n{text}" if text else lead
            if not text.strip():
                return
            if marker:
                text = f"{marker}\n\n{text}"
            if ids:
                time.sleep(SEGMENT_GAP_SEC)
            bot_id = self._reply(message_id, text, voice_button=voice_button)
            if not bot_id:
                # 单段发失败不回头补发:补了就会跟后面已发的段落重复
                log.warning("第 %d 段没发出去,接着发后面的", len(ids) + 1)
                return
            ids.append(bot_id)
            texts.append(text)
            lead = ""

        try:
            for piece in pieces:
                chunks.append(piece)
                if sender:
                    sender.push(piece)
                else:
                    for part in seg.push(piece):
                        emit(part)
        except Exception:
            log.exception("回复生成中断")
            broken = True
        full = "".join(chunks).strip()
        # 音色没注册/TTS 没开时不挂按钮:点了必然失败,不如不给
        want_button = bool(
            mode == "audio_on_demand"
            and cfg.on_demand_button
            and full
            and self._get_synth()
        )
        note = GEN_BROKEN_NOTICE if full else REPLY_FAILED_HINT
        if sender:
            tail = suffix.strip() if suffix else ""
            if broken:
                tail = f"{tail}\n\n{note}" if tail else note
            if not tail.strip() and not sender.ids and not full:
                tail = REPLY_FAILED_HINT
            ids = sender.finish(tail, want_button and not sender.broken)
            total = len(ids)
            tail_sent = bool(ids)
            if sender.broken:
                # CardKit 中途失败:当前卡已按已有内容定稿,余量走老分段路径
                if ids:
                    lead = ""  # lead 已随首卡出去,不重复
                for part in seg.push(sender.remainder()):
                    emit(part)
                tail2 = seg.close()
                total = len(ids) + (1 if tail2.strip() else 0)
                n_before = len(ids)
                emit(
                    tail2,
                    marker=f"**{total}/{total}**" if total > 1 else "",
                    voice_button=want_button,
                )
                tail_sent = len(ids) > n_before
                if total > 1 and tail_sent:
                    self._renumber_segments(ids[:n_before], texts[:n_before], total)
            elif total:
                log.info("流式卡片回复: %d 张卡 / 共 %d 字", total, len(full))
        else:
            tail = seg.close()
            if suffix:
                tail = f"{tail}\n\n{suffix}" if tail else suffix
            if broken:
                tail = f"{tail}\n\n{note}" if tail else note
            if not tail.strip() and not ids:
                # 一个字都没生成:总得给人一个交代,不能默默不说话
                tail = REPLY_FAILED_HINT
            # 总段数按"实际发出的条数"算,不用 seg.count:分段器不知道发送成败,
            # 某段发失败时它照加,拿它当分母就会跳号(两条消息标成 1/3 和 3/3)。
            # 末段发的时候总数已经定了,段号直接标到位;前面几段随后回填
            total = len(ids) + (1 if tail.strip() else 0)
            n_before = len(ids)
            emit(
                tail,
                marker=f"**{total}/{total}**" if total > 1 else "",
                voice_button=want_button,
            )
            tail_sent = len(ids) > n_before
            if total > 1 and tail_sent:
                self._renumber_segments(ids[:n_before], texts[:n_before], total)
        # 按钮在末段那张卡片上,末段没发出去就没得点,别把缓存指到别人头上
        if want_button and tail_sent:
            self._remember_voice(ids[-1], session_id, full)
        # 附图紧跟文字之后、语音之前:文字和图对着看,语音当收尾
        self._flush_photos(message_id)
        if mode == "audio_and_text":
            if not self._reply_voice(message_id, full):
                log.warning("语音没发出去,文字已经分段发过了,不再补发全文")
        if not sender and total > 1:
            log.info(
                "长回复拆成 %d 段发出: 共 %d 字 / 目标每段 %d 字",
                len(ids), len(full), seg.limit,
            )
        return bool(full) and not broken, full

    def _renumber_segments(
        self, ids: list[str], texts: list[str], total: int
    ) -> None:
        """给已经发出去的段回填段号(1/4 这种)。

        发第 1 段时还不知道总共几段(上限放开后尤其如此),所以先原样发,
        等生成结束再逐张改卡片。改不动(卡片被撤回、接口不收这种结构、超过
        可改时限)只记日志就收手:没段号的多条消息照样能读,不值得为它重试。
        末段不在这里:它发的时候总数已定,段号天生就带着。
        """
        for idx, (bot_id, text) in enumerate(zip(ids, texts), start=1):
            body = _SEGMENT_MARK.sub("", text)
            try:
                request = (
                    PatchMessageRequest.builder()
                    .message_id(bot_id)
                    .request_body(
                        PatchMessageRequestBody.builder()
                        .content(_markdown_card(f"**{idx}/{total}**\n\n{body}"))
                        .build()
                    )
                    .build()
                )
                response = self.api.im.v1.message.patch(request)
            except Exception:
                log.exception("段号回填异常(第 %d/%d 段),剩下的不改了", idx, total)
                return
            if not response.success():
                log.info(
                    "段号回填失败(第 %d/%d 段): code=%s msg=%s",
                    idx, total, response.code, response.msg,
                )
                return

    # ------------------------------------------------------------------
    # 按需语音(卡片「听语音」按钮 / 口令「语音」)
    # ------------------------------------------------------------------

    def _remember_voice(self, bot_msg_id: str, session_id: str, text: str) -> None:
        """记住这条回复的可朗读文本:按钮回调按卡片 message_id 取,口令按会话取。"""
        now = time.time()
        with self._voice_lock:
            self._voice_by_msg[bot_msg_id] = (now, text)
            while len(self._voice_by_msg) > VOICE_CACHE_MAX:
                self._voice_by_msg.popitem(last=False)
            if session_id:
                self._voice_by_session[session_id] = (bot_msg_id, text)

    def _voice_text_of(self, bot_msg_id: str) -> str:
        """按卡片 message_id 取可朗读文本;缓存没有(进程重启过)就回查卡片正文。"""
        with self._voice_lock:
            hit = self._voice_by_msg.get(bot_msg_id)
        if hit and time.time() - hit[0] <= VOICE_CACHE_TTL_SEC:
            return hit[1]
        # 兜底:把卡片里的 markdown 正文当朗读稿(会带上转写标注这类前缀,能听清就行)
        return _card_markdown(self._get_message_content(bot_msg_id))

    def _take_voice_slot(self, key: str) -> bool:
        """防抖:同一条回复冷却期内只合成一次,连点按钮不会刷屏。"""
        now = time.time()
        with self._voice_lock:
            if now - self._voice_last_at.get(key, 0.0) < VOICE_COOLDOWN_SEC:
                return False
            self._voice_last_at[key] = now
            if len(self._voice_last_at) > VOICE_CACHE_MAX:
                # 冷却早过的键不会再命中,顺手清掉免得只增不减
                stale = [
                    k
                    for k, ts in self._voice_last_at.items()
                    if now - ts >= VOICE_COOLDOWN_SEC
                ]
                for k in stale:
                    self._voice_last_at.pop(k, None)
            return True

    def _speak(self, message_id: str, text: str, fail_hint: str = "") -> bool:
        """按需模式的统一出口:合成语音,作为 message_id 的回复发出去。"""
        ok = self._reply_voice(message_id, text)
        if not ok:
            log.warning("按需语音没发出去: %s", message_id)
            if fail_hint:
                self._reply(message_id, fail_hint)
        return ok

    def _speak_from_card(self, bot_msg_id: str, text: str) -> bool:
        """按钮点击后的后台线程:语音气泡作为这张卡片的回复发出。"""
        return self._speak(
            bot_msg_id, text, fail_hint="语音没合成出来,稍后再点一次试试。"
        )

    def _on_card_action(
        self, data: P2CardActionTrigger
    ) -> P2CardActionTriggerResponse:
        """卡片按钮回调:飞书要 3 秒内响应,先回 toast,TTS 丢后台线程慢慢跑。

        按钮只带一个 action 标记,不带正文:整段回复塞进 value 会撑大卡片体积,
        要朗读的文本按回调给的 open_message_id 回查(见 _voice_text_of)。
        """
        try:
            event = data.event
            value = (getattr(event.action, "value", None) or {}) if event else {}
            if value.get("action") != TTS_BUTTON_ACTION:
                # 不是我们的按钮(将来卡片里加了别的交互),原样放过
                return P2CardActionTriggerResponse()
            bot_msg_id = getattr(event.context, "open_message_id", "") or ""
            if not bot_msg_id:
                return _card_toast(
                    "error", "没拿到卡片消息 ID,你回我一句「语音」我再读。"
                )
            text = self._voice_text_of(bot_msg_id)
            if not text:
                return _card_toast(
                    "error", "这条的文本我找不回来了,你再跟我说一句吧。"
                )
            if not self._take_voice_slot(bot_msg_id):
                return _card_toast("info", "语音刚发过了,往上翻一条。")
            log.info("卡片按钮触发语音: %s / %d 字", bot_msg_id, len(text))
            # _spawn 会给卡片贴「思考中」表情,合成完自动撤下,长回复不至于干等
            self._spawn(self._speak_from_card, bot_msg_id, text)
            return _card_toast("info", "语音在生成,马上发给你…")
        except Exception:
            log.exception("处理卡片按钮回调失败")
            return P2CardActionTriggerResponse()

    def _handle_voice_command(
        self, message_id: str, session_id: str, text: str
    ) -> bool:
        """口令触发语音:整句只说「语音」「读一下」这类命令时,朗读上一条回复。

        不走大模型、不进对话记录:这是对回复形式的控制指令,不是聊天内容。
        按钮回调没配好的时候(开发者后台没订阅 card.action.trigger),这条路是兜底。
        """
        # 富文本(post)路径的 caption 没在上游 strip 过,这里补一道免得口令带空格失配
        text = text.strip()
        if not VOICE_COMMAND.match(text):
            return False
        if not self._get_synth():
            self._reply(message_id, "语音功能现在没开(没配 TTS 或没注册音色)。")
            return True
        with self._voice_lock:
            last = self._voice_by_session.get(session_id)
        if not last:
            self._reply(
                message_id,
                "我这边没找到能读的上一条回复。你先跟我说句话,我回完你再喊「语音」。",
            )
            return True
        bot_msg_id, target = last
        # 防抖键与按钮共用:点完按钮再喊口令不会重复合成同一段
        if not self._take_voice_slot(bot_msg_id):
            self._reply(message_id, "语音刚发过了,往上翻一条。")
            return True
        log.info("口令触发语音: %s / %d 字", bot_msg_id, len(target))
        # 当前已经在处理线程里,直接合成;失败时给个说法,别让人干等
        self._speak(message_id, target, fail_hint="语音没合成出来,稍后再喊我一次。")
        return True

    # ------------------------------------------------------------------
    # 群聊:先判该不该接话,再把近期发言拉进上下文
    # ------------------------------------------------------------------

    def _group_wants_me(
        self, text: str, sender: dict, session_id: str, message_id: str
    ) -> bool:
        """群里没 @ 机器人的消息:用 flash 判一句是不是在问 AI,不是就不接话。

        私聊、被 @、以及没文字可判的(纯图片/视频)一律放行。
        这一步只能在线程里跑——事件回调有 3 秒时限,LLM 调用超了会被飞书重推。
        判定接口出错按「不接话」处理:这种时候主回复多半也发不出去,
        安静着比在群里刷错误表情好。
        """
        if sender.get("chat_type") != "group" or sender.get("mentioned"):
            return True
        text = (text or "").strip()
        if not text:
            return True
        self._prepare_group_context(sender, session_id, message_id)
        block = f"待判断的消息:\n{_group_text(text, sender)}"
        # AI 自己说过什么必须进上下文:「先放一放吧」「你个小机灵鬼」这类
        # 回应,看不到被回应的那一句就只会像人们对聊。
        replies = self.core.recent_replies(session_id)
        if replies:
            lines = []
            for ts, content in replies:
                stamp = ts.strftime("%m-%d %H:%M") if ts else ""
                head = f"[{stamp}] " if stamp else ""
                lines.append(
                    f"{head}AI: {content[:150]}{'…' if len(content) > 150 else ''}"
                )
            block = "你最近在这个群里说过的话:\n" + "\n".join(lines) + f"\n\n{block}"
        context = sender.get("group_context") or ""
        if context:
            block = f"群里近期发言:\n{context}\n\n{block}"
        try:
            answer = self.core.llm.chat(
                [
                    {"role": "system", "content": GROUP_JUDGE_PROMPT},
                    {"role": "user", "content": block},
                ],
                simple=True,
            ).strip()
        except Exception:
            log.warning("群消息判定失败,按不接话处理: %s", message_id, exc_info=True)
            return False
        wants = answer.startswith("1")
        log.info(
            "群消息未@机器人 → %s: %s",
            "接话" if wants else "不接话",
            text[:60].replace("\n", " "),
        )
        return wants

    def _prepare_group_context(
        self, sender: dict, session_id: str, message_id: str
    ) -> None:
        """群聊时拉取近期群消息写入 sender["group_context"],核心层注入提示词。

        拉过就不再拉:_group_wants_me 判该不该接话时已经拉了一遍,判完还要进
        _process 走一次,不缓存等于对同一条消息打两次群历史接口。
        """
        if sender.get("chat_type") != "group" or "group_context" in sender:
            return
        sender["group_context"] = self._fetch_group_context(session_id, message_id)

    def _fetch_group_context(
        self, chat_id: str, exclude_message_id: str, limit: int = 20
    ) -> str:
        """拉群聊最近 limit 条消息拼成上下文块;失败返回空串,退化为只看 @ 那条。

        只收群友发言:机器人自己的回复是卡片,列表接口只给「请升级客户端」
        的占位文本,拿不到正文——AI 说过什么改从会话历史取(见 _group_wants_me)。
        """
        try:
            request = (
                ListMessageRequest.builder()
                .container_id_type("chat")
                .container_id(chat_id)
                .page_size(limit)
                .sort_type("ByCreateTimeDesc")
                .with_sender_name(True)
                .build()
            )
            response = self.api.im.v1.message.list(request)
            if not response.success():
                log.warning(
                    "拉群聊历史失败: code=%s msg=%s", response.code, response.msg
                )
                return ""
            items = (response.data.items if response.data else None) or []
            lines = []
            for item in reversed(items):  # 倒序拉回,反接成时间正序
                if item.message_id == exclude_message_id:
                    continue
                snd = getattr(item, "sender", None)
                if snd is not None and getattr(snd, "sender_type", "") != "user":
                    continue
                text = self._history_plain_text(item)
                if not text:
                    continue
                name = (getattr(snd, "sender_name", "") or "").strip() or "群友"
                ts = _msg_epoch(getattr(item, "create_time", None))
                stamp = ts.strftime("%m-%d %H:%M") if ts else ""
                lines.append(f"[{stamp}] {name}: {text}" if stamp else f"{name}: {text}")
            if not lines:
                return ""
            log.info("群聊上下文注入 %d 条: %s", len(lines), chat_id)
            return "\n".join(lines)
        except Exception:
            log.exception("拉群聊历史异常")
            return ""

    def _history_plain_text(self, item) -> str:
        """历史消息取可读文字;读不了的类型给占位标签,纯系统消息返回空串。"""
        msg_type = getattr(item, "msg_type", "")
        content = _parse_json(getattr(getattr(item, "body", None), "content", "") or "")
        if msg_type == "text":
            text = content.get("text", "") or ""
        elif msg_type == "post":
            parts = []
            for para in content.get("content", []) or []:
                for node in para or []:
                    if isinstance(node, dict) and node.get("tag") == "text":
                        parts.append(node.get("text", ""))
            text = " ".join(p for p in parts if p)
        else:
            return {
                "image": "[图片]",
                "audio": "[语音]",
                "media": "[视频]",
                "file": "[文件]",
            }.get(msg_type, "")
        # @ 占位符还原成 @名字(mentions 里带),还原不掉的直接剔除
        for m in getattr(item, "mentions", None) or []:
            key = getattr(m, "key", "") or ""
            if key:
                text = text.replace(key, f"@{getattr(m, 'name', '') or ''}")
        return _AT_PLACEHOLDER.sub("", text).strip()

    def _record_group_message(
        self, sender: dict, message_id: str, text: str
    ) -> None:
        """群消息落库暂存:无论机器人接不接话都记,供后台批量蒸馏进主人档案。

        message_id 唯一,飞书事件重推时直接忽略。落库失败只记日志,不影响回复。
        """
        if sender.get("chat_type") != "group":
            return
        text = (text or "").strip()
        chat_id = sender.get("chat_id") or ""
        if not text or not chat_id:
            return
        try:
            self.core.db.execute(
                "INSERT OR IGNORE INTO group_messages"
                "(chat_id, message_id, sender_name, sender_open_id,"
                " sender_union_id, content) VALUES(?,?,?,?,?,?)",
                (
                    chat_id,
                    message_id,
                    sender.get("name", ""),
                    sender.get("open_id", ""),
                    sender.get("union_id", ""),
                    text,
                ),
            )
        except Exception:
            log.exception("群消息落库失败")

    def _process(
        self, message_id: str, session_id: str, text: str, sender: dict
    ) -> bool:
        """边生成边分段发出回复;先处理身份绑定与语音命令。

        返回 False 表示这一轮没正常产出(异常或空回复),_spawn 据此标错误表情。
        """
        self._prepare_group_context(sender, session_id, message_id)
        if self._handle_bind(message_id, text, sender):
            return True
        if self._handle_voice_command(message_id, session_id, text):
            return True
        text = _group_text(text, sender)
        # 首次知情提示拼在末段末尾,语音只朗读主体回复(提示是系统旁白,
        # 不宜口语化)。提前算与生成完再算等价:两种情况下都会标记已提示。
        notice = self._first_relay_notice(sender)
        ok, _full = self._reply_streamed(
            message_id,
            self.core.respond(
                session_id, text, sender=sender, msg_time=current_msg_time()
            ),
            suffix=notice,
            session_id=session_id,
        )
        return ok

    def _first_relay_notice(self, sender: dict) -> str:
        """首次知情提示:有自己助理的家人第一次来聊时告知记忆中继规则,只提示一次。"""
        if sender.get("role") != "member":
            return ""
        union_id = sender.get("union_id", "") or ""
        if not union_id:
            return ""
        try:
            if find_sibling_instance_by_owner(union_id, exclude=INSTANCE) is None:
                return ""
            if is_relay_notified(union_id):
                return ""
            mark_relay_notified(union_id)
            owner = self.core.family.owner_name()
            return (
                "(顺便跟你说一声:你跟我聊天时提到的关于你自己的事,"
                f"我会帮你记进你自己的助理那里;聊到{owner}的,"
                "也会转记到TA的助理。有不想被记住的,跟我说「这条不要记」就行。)"
            )
        except Exception:
            log.exception("中继知情提示检查失败")
            return ""

    def _handle_bind(self, message_id: str, text: str, sender: dict) -> bool:
        """身份绑定命令:
        「记住我是<名字>」   —— 绑定(或重绑)主人,只允许本人或尚无主人时;
        「绑定家人 <名字> [关系]」—— 主人发起,下一位陌生发送者自动认领。
        """
        book = self.core.family

        if text.startswith("记住我是"):
            name = text[len("记住我是"):].strip()
            if not name:
                self._reply(message_id, "用法:记住我是你的名字")
                return True
            role, _info = book.resolve(sender["union_id"], sender["open_id"])
            # 主人已存在且发送者不是主人 → 拒绝,防止误抢
            data_owner = book._read().get("owner")  # noqa: SLF001(个人项目从简)
            if data_owner and role != "owner":
                self._reply(
                    message_id,
                    f"我的主人是{data_owner.get('name')},已经绑定过了,"
                    "只有主人本人可以重新绑定。",
                )
                return True
            book.bind_owner(name, sender["union_id"], sender["open_id"])
            try:
                save_contact(self.core.db, "feishu", sender["open_id"])
            except Exception:
                log.exception("保存飞书联系人失败")
            self._reply(
                message_id,
                f"记住了,{name}。从现在起你就是我的主人,"
                "你跟我说的每一句话,我都会认真记下来。",
            )
            return True

        if text.startswith("绑定家人"):
            if sender["role"] != "owner":
                self._reply(message_id, "这个命令只有主人可以用。")
                return True
            parts = text.split()
            if len(parts) < 2 or not parts[1].strip():
                self._reply(message_id, "用法:绑定家人 名字 [关系],例如「绑定家人 张三 妻子」")
                return True
            name, relation = parts[1].strip(), parts[2].strip() if len(parts) > 2 else ""
            book.arm_pending(name, relation)
            self._reply(
                message_id,
                f"好,让{name}下次直接给我发条消息(文字或语音都行),我就记住TA了。",
            )
            return True

        return False

    def run(self) -> None:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
        )
        attach_file_log("feishu")
        log.info("启动飞书通道…")
        self.client.start()  # 内部维护长连接与重连,阻塞主线程


class FeishuNotifier:
    """飞书主动推送器:不依赖通道进程,任何进程都能用。

    向指定收件人的单聊主动发消息;不指定时默认发给主人
    (contacts 表中记录的 open_id)。
    前提:收件人至少给飞书机器人发过一条消息(以此记录 open_id)。
    """

    def __init__(self, db: Database):
        cfg = FeishuConfig()
        if not cfg.app_id or not cfg.app_secret:
            raise RuntimeError("缺少飞书凭证,无法推送飞书消息")
        self.db = db
        self.api = (
            lark.Client.builder()
            .app_id(cfg.app_id)
            .app_secret(cfg.app_secret)
            .build()
        )

    def send(self, text: str, open_id: str = "") -> str:
        """发送文本消息,返回可读结果描述。open_id 缺省时发给主人。"""
        if not open_id:
            open_id = get_contact(self.db, "feishu")
        if not open_id:
            return (
                "发送失败:我还不知道主人的飞书身份。"
                "请先在飞书里给机器人发一条消息,让我记住你。"
            )
        # 用交互卡片推送,让内容在飞书中渲染 Markdown;失败回退纯文本。
        request = (
            CreateMessageRequest.builder()
            .receive_id_type("open_id")
            .request_body(
                CreateMessageRequestBody.builder()
                .receive_id(open_id)
                .msg_type("interactive")
                .content(_markdown_card(text))
                .build()
            )
            .build()
        )
        response = self.api.im.v1.message.create(request)
        if response.success():
            log.info("已向主人的飞书推送一条消息")
            return "已成功发送到主人的飞书。"
        log.warning(
            "卡片推送失败,回退纯文本: code=%s msg=%s", response.code, response.msg
        )
        fallback = (
            CreateMessageRequest.builder()
            .receive_id_type("open_id")
            .request_body(
                CreateMessageRequestBody.builder()
                .receive_id(open_id)
                .msg_type("text")
                .content(json.dumps({"text": text}, ensure_ascii=False))
                .build()
            )
            .build()
        )
        fallback_resp = self.api.im.v1.message.create(fallback)
        if fallback_resp.success():
            log.info("已向主人的飞书推送一条消息(纯文本)")
            return "已成功发送到主人的飞书。"
        log.error(
            "飞书推送失败: code=%s msg=%s", fallback_resp.code, fallback_resp.msg
        )
        return f"发送失败(错误码 {fallback_resp.code}):{fallback_resp.msg}"
