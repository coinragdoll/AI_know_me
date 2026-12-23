"""全局配置:凭证与参数一律来自环境变量 / .env,不硬编码。

多实例:环境变量 INSTANCE 区分实例(如 me / wife),决定
- 凭证文件:.env.<instance> 优先,未覆盖项回落到公共 .env;
- 数据目录:data/<instance>/(见 storage/db.py);
- 人格文件:profiles/<instance>/persona.md(见 core/assistant.py)。
INSTANCE 必须在任何 assistant.* 模块导入前确定(main.py 的 --instance)。
"""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# 实例名:默认 me,完全向后兼容单实例部署
INSTANCE = (os.getenv("INSTANCE") or "me").strip() or "me"

# 按项目根定位配置,不依赖运行时工作目录(计划任务等场景)。
# 实例私有配置优先(dotenv 默认不覆盖已存在的变量,先加载者生效)。
_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(_ROOT / f".env.{INSTANCE}")
load_dotenv(_ROOT / ".env")


# ---------------------------------------------------------------------------
# 记忆系统参数(分层注入):均可用环境变量覆盖
#
# 注入分四区:常驻区(核心画像+高重要度)→相关参考区(宽阈值语义检索+联想扩散)
# →兜底区(档案总量低于 FULL_INJECT_CHAR_LIMIT 时全量注入,否则最近 N 条)。
#
# 2026-10 时延优化:实测档案已达 3.6 万字/实例,全量注入导致 prefill 5~15s。
# 调低阈值强制进入分层模式,并收严召回参数,把每轮 system prompt 从 5 万字
# 压到 ~1 万字。被过滤的条目仍在 DB 与 embedding 索引里,用户问起时语义检索
# 仍能捞回(宽召回由索引保障,严采用由门槛控制),不会丢记忆。
#
# 记忆强度按艾宾浩斯式衰减在读取时计算,低于 LATENT_THRESHOLD 进入潜伏区
# (不再注入但永不删除,被检索命中时仍可浮现)。
# ---------------------------------------------------------------------------
FULL_INJECT_CHAR_LIMIT = int(os.getenv("MEMORY_FULL_INJECT_LIMIT", "20000"))
SEMANTIC_TOP_K = int(os.getenv("MEMORY_TOP_K", "8"))
SEMANTIC_MIN_SCORE = float(os.getenv("MEMORY_MIN_SCORE", "0.30"))
ASSOCIATIVE_NEIGHBORS = int(os.getenv("MEMORY_ASSOCIATIVE", "3"))
RECENT_FALLBACK = int(os.getenv("MEMORY_RECENT_FALLBACK", "3"))
LATENT_THRESHOLD = float(os.getenv("MEMORY_LATENT_THRESHOLD", "0.3"))

# 高重要度记忆(importance=2)也按语义相关性筛选,只注入 top-N。
# 实测 me 44 条/wife 122 条,全量注入占 2000~5600 字,大部分与当前 query 无关。
HIGH_IMPORTANCE_TOP_K = int(os.getenv("MEMORY_HIGH_IMPORTANCE_TOP_K", "10"))

# ---------------------------------------------------------------------------
# 会话短期记忆(L1):把永久 session 按时间间隔切分为逻辑会话,
# 每个逻辑会话维护一段滚动摘要,注入 system prompt 弥补 history[-6:] 的窗口截断。
# 设计要点见 core/session.py 模块说明。
# ---------------------------------------------------------------------------
# 同一 session 间隔超过此秒数 → 切新逻辑会话(旧会话蒸馏进长期记忆)
SESSION_GAP_SEC = int(os.getenv("SESSION_GAP_SEC", "1800"))
# 每 N 轮触发一次摘要压缩(避免每轮都调 LLM)
SESSION_SUMMARY_EVERY = int(os.getenv("SESSION_SUMMARY_EVERY", "3"))
# 滚动摘要的最大字符数
SESSION_SUMMARY_MAX_CHARS = int(os.getenv("SESSION_SUMMARY_MAX_CHARS", "1500"))
# 会话级蒸馏(L1→L2)的最小轮数:太短的会话不值得蒸馏
SESSION_DISTILL_MIN_TURNS = int(os.getenv("SESSION_DISTILL_MIN_TURNS", "3"))


@dataclass(frozen=True)
class ModelRouting:
    """模型二分路由:复杂任务用 max,简单任务用 flash,不引入第三档。

    复杂任务:主对话生成、工具调用决策、多模态理解、深度推理、画像重建。
    简单任务:会话摘要压缩、被动采集提炼、去重/合并判断、再固化反馈、
              夜间固化的合并/蒸馏/裁决。

    两者共用 LLMConfig 的 api_key 与 base_url,只切 model 名。
    """

    complex: str = os.getenv("LLM_MODEL_COMPLEX", "qwen4-max")
    simple: str = os.getenv("LLM_MODEL_SIMPLE", "qwen3.8-flash")


MODEL_ROUTING = ModelRouting()

# 主对话可见正文的 token 上限。默认 0 = 不传 max_tokens,由模型自己决定何时收尾:
# 长回复不再停在半句话(2026-10-09 连着四轮被 800 的上限切断)。实测不传时
# finish_reason 稳定是 stop,不是撞上限。时延改由飞书侧边生成边分段发送化解
# (见 FEISHU_SEGMENT_CHARS)。需要给正文封顶就配正整数。
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "0"))
# 一次性后台任务(访谈追问、会话纪要、灵魂档案、访谈沉淀)的 token 上限。
# 这些调用的提示词都要求简短输出或只输出 JSON,跟着主对话一起放开没好处:
# 上限一没,每轮就会把 thinking_budget 那 1000 个思考 token 烧满,访谈每答一题
# 都多等几秒。沿用原来的 800。主对话不走这条路(它走 stream_raw)。
LLM_MAX_TOKENS_TASK = int(os.getenv("LLM_MAX_TOKENS_TASK", "800"))
# 思考(思维链)的 token 上限,只约束推理过程、不约束可见正文。
#
# 这一项是 LLM_MAX_TOKENS 敢置 0 的前提。原来的 800 其实一直在替我们掐思考,
# 一放开模型就进了无边界推理:实测同一个提问不传任何限制时,300 秒里思考写了
# 32562 字、可见正文 0 字,用户什么都收不到。而 thinking_budget=1000 时首字
# 8.7s 就到、思考只占 453 字、正文一路写到 18421 字自然 stop。
# 百炼默认值是"模型的最大思维链长度",所以必须显式传。置 0 = 不传(不建议)。
LLM_THINKING_BUDGET = int(os.getenv("LLM_THINKING_BUDGET", "1000"))
# 简单任务(flash)的 max_tokens 可以更小,摘要/提炼类输出通常 < 600 token
LLM_MAX_TOKENS_SIMPLE = int(os.getenv("LLM_MAX_TOKENS_SIMPLE", "600"))
# 清单提炼/去重专用上限:用户一次口述多项待办时,逐项提取与逐条去重决定的
# JSON 远超简单任务默认 600,撞顶截断会被静默丢弃(2026-11-13 待办总表因此丢失)。
LLM_MAX_TOKENS_EXTRACT = int(os.getenv("LLM_MAX_TOKENS_EXTRACT", "2000"))
# 输出撞 max_tokens 上限(finish_reason=length)时的自动续写轮数。
# 上限放开后主对话基本不会再触发,留着当兜底(万一配回正整数上限);
# 置 0 关闭续写。续写轮不带工具,避免模型借续写又发起一轮搜索。
LLM_CONTINUATION_ROUNDS = int(os.getenv("LLM_CONTINUATION_ROUNDS", "2"))

# 飞书分段发送:每段目标字数。回复不再攒成一整条卡片发出,而是边生成边按
# 段落切成多条依次发,长回复的第一段不用等全文。500 字对应中位数级别的回复,
# 意味着一半以上的回复会被拆成多条;嫌刷屏就调大(1000 ≈ 只有三成回复被拆)。
FEISHU_SEGMENT_CHARS = int(os.getenv("FEISHU_SEGMENT_CHARS", "500"))
# 飞书流式卡片(CardKit 打字机):默认开。需应用具备 cardkit:card:write 权限;
# 关闭或 CardKit 任一步失败时自动回落老的分段发送(见 channels/stream_card.py)。
FEISHU_CARD_STREAMING = os.getenv("FEISHU_CARD_STREAMING", "true").strip().lower() in (
    "1", "true", "yes",
)


@dataclass(frozen=True)
class LLMConfig:
    """大模型配置(厂商可迁移:换模型只改环境变量,不改代码)。

    api_key 优先取 LLM_API_KEY:主 LLM 可单独走 Token Plan 套餐(sk-sp key
    + 套餐端点),而 TTS/转写/embedding/搜索等按量服务仍用 DASHSCOPE_API_KEY。
    未设 LLM_API_KEY 时回落 DASHSCOPE_API_KEY,行为与原来一致。

    vision:主模型能否原生看图(qwen4-max 可以)。置 false 时图片退化为
    先用视觉模型转述成文字再送入(见 VisionConfig)。
    """

    base_url: str = os.getenv(
        "LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    api_key: str = os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY", "")
    model: str = os.getenv("LLM_MODEL", "qwen3.8-max")
    vision: bool = os.getenv("LLM_VISION", "true").strip().lower() not in (
        "0",
        "false",
        "no",
    )


@dataclass(frozen=True)
class VisionConfig:
    """图像理解配置。

    enabled 是看图总开关:关掉后图片只存盘不入模,助理如实说"没看清"。
    model/base_url 只在主模型不能原生看图(LLM_VISION=false)时用到——
    由视觉模型把图片转述成文字再送入主模型。两者共用 DASHSCOPE_API_KEY。
    """

    enabled: bool = os.getenv("VISION_ENABLED", "true").strip().lower() not in (
        "0",
        "false",
        "no",
    )
    model: str = os.getenv("VISION_MODEL", "qwen3-vl-plus")
    # 不跟随 LLM_BASE_URL:主 LLM 可能走 Token Plan 套餐端点,而套餐不含
    # qwen3-vl-plus,转述路径固定走按量端点。
    base_url: str = os.getenv(
        "VISION_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    api_key: str = os.getenv("DASHSCOPE_API_KEY", "")


@dataclass(frozen=True)
class VideoConfig:
    """视频理解配置(飞书 media 消息)。

    主模型 qwen4-max 原生支持 video_url:公网 URL、时长 2 秒~2 小时、≤2GB。
    视频先存盘留档,再传 OSS 换 1 小时签名 URL 送入,与随视频说的话一起对话。
    百炼明确不理解视频里的声音,所以音轨另外抽出来走 Paraformer 转写
    (transcribe_audio),转写文字与视频同一条消息送入。

    fps 决定抽帧密度,直接影响 video token(12 秒视频约 7200 tokens)与耗时:
    按时长自适应,总帧数不超过 target_frames,长视频自动抽稀。
    max_seconds 之外的部分不看(截前段上传),避免超长录屏拖垮一轮对话。
    """

    enabled: bool = os.getenv("VIDEO_ENABLED", "true").strip().lower() not in (
        "0",
        "false",
        "no",
    )
    transcribe_audio: bool = (
        os.getenv("VIDEO_TRANSCRIBE", "true").strip().lower()
        not in (
            "0",
            "false",
            "no",
        )
    )
    target_frames: int = int(os.getenv("VIDEO_TARGET_FRAMES", "60"))
    max_fps: float = float(os.getenv("VIDEO_MAX_FPS", "2"))
    max_seconds: int = int(os.getenv("VIDEO_MAX_SECONDS", "600"))
    # 超过这个体积只存盘不入模:原件整块读进内存,再传 OSS 换 URL,
    # 几百 MB 的录屏既吃内存又让用户等太久(百炼上限 2GB,不是卡在模型侧)
    max_mb: int = int(os.getenv("VIDEO_MAX_MB", "200"))


@dataclass(frozen=True)
class WeComConfig:
    """企业微信智能机器人(长连接 API 模式)凭证。"""

    bot_id: str = os.getenv("WECHAT_BOT_ID", "")
    bot_secret: str = os.getenv("WECHAT_BOT_SECRET", "")


@dataclass(frozen=True)
class FeishuConfig:
    """飞书自建应用机器人(长连接模式)凭证。"""

    app_id: str = os.getenv("FEISHU_APP_ID", "")
    app_secret: str = os.getenv("FEISHU_APP_SECRET", "")
    group_chat_enabled: bool = os.getenv("FEISHU_GROUP_CHAT_ENABLED", "").strip().lower() in (
        "1", "true", "yes",
    )


@dataclass(frozen=True)
class FeishuSyncConfig:
    """飞书多维表格云端镜像同步配置。

    app_token/table_id 留空时,首次运行由机器人自动建表,
    结果持久化到 data/bitable_sync.json,无需回填 .env。
    """

    enabled: bool = os.getenv("FEISHU_SYNC_ENABLED", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    bitable_app_token: str = os.getenv("FEISHU_BITABLE_APP_TOKEN", "")
    bitable_table_id: str = os.getenv("FEISHU_BITABLE_TABLE_ID", "")


@dataclass(frozen=True)
class TTSConfig:
    """CosyVoice 语音回复配置。

    voice_id 优先取环境变量 TTS_VOICE_ID;为空时回落 data/<instance>/voice_clone.json
    (由 python main.py voice-clone 生成)。两者都缺失则视为未注册,通道保持纯文字回复。
    reply_mode:
      - text_only       : 只发文字(等价于 enabled=false)
      - audio_on_demand : 只发文字卡片,想听声音时点卡片上的「听语音」按钮
                          或回一句「语音」(默认;不是每条回复都值得等 TTS)
      - audio_and_text  : 文字卡片 + 语音气泡(每条都自动朗读)
      - audio_only      : 只发语音气泡

    on_demand_button:
      按需模式下要不要在文字卡片上挂「听语音」按钮。按钮走卡片回传交互
      (card.action.trigger),必须在开发者后台把回调订阅方式设为「使用长连接
      接收回调」并添加该回调;没配好时点击会提示操作失败,可置 false 只留口令。

    韵律微调(2026-09 新增):
      - instruction : free-style 自然语言指令,引导全局语气/风格(v3.5 系列支持)
      - speech_rate : 语速 0.5~2.0,1.0 为原速;本人语速偏慢可设 0.9~0.95
      - seed        : 随机种子,固定后同一段文字每次合成韵律一致;换 seed 会得到
                      不同的韵律变体,可试听后挑一个最像的固定下来

    长回复切分(2026-09 新增):
      - max_segment_sec : 单条语音气泡的目标时长上限(秒)。长回复按此切成多段
                          分别合成、分多条发送;飞书语音过长会被截断且不便收听
      - max_segments    : 单次回复最多发几条语音。内容长到按 max_segment_sec 会
                          超出这个条数时,自动等比放宽每段时长(宁长不刷屏)
    """

    enabled: bool = os.getenv("TTS_ENABLED", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    model: str = os.getenv("TTS_MODEL", "cosyvoice-v3.5-flash")
    voice_id: str = os.getenv("TTS_VOICE_ID", "")
    reply_mode: str = os.getenv("TTS_REPLY_MODE", "audio_on_demand").strip().lower()
    on_demand_button: bool = os.getenv("TTS_ON_DEMAND_BUTTON", "true").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    instruction: str = os.getenv("TTS_INSTRUCTION", "")
    speech_rate: float = float(os.getenv("TTS_SPEECH_RATE", "1.0"))
    seed: int = int(os.getenv("TTS_SEED", "42"))
    max_segment_sec: float = float(os.getenv("TTS_MAX_SEGMENT_SEC", "60"))
    max_segments: int = int(os.getenv("TTS_MAX_SEGMENTS", "10"))
