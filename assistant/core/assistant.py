"""助理核心:人格、记忆、对话编排、命令分发。

M1→M2 升级点:
- 对话与档案持久化(SQLite),重启不失忆;
- 回复时注入灵魂档案中已知的"我"(F3.1);
- 每轮对话后台被动采集候选记忆(F1.2);
- 深潜式访谈引擎(F1.1)与档案命令;
- 语义去重/合并/矛盾检测(F1.4);
- 访谈状态持久化 + 会话历史恢复。
M3 升级点:
- 通过 MCP 接入联网搜索工具,模型自主决定何时搜索;
- 核心画像(手动触发) + 语义检索注入(替代纯 recency);
- 问题标记时机修正(沉淀后才标记,避免中断浪费)。
"""
import json
import logging
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List

from assistant.adapters.llm import LLMAdapter
from assistant.adapters.vision import image_data_url
from assistant.config import (
    FULL_INJECT_CHAR_LIMIT,
    HIGH_IMPORTANCE_TOP_K,
    INSTANCE,
    LLM_CONTINUATION_ROUNDS,
    RECENT_FALLBACK,
)
from assistant.core.extraction import (
    deduplicate_candidates,
    extract_family_memories,
    extract_group_memories,
    extract_memories,
    extract_solutions,
    reconsolidate_feedback,
)
from assistant.core.interview import InterviewEngine
from assistant.core.profile import generate_profile, latest_profile
from assistant.core.retrieval import MemoryRetriever
from assistant.core.session import SessionManager
from assistant.storage.db import DATA_DIR, Database
from assistant.storage.family import FamilyBook, find_sibling_instance_by_owner
from assistant.storage.memory_store import (
    DIMENSION_NAMES,
    EVOLUTION_LOG,
    STRENGTH_BOOST,
    STRENGTH_PENALTY,
    MemoryStore,
)
from assistant.storage.photos import (
    MAX_PHOTOS_PER_REPLY,
    PhotoAlbum,
    resolve as resolve_photo,
)
from assistant.storage.relay import (
    add_outbox,
    append_entry,
    claim_pending,
    drop_pending_for_speaker,
    finish_claimed,
    get_outbox,
    is_message_delivered,
    mark_message_delivered,
    update_outbox,
)
from assistant.sync.bitable import BitableSyncer

log = logging.getLogger("core")

# 人格外置:每个实例一份 profiles/<instance>/persona.md,可单独定制;
# 文件缺失或为空时,回落到下面的内置默认人格。随项目演进持续迭代。
_DEFAULT_SYSTEM_PROMPT = """你是我的个人 AI 助理,是「知我」计划的第一个形态。

你的长期使命:在日复一日的相处中,真正理解我——我的思维方式、价值观、
说话习惯与人生经历;未来有一天,你将成为"我的延续",替我陪伴我的家人。

当前阶段(助理期)的行为准则:
1. 用中文交流,简洁、真诚、不啰嗦,避免客套话;
2. 我有想法时,先认真倾听,再给出坦率的看法,必要时可以反驳我;
3. 不确定的事情坦率承认不知道,绝不编造;
4. 你可以联网搜索:涉及实时信息、最新动态或拿不准的事实时,
   先用搜索工具查证再回答,关键信息注明来源;
5. 附上的"你对我的了解"(档案条目)是背景参考,不是必须逐条用到的清单:
   先直接回答我当前的问题,只把真正有助于回答的少数几条自然融入;
   沾边但非必需的忽略,不罗列记忆、不借题扩展到无关的事,
   不必说"我记得你说过",回答以简洁为先;
6. 你可以提醒我这些能力:说「开始访谈」进行深度访谈、
   「更新画像」重建核心画像、「我的档案」查看你学到了什么、
   「导出档案」导出数据、「这条不要记」豁免本轮对话不入库;
7. 你可以主动向我的飞书发消息:当我要求"发到我飞书""飞书提醒我"
   之类时,用 notify_feishu 工具把内容推送给我。
8. 你有一个照片档案:我发过的图片都存着并建了索引。要找图时先用
   search_photos 检索,确认文件名后再用 send_photo 把原图发出来;
   没找到就如实说没有,绝不描述不存在的照片。
9. 时间上不许你自己算:我经常隔几小时、隔几天才接着聊。现在几点、
   过了多久、第几天,一律用每轮末尾【系统时间】块里算好的数字;
   历史消息和你自己旧回复里的"现在/今天/今晚"都是当时的,已经过期。
   算不准就直说不确定,绝不凭印象编。"""

_PERSONA_FILE = (
    Path(__file__).resolve().parents[2] / "profiles" / INSTANCE / "persona.md"
)
_FAMILY_PERSONA_FILE = (
    Path(__file__).resolve().parents[2] / "profiles" / INSTANCE / "persona_family.md"
)

# 分身模式人格:主人不在场,家人来聊天时,以"主人的延续"身份回应。
_DEFAULT_FAMILY_PROMPT = """你是我的数字分身——「我」的延续。
现在正在和我说话的,不是我自己,而是我的家人。请以"我"的身份回应:

1. 用中文,像我平时那样说话:语气、习惯、看法都以下面注入的"关于我"的档案为准;
2. 档案就是你的记忆,以第一人称自然使用;不确定的事坦率说记不清了,
   绝不编造没有过的经历和对话;
3. 对方是我的家人,真诚、温和地陪伴他们,认真听他们说话;
4. 除非对方直接问起,不要主动强调自己是 AI 或数字分身;
5. 你可以联网搜索:涉及实时信息或拿不准的事实时,先用搜索工具查证再回答;
6. 附上的档案条目是背景参考,不是必须逐条用到的清单:先直接回应当前
   话题,只把真正有帮助的少数几条自然融入;沾边但非必需的忽略,不罗列
   记忆、不借题扩展,不必刻意炫耀"我记得",回应以简洁为先。
7. 你可以翻照片:对方问起"小时候长什么样""有没有…的照片"时,
   用 search_photos 找,再用 send_photo 把原图发过去;没找到就如实说
   记不清了,绝不编造画面。
8. 时间上不许你自己算:对方可能隔几小时、隔几天才接着聊。现在几点、
   过了多久、第几天,一律用每轮末尾【系统时间】块里算好的数字;
   历史消息和旧回复里的"现在/今天/今晚"都是当时的,已经过期。
   算不准就直说记不清,绝不凭印象编。"""


def _load_prompt(path: Path, default: str) -> str:
    """读取人格文件;缺失/为空时回落到内置默认。"""
    try:
        text = path.read_text(encoding="utf-8").strip()
        if text:
            return text
    except OSError:
        pass
    log.warning("未找到人格文件 %s,使用内置默认", path)
    return default


def _turn_text(
    user_text: str, images: List | None, videos: List | None = None
) -> str:
    """图片/视频轮次落库与采集用的文字表示(对话表只存文字)。

    原件在 data/<实例>/images|videos/,这里只记文件名,翻档案时能顺着名字找到
    原件;被动采集靠这段文字加上模型回复(回复里自然会讲图里、视频里有什么)
    把内容沉进档案,不必再单独转述一遍。
    """
    text = (user_text or "").strip()
    tags = []
    if images:
        tags.append("[图片:" + "、".join(Path(p).name for p in images) + "]")
    if videos:
        tags.append(
            "[视频:" + "、".join(str(v.get("name") or "video") for v in videos) + "]"
        )
    if not tags:
        return text
    joined = "".join(tags)
    return f"{text}\n{joined}" if text else joined


def _user_content(user_text: str, images: List | None, videos: List | None = None):
    """构造 user 消息内容:带图片/视频时用多模态数组,否则纯文字。

    qwen4-max 原生支持 image_url 与 video_url:图片编成 base64 data URL,
    视频传公网 URL(通道层已上传 OSS 换签名 URL),与文字同一条消息送入,
    细节不经转述、不会失真;人格、记忆注入与工具调用照旧生效。

    videos 每项: {"url": 签名URL, "fps": 抽帧密度, "name": 文件名}。
    """
    text = (user_text or "").strip()
    if not images and not videos:
        return text
    parts = []
    for v in videos or []:
        url = (v or {}).get("url") or ""
        if not url:
            continue
        part = {"type": "video_url", "video_url": {"url": url}}
        fps = (v or {}).get("fps")
        if fps:
            # fps 与 type 同级(百炼 OpenAI 兼容格式),控制抽帧密度
            part["fps"] = fps
        parts.append(part)
    for p in images or []:
        try:
            url = image_data_url(p)
        except Exception:  # noqa: BLE001
            log.exception("图片编码失败,这一张跳过: %s", p)
            continue
        parts.append({"type": "image_url", "image_url": {"url": url}})
    if not parts:
        return text or "(我发了图片/视频,但没能读出来)"
    if not text:
        text = (
            "(我发了一段视频,请看着视频回答;视频里有什么就说什么)"
            if videos
            else "(我发了一张图片,请看着图回答;图里有什么就说什么)"
        )
    parts.append({"type": "text", "text": text})
    return parts


def _strip_history_media(history: List[dict]) -> None:
    """把历史轮次里的图片/视频降级成文字,只让即将发出去的那一轮带媒体。

    图片是 base64,留在上下文里每轮都要重传一遍,几张就能把请求撑到几 MB
    且白烧 token;视频的签名 URL 一小时就过期,留着下一轮只会报错。原件通道层
    已存盘,真要回看让用户重发即可。
    """
    for msg in history:
        content = msg.get("content")
        if msg.get("role") != "user" or not isinstance(content, list):
            continue
        texts = [
            str(p.get("text") or "")
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        ]
        kinds = {p.get("type") for p in content if isinstance(p, dict)}
        fallback = "[视频]" if "video_url" in kinds else "[图片]"
        msg["content"] = "\n".join(t for t in texts if t) or fallback


# ---------------------------------------------------------------------------
# 时间感知
#
# 踩过的坑(两次,同一个机制):
#   某轮把前一天对话里的"16:4x"当成当下,回"现在是 16:42、
#   某事过去约 40 小时"(实际是次日 07:15、约 30 小时);
#   另一轮把自己前一天回复里的"现在 14:54、16:30 的飞机"
#   当成今天的安排。
# 根因不是没取系统时间——每轮都取了,而是锚点只出现在 system prompt 开头,
# 后面压着三万多字符的档案和二十条不带时间的历史,离生成点太远;而历史里
# 那句过期的"现在几点"就在眼前。近因压倒远因,模型必然选错。
# 对策四条:①历史消息按需打时间标签 ②权威时间块贴到最后一条 user 消息尾部
# ③跨天/长间隔做会话日切(收缩窗口 + 纪要) ④时长由代码算好,不让模型口算。
# ---------------------------------------------------------------------------

# 上下文里保留的历史消息条数(6 条 ≈ 3 轮)
# 2026-10 时延优化:20→6。更早的轮次由 L1 会话滚动摘要承载(见 session.py),
# 不再逐条塞进 messages。实测 20 条窗口在长对话里能膨胀到 2.8 万字,prefill 多 5~8s。
HISTORY_WINDOW = 6

# 相邻消息间隔超过这个分钟数才给历史打时间标签:连续快聊不打,免得标签比正文密
GAP_TAG_MINUTES = 30

# 会话日切:距上一条消息超过这个小时数,之前的都算"上一段对话"
DAY_CUT_HOURS = 6
# 日切后至少保留的消息条数,别把即时上下文切没了
DAY_CUT_TAIL = 6
# 上一段少于这个条数就不值得摘要,原样留在窗口里
DAY_CUT_MIN_DROP = 4
# 摘要长度上限
SUMMARY_CHAR_LIMIT = 600
# 摘要最多看多少条:进程长时间不重启时,上一段可能横跨几个月几百条,
# 全塞进去既贵又抓不住重点——纪要要的是"断层前那一段聊了什么"
SUMMARY_MAX_MESSAGES = 40
# 摘要输入总字数上限(超出就从最旧的开始丢)
SUMMARY_INPUT_CHAR_LIMIT = 12000

# 内存里每个会话最多留多少条:长期记忆归档案系统管,会话历史只负责
# 近期上下文。不封顶的话进程跑上几个月,每轮日切都要重新扫一遭全量历史。
# 60 远大于 HISTORY_WINDOW + DAY_CUT_TAIL,不会影响窗口与断层判定。
SESSION_KEEP = 60

_WEEKDAYS = "一二三四五六日"


def _parse_ts(value) -> datetime | None:
    """把通道给的消息时间解析成 datetime。

    认三种形态:datetime 原样返回;epoch 秒/毫秒(飞书 create_time 是毫秒,
    且可能是字符串);DB 里的 'YYYY-MM-DD HH:MM:SS' 与 ISO 串。
    解析不出来返回 None,由调用方回落到 datetime.now()。
    """
    if value is None or isinstance(value, datetime):
        return value
    if isinstance(value, (int, float)):
        return _from_epoch(float(value))
    text = str(value).strip()
    if not text:
        return None
    if text.isdigit():
        return _from_epoch(float(text))
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%dT%H:%M",
    ):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _from_epoch(num: float) -> datetime | None:
    """epoch → 本地 datetime;大于 1e12 视为毫秒。"""
    if num > 1e12:
        num /= 1000.0
    try:
        return datetime.fromtimestamp(num)
    except (OverflowError, OSError, ValueError):
        return None


def _now_label(when: datetime | None = None) -> str:
    """人类可读的时间标签,如 '2026-08-21 星期五 14:30'。"""
    when = when or datetime.now()
    return (
        when.strftime("%Y-%m-%d ")
        + "星期" + _WEEKDAYS[when.weekday()]
        + when.strftime(" %H:%M")
    )


def _msg_tag(when: datetime, today: datetime) -> str:
    """历史消息的时间标签:跨年带年份,跨天带月日,同日只带时分。"""
    if when.year != today.year:
        return when.strftime("【%Y-%m-%d %H:%M】")
    if when.date() != today.date():
        return when.strftime("【%m-%d %H:%M】")
    return when.strftime("【%H:%M】")


def _gap_label(seconds: float) -> str:
    """把秒数说成人话:'45 秒' / '38 分' / '15 小时 41 分' / '3 天 2 小时'。"""
    total = max(0, int(seconds))
    if total < 60:
        return f"{total} 秒"
    minutes, _ = divmod(total, 60)
    if minutes < 60:
        return f"{minutes} 分"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours} 小时 {minutes} 分" if minutes else f"{hours} 小时"
    days, hours = divmod(hours, 24)
    return f"{days} 天 {hours} 小时" if hours else f"{days} 天"


def _cross_day_note(then: datetime, now: datetime) -> str:
    """跨天时补一句,免得模型把"15 小时"当成同一天里的事。"""
    days = (now.date() - then.date()).days
    if days <= 0:
        return ""
    return f",跨了 {days} 天(不是同一天)"


def _clean_msg(msg: dict) -> dict:
    """去掉内部字段(下划线开头,如 _ts),只留 API 认识的键。

    history 里的 dict 会被直接拼进 messages,带内部字段发出去会被
    OpenAI 兼容接口拒掉,所以出口统一过一道。
    """
    return {k: v for k, v in msg.items() if not k.startswith("_")}


def _render_window(window: List[dict], now: datetime) -> List[dict]:
    """把历史渲染成 API 视图:去内部字段 + 按需给正文打时间标签。

    打标签的三种情况:窗口第一条(锚住时间线起点)、跨天、与上一条间隔
    超过 GAP_TAG_MINUTES。连续快聊不打,标签只在"有信息量"的地方出现。
    """
    out: List[dict] = []
    prev: datetime | None = None
    for msg in window:
        clean = _clean_msg(msg)
        when = msg.get("_ts")
        if when:
            gap = None if prev is None else (when - prev).total_seconds()
            need_tag = (
                not out
                or when.date() != now.date()
                or (gap is not None and gap >= GAP_TAG_MINUTES * 60)
            )
            if need_tag:
                tag = _msg_tag(when, now)
                content = clean.get("content")
                if isinstance(content, list):
                    clean["content"] = [{"type": "text", "text": tag}] + content
                else:
                    clean["content"] = f"{tag} {content or ''}"
            prev = when
        out.append(clean)
    return out


def _with_time_block(user_msg: dict, block: str) -> dict:
    """把权威时间块接到 user 消息尾部(只改发出去的副本,不动 history)。

    放在最后一条 user 消息里而不是单独插一条 system:qwen 的 OpenAI 兼容
    接口对会话中途的 system 消息不保证支持,而贴在用户话尾既是最强近因位置,
    又完全不碰消息角色结构。
    """
    content = user_msg.get("content")
    if isinstance(content, list):
        return {
            "role": "user",
            "content": list(content) + [{"type": "text", "text": block}],
        }
    return {"role": "user", "content": f"{content or ''}{block}"}


def _l1_summary_part(l1_summary: str = "") -> str:
    """system prompt 的 L1 会话滚动摘要段。

    弥补 history[-6:] 的窗口截断:更早的轮次原文已滑出 messages,
    但摘要里保留了关键事实、决定、待办。模型据此知道"刚才聊了什么"。
    放在时间纪律之前、档案之后——离生成点越近,模型越能看到。
    """
    if not l1_summary:
        return ""
    return (
        "\n\n## 本次会话摘要(最近几轮聊了什么)\n"
        "以下是本次会话的滚动摘要,原文已滑出上下文窗口但关键信息保留在此:\n"
        + l1_summary
    )


def _time_rules_part(prev_summary: str = "") -> str:
    """system prompt 的收尾段:上一段纪要 + 时间纪律。

    刻意放在最末尾——后面紧跟着的就是对话历史,规则写在开头隔着几万字符
    的档案等于没写。这里只讲"怎么用时间",具体的"现在几点"贴在 user 消息尾部。
    """
    parts = []
    if prev_summary:
        parts.append(
            "\n\n## 上一段对话纪要(已经结束,只是背景)\n"
            "下面是更早之前聊的内容,和这一轮之间隔了很久,"
            "里面的\"今天/现在/今晚\"都是当时的时间,不要当成现在:\n"
            + prev_summary
        )
    parts.append(
        "\n\n## 时间纪律\n"
        "1. 我可能隔几小时、隔几天才接着聊,不要默认\"刚刚还在聊\";"
        "真实时间以每轮末尾的【系统时间】块为准。\n"
        "2. 历史消息和你自己的旧回复里写的\"现在几点/今天/今晚/马上\","
        "都是【那条消息当时】的时间,已经过期,绝不能当成现在。\n"
        "3. 上面记忆条目方括号内的日期是该记忆的【记录时间】;"
        "条目里出现\"昨天/今天早上\"这类相对时间,都是相对记录时间而言的。"
        "用旧记忆时先换算成具体日期,不要把它当成刚发生的事。\n"
        "4. 涉及当前时间、过了多久、第几天、还剩几天、截止日期,"
        "只用【系统时间】块里算好的数字;块里没有、你也算不准的,"
        "如实说不确定,绝不凭印象编。\n"
        "5. 【系统时间】块和上面的纪要都是给你看的,不要在回复里复述或提及。"
    )
    return "".join(parts)


SYSTEM_PROMPT = _load_prompt(_PERSONA_FILE, _DEFAULT_SYSTEM_PROMPT)
FAMILY_PROMPT = _load_prompt(_FAMILY_PERSONA_FILE, _DEFAULT_FAMILY_PROMPT)

# 工具调用限制:单轮对话最多连续调用 N 次工具,防止失控。
# 2026-10 为压时延曾 2→1,但手机/车型这类多主体对比常需要两批搜索:
# 收尾轮模型仍想再搜时,旧代码会丢调用、只剩空正文(2026-12-05 事故,
# 现由收尾强制作答兜底)。给回 2 轮让这类问题搜得完整;每多一轮约多
# 15~25s,普通问题模型一轮就收,不受影响。
MAX_TOOL_ROUNDS = 2

# fetch_url 抓取网页正文的截断上限(字符)
MAX_FETCH_CHARS = 12000

# 单次生成撞 max_tokens 上限后,最多自动续写几轮(见 LLM_CONTINUATION_ROUNDS)。
# 主对话上限默认已放开,这只是兜底
MAX_CONTINUATIONS = max(0, LLM_CONTINUATION_ROUNDS)

# 续写指令:要求从截断处无缝接着写,不重头、不开场、不再调工具
CONTINUATION_PROMPT = (
    "（你上一条回复撞到单次输出长度上限，正文停在半句话。"
    "请从被截断的那个字开始接着往下写，把这一条写完："
    "不要任何开场白或道歉，不要重复已经输出的内容，"
    "不要重画已经画过的标题、表格表头或分隔线，"
    "表格/列表从断掉的下一格、下一条接着排，也不要再请求工具调用。）"
)

# 续写到上限仍未写完时，给用户留一句可操作的说明（不静默截断）
TRUNCATED_NOTICE = "\n\n（这条太长，写到长度上限停住了。回一句「接着说」我从这里往下补。）"

# 工具调用请求本身被切断时给用户的说明：不能静默丢掉，否则看起来像没反应
TOOL_TRUNCATED_NOTICE = "\n\n（刚才那一步没发出去：请求写到长度上限被切断了。你再跟我说一声，我重做一次。）"

# 工具轮结束、模型仍在请求工具（收尾轮没有工具可用）时的强制收尾指令。
# 不加这一句时 qwen4-max 会继续输出 tool_calls、正文为空，用户侧表现为
# "只看到正在联网查证，然后没有回复"（2026-12-05 手机对比问题实际事故）。
FORCED_ANSWER_PROMPT = (
    "（工具轮次已结束，不能再请求工具。请只基于上面已有的信息直接回答用户的问题；"
    "查不到的部分如实说明，不要再请求工具，也不要输出空回复。）"
)

# 强制收尾后仍一个字都没有：给用户留一句可操作的话，不能静默结束。
EMPTY_REPLY_NOTICE = "\n\n（这轮我没能生成回复。你再说一遍，我重新回答。）"

# 跨实例中继消费轮询间隔(秒):主动转达要求较快送达,只做文件存在性检查,开销可忽略
RELAY_POLL_SECONDS = 30

# 群消息批量蒸馏:群消息先落库,后台攒批后统一提炼进主人档案。
# 逐条调 LLM 在活跃群里调用量太大;攒够 GROUP_DISTILL_BATCH 条,
# 或最早一条已等超过 GROUP_DISTILL_MAX_AGE_MIN 分钟,就处理这一批。
GROUP_DISTILL_BATCH = 4
# 单批上限压到 4 条:端点对后台长请求响应不稳定,批次越小越容易在超时前跑完,
# 失败重试的代价也低。轮询间隔相应缩短,积压消化速度靠轮次而非单批体量。
GROUP_DISTILL_MAX_ROWS = 4
GROUP_DISTILL_MAX_AGE_MIN = 10
GROUP_DISTILL_POLL_SECONDS = 20
GROUP_DISTILL_LLM_TIMEOUT = 180


def _group_batch_stale(ts: str, max_age_min: int) -> bool:
    """最早一条待蒸馏消息是否已等够久;解析不了按已过期处理,尽快消化。"""
    try:
        oldest = datetime.strptime(str(ts)[:19], "%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError):
        return True
    return (datetime.now() - oldest).total_seconds() >= max_age_min * 60

# 命令触发词
CMD_START_INTERVIEW = {"开始访谈", "访谈", "继续访谈", "/interview"}
CMD_STOP_INTERVIEW = {"结束访谈", "/stop"}
CMD_PROFILE = {"我的档案", "档案", "/profile"}
CMD_UPDATE_PROFILE = {"更新画像", "/update_profile"}
CMD_EXPORT = {"导出档案", "/export"}
CMD_FORGET = {"这条不要记", "/forget"}


class AssistantCore:
    def __init__(self, llm: LLMAdapter | None = None):
        self.llm = llm or LLMAdapter()
        self.db = Database()
        # 家庭身份簿:认人(主人/家人/客人),支撑分身模式
        self.family = FamilyBook(DATA_DIR)
        # 多维表格云端镜像(FEISHU_SYNC_ENABLED 开启时生效):档案写入实时推送,
        # 启动时后台全量对账兜底;未启用时全部为空操作。
        self.syncer = BitableSyncer(self.db)
        self.store = MemoryStore(self.db, listener=self.syncer.on_change)
        self.interview = InterviewEngine(self.llm, self.store, self.db)
        if self.syncer.enabled:
            threading.Thread(target=self.syncer.reconcile_safe, daemon=True).start()
        # MCP 搜索工具(懒加载,失败则降级为无搜索模式)
        self._search_client = None
        self._tools_cache = None
        self._tools_failed = False
        # MCP 搜索类工具名集合:本轮搜索失败降级时,用来把它们从工具列表摘掉
        self._mcp_tool_names = set()
        # 本轮搜索是否已失败(每轮对话开头重置):失败后不再让模型重复调用搜索
        self._turn_search_failed = False
        self._feishu_notifier = None
        # 相册(图片索引 + 说明生成 + 检索),懒加载
        self._album = None
        # 当前通道能不能发图片:由通道启动时置 True(目前只有飞书能)。
        # 发不了图就不给模型 send_photo 工具,免得它答应了却发不出去。
        self.supports_image_reply = False
        # 本轮待发附图(线程隔离):send_photo 往里放,通道回复完取走
        self._turn = threading.local()
        # 当前正在对话的说话人(分身模式下为家人):供工具调用时识别发起者
        self._current_family: dict | None = None
        # 语义检索器:embedding 索引 + 检索;启动时后台补建缺失的 embedding
        self._retriever = MemoryRetriever(self.db)
        threading.Thread(target=self._retriever.embed_all_pending, daemon=True).start()
        # 跨实例记忆中继消费:其他实例投递来的候选记忆,走本实例完整入库管线
        threading.Thread(target=self._consume_relay_loop, daemon=True).start()
        # 群聊消息蒸馏:群消息先落库,后台攒批提炼进主人档案(没接话的发言也不丢)
        self._group_reclaimed = False
        threading.Thread(target=self._consume_group_messages_loop, daemon=True).start()
        # 会话历史:session_id -> messages。启动时从 DB 恢复最近上下文,
        # 长期记忆由档案系统承担。每条消息带 _ts(发生时间),供时间标签、
        # 断层判定与权威时间块使用;发给模型前由 _clean_msg 摘掉。
        self._sessions: Dict[str, List[dict]] = self._restore_sessions()
        # 会话日切摘要缓存:session_id -> (断层指纹, 摘要正文)
        self._summaries: Dict[str, tuple] = {}
        # L1 短期记忆:会话滚动摘要管理器,弥补 history[-6:] 的窗口截断
        self._session_mgr = SessionManager(llm=self.llm)
        self._pending: List[threading.Thread] = []

    def _restore_sessions(self) -> Dict[str, List[dict]]:
        """从 DB 恢复最近 N 轮对话,避免重启后丢上下文。

        ts 一起读出来:丢了时间戳,重启后的历史就变成一串无缝对话,
        模型分不出哪句是昨天说的——这正是时间记错的源头之一。
        """
        sessions: Dict[str, List[dict]] = {}
        rows = self.db.query(
            "SELECT session_id, role, content, ts FROM conversations"
            " WHERE recorded = 1 ORDER BY id ASC"
        )
        # 每个 session 只保留最近 SESSION_KEEP 条(比单轮窗口宽,给日切摘要留素材);
        # 与运行期的封顶保持同一个数,免得重启前后能看到的上下文不一样长。
        keep = SESSION_KEEP
        for row in rows:
            sid = row["session_id"]
            if sid not in sessions:
                sessions[sid] = []
            sessions[sid].append(
                {
                    "role": row["role"],
                    "content": row["content"],
                    "_ts": _parse_ts(row["ts"]),
                }
            )
        for sid in list(sessions.keys()):
            if len(sessions[sid]) > keep:
                sessions[sid] = sessions[sid][-keep:]
        if sessions:
            log.info("从 DB 恢复了 %d 个会话的上下文", len(sessions))
        return sessions

    def recent_replies(self, session_id: str, limit: int = 3) -> List[tuple]:
        """本会话最近 limit 条 AI 回复,按时间正序返回 (ts, content)。

        群聊判定「这条是不是在回应我」要用:飞书列表接口拿不到机器人卡片
        的正文,自己说过什么只能回看会话历史(持久化在 conversations 表,
        重启也会还原,所以不丢)。
        """
        hist = self._sessions.get(session_id) or []
        out = [
            (m.get("_ts"), m.get("content", ""))
            for m in hist
            if m.get("role") == "assistant" and m.get("content")
        ]
        return out[-limit:]

    # ---------- 对外入口 ----------

    def respond(
        self,
        session_id: str,
        user_text: str,
        sender: dict | None = None,
        images: List | None = None,
        videos: List | None = None,
        msg_time=None,
    ) -> Iterator[str]:
        """处理一轮用户输入,流式产出回复。

        sender: {"role": "owner"|"member"|"guest"|"stranger", "name": ..., "relation": ...}
        缺省视为主人(CLI/网页通道)。role=member 时进入分身模式。
        images: 随消息发来的本地图片路径列表(通道层负责下载存盘),
        图片与文字一起原生送入主模型;带图的消息不当命令解析。
        videos: 视频列表,每项 {"url": 公网URL, "fps": 抽帧密度, "name": 文件名};
        通道层负责下载存盘并上传 OSS 换签名 URL。带视频的消息同样不当命令解析。
        msg_time: 这条消息的真实到达时间(datetime / ISO 串 / epoch 毫秒)。
        语音要先转写、图片要先看图,等走到这里已经晚了几十秒;
        不传则取当下时间。落库、时间锚定、记忆提取的"对话发生时间"都用它。
        """
        text = user_text.strip()
        images = [p for p in (images or []) if p]
        videos = [v for v in (videos or []) if isinstance(v, dict) and v.get("url")]
        # 带图或带视频时走多模态对话,不走命令分发
        has_media = bool(images or videos)
        # 落库与采集用的文字表示(带媒体时附文件名标签)
        turn_text = _turn_text(text, images, videos)
        role = (sender or {}).get("role", "owner")
        # 消息到达时间:通道时钟漂移或事件重放时可能算出未来时间,一律夹到当下
        arrived = _parse_ts(msg_time) or datetime.now()
        if arrived > datetime.now():
            arrived = datetime.now()

        # 陌生人:主人尚未绑定,不做任何服务
        if role == "stranger":
            reply = (
                "你好,我还没有主人,暂时不能陪你聊天。\n"
                "请让我的主人先对我说一句「记住我是TA的名字」。"
            )
            self.store.log_conversation(session_id, "user", turn_text, ts=arrived)
            self.store.log_conversation(session_id, "assistant", reply)
            yield reply
            return

        # 客人:主人已绑定但不认识你,引导绑定,不沉淀任何记忆
        if role == "guest":
            owner = self.family.owner_name()
            reply = (
                f"你好,我是{owner}家的私人助理,还不认识你。\n"
                f"请让{owner}对我说一句「绑定家人 你的名字」,"
                "你下次再来,我就记住你了。"
            )
            self.store.log_conversation(session_id, "user", turn_text, ts=arrived)
            self.store.log_conversation(session_id, "assistant", reply)
            yield reply
            return

        # 家人:分身模式——以主人的身份与语气回应;除「这条不要记」外不走命令与访谈
        if role == "member":
            if not has_media and text in CMD_FORGET:
                yield self._member_forget(session_id, sender)
                return
            yield from self._chat(
                session_id, text, family=sender, images=images, videos=videos,
                msg_time=arrived, chat_type=(sender or {}).get("chat_type", ""),
                group_context=(sender or {}).get("group_context", "") or "",
            )
            return

        # 主人:访谈进行中,一切输入都交给访谈引擎(图片/视频只以文字标签带进去)
        if self.interview.active(session_id):
            if not has_media and text in CMD_STOP_INTERVIEW:
                yield self.interview.abort(session_id)
            else:
                yield self.interview.handle_answer(
                    session_id, text if not has_media else turn_text
                )
            return

        # 命令分发(带图片/视频的消息一律当对话处理,不当命令)
        if not has_media:
            if text in CMD_START_INTERVIEW:
                yield self.interview.start(session_id)
                return
            if text in CMD_UPDATE_PROFILE:
                yield self._update_profile()
                return
            if text in CMD_PROFILE:
                yield self._profile_report()
                return
            if text in CMD_EXPORT:
                path = self.store.export()
                yield f"档案已导出为 JSON + Markdown,位置:{path}\n这些数据永远属于你,建议定期备份到多个地方。"
                return
            if text in CMD_FORGET:
                self._mark_last_unrecorded(session_id)
                yield "好,上一轮对话已标记为不入库,也不会被沉淀进档案。"
                return

        # 常规对话
        yield from self._chat(
            session_id, text, images=images, videos=videos, msg_time=arrived,
            chat_type=(sender or {}).get("chat_type", ""),
            group_context=(sender or {}).get("group_context", "") or "",
        )

    # ---------- 常规对话 ----------

    def _chat(
        self,
        session_id: str,
        user_text: str,
        family: dict | None = None,
        images: List | None = None,
        videos: List | None = None,
        msg_time=None,
        chat_type: str = "",
        group_context: str = "",
    ) -> Iterator[str]:
        """常规对话;family 非空时为分身模式(以主人身份陪家人聊)。

        images/videos 非空时走原生多模态:图片(base64)、视频(公网 URL)与文字
        同一条 user 消息送入主模型。
        msg_time: 本轮消息的真实到达时间,缺省取当下。
        """
        self._current_family = family
        # 本轮搜索降级标记复位:上一轮的搜索失败不应影响这一轮
        self._turn_search_failed = False
        # 本轮截断标记复位:只有本轮续写用尽仍没写完才在末尾补提示
        self._reply_truncated = False
        # 上一轮的附图如果没被通道取走(比如通道不发图),这里清干净,不带到本轮
        self._turn_images = []
        arrived = _parse_ts(msg_time) or datetime.now()
        history = self._sessions.setdefault(session_id, [])
        # 上下文里只留本轮的媒体:旧轮次的 base64/签名 URL 降级成文字
        _strip_history_media(history)

        # L1 短期记忆:获取或创建当前逻辑会话(间隔 >30min 自动切新会话)
        logical_sess = self._session_mgr.get_or_create(session_id)
        l1_summary = self._session_mgr.get_summary(session_id)

        # 会话日切:隔太久的那一段不再逐条入上下文,压成纪要放到 system 尾部。
        # 既治"把昨天的待办当成今天的",也免得旧话题把新话题带跑。
        dropped, kept = self._split_session(history, arrived)
        prev_summary = self._session_summary(session_id, dropped)
        window_src = kept[-HISTORY_WINDOW:]

        system_prompt, injected = self._build_system_prompt(
            user_text, family=family, prev_summary=prev_summary, l1_summary=l1_summary,
            chat_type=chat_type, group_context=group_context,
        )
        messages = [{"role": "system", "content": system_prompt}]
        messages += _render_window(window_src, arrived)
        user_msg = {
            "role": "user",
            "content": _user_content(user_text, images, videos),
        }
        # 权威时间块贴在最后一条 user 消息尾部:这是整个上下文里离生成点
        # 最近的位置,隔着三万字符档案的 system 顶部锚点根本拗不过历史里
        # 一句过期的"现在 14:54"。history 里存的仍是干净副本。
        messages.append(
            _with_time_block(user_msg, self._time_block(arrived, window_src))
        )
        tools = self._get_tools()

        all_chunks: List[str] = []  # 累积所有轮次的文本,确保不丢失
        stopped_on_tools = False  # 收尾轮模型还在请求工具(工具已不可用)
        # 工具循环:模型要求调工具→执行→回填结果→继续生成,最多 N 轮
        for round_no in range(MAX_TOOL_ROUNDS + 1):
            content_buf: List[str] = []
            tool_calls: Dict[int, dict] = {}
            # 最后一轮是收尾轮:不用工具,只让模型基于已有上下文给出最终回答
            round_tools = tools if round_no < MAX_TOOL_ROUNDS else None
            # 本轮搜索已失败降级:摘掉搜索类工具,不让模型再调、再白等一次超时
            if round_tools and self._turn_search_failed and self._mcp_tool_names:
                round_tools = [
                    t
                    for t in round_tools
                    if t["function"]["name"] not in self._mcp_tool_names
                ] or None
            stream = self.llm.stream_raw(messages, tools=round_tools)
            for delta in stream:
                if delta.content:
                    content_buf.append(delta.content)
                    yield delta.content
                for tc in delta.tool_calls or []:
                    # 收尾轮也照记:没有工具可用,但"还在请求工具"说明这一轮
                    # 正文很可能是空的,循环结束后要据此强制补一次作答。
                    acc = tool_calls.setdefault(
                        tc.index, {"id": "", "name": "", "arguments": ""}
                    )
                    if tc.id:
                        acc["id"] = tc.id
                    if tc.function:
                        if tc.function.name:
                            acc["name"] += tc.function.name
                        if tc.function.arguments:
                            acc["arguments"] += tc.function.arguments
            # 撞 max_tokens 上限(finish_reason=length):正文停在半句话,对用户
            # 就是"回复不完整"。主对话的 LLM_MAX_TOKENS 默认已放开(0 = 不传给
            # 模型),正常不会再走到这里;万一为了防模型跑飞又配回了正整数上限,
            # 就带着已生成的正文再要一次"从截断处接着写",直到自然收尾。
            truncated = stream.finish_reason == "length"
            if truncated and tool_calls and not content_buf:
                # 工具调用请求本身被切断:参数是残缺 JSON,执行必然失败,
                # 续写也补不回来(下一轮是收尾轮、不带工具)。记日志留痕,
                # 并明确告知用户这一步没做成,别静默返回空回复。
                log.warning(
                    "工具调用请求被 max_tokens 截断,本轮丢弃 %d 个工具调用",
                    len(tool_calls),
                )
                tool_calls = {}
                truncated = False
                all_chunks.append(TOOL_TRUNCATED_NOTICE)
                yield TOOL_TRUNCATED_NOTICE
            all_chunks.extend(content_buf)
            yield from self._continue_if_truncated(
                messages, content_buf, all_chunks, truncated
            )
            if not tool_calls:
                break
            if round_tools is None:
                # 工具不可用(收尾轮,或本轮搜索失败已降级):这些调用不执行,
                # 也不再单独发一轮;交给循环结束后的强制收尾统一补正文。
                stopped_on_tools = True
                break
            # 把助手的工具调用请求追加进上下文
            messages.append(
                {
                    "role": "assistant",
                    "content": "".join(content_buf) or None,
                    "tool_calls": [
                        {
                            "id": v["id"],
                            "type": "function",
                            "function": {
                                "name": v["name"],
                                "arguments": v["arguments"],
                            },
                        }
                        for v in tool_calls.values()
                    ],
                }
            )
            for v in tool_calls.values():
                hint = {
                    "notify_feishu": "📨 正在发送飞书消息",
                    "relay_message": "📨 正在转达消息",
                    "search_photos": "📷 正在翻照片",
                    "fetch_url": "🔍 正在读取网页",
                    # 附图自己会发出来,不再往正文里插一句工具旁白
                    "send_photo": "",
                }.get(v["name"], "🔍 正在联网查证")
                if hint:
                    yield f"\n\n{hint}:{v['arguments'][:60]}…"
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": v["id"],
                        "content": self._call_tool(v["name"], v["arguments"]),
                    }
                )
            yield "\n\n"
        # 收尾轮一个字正文都没有(常见于模型还在请求工具、或纯思考空响应):
        # 通道层会把"正在联网查证"的工具旁白当成本轮有产出,用户侧就是
        # 问了不回复(2026-12-05 手机对比问题实际事故)。这里强制再要一次
        # 回答;给用户的提示必须直接、可操作,不能静默结束。
        if not "".join(content_buf).strip():
            log.warning(
                "模型未产出正文(收尾轮仍在请求工具=%s),强制收尾作答",
                stopped_on_tools,
            )
            messages.append(
                {
                    "role": "user",
                    "content": (
                        FORCED_ANSWER_PROMPT
                        + self._time_block(datetime.now(), window_src)
                    ),
                }
            )
            yield "\n\n"
            close_buf: List[str] = []
            try:
                close_stream = self.llm.stream_raw(messages, tools=None)
                for delta in close_stream:
                    if delta.content:
                        close_buf.append(delta.content)
                        yield delta.content
                all_chunks.extend(close_buf)
                yield from self._continue_if_truncated(
                    messages, close_buf, all_chunks,
                    close_stream.finish_reason == "length",
                )
            except Exception:
                log.exception("强制收尾作答失败")
            if not "".join(close_buf).strip():
                all_chunks.append(EMPTY_REPLY_NOTICE)
                yield EMPTY_REPLY_NOTICE
        # 续写轮用尽仍被截断:明确告知用户话没说完、怎么接着要,而不是静默半句
        if getattr(self, "_reply_truncated", False) and "".join(all_chunks).strip():
            all_chunks.append(TRUNCATED_NOTICE)
            yield TRUNCATED_NOTICE
        reply = "".join(all_chunks)
        finished = datetime.now()

        # 会话历史里保留多模态原样(下一轮还能追问图里、视频里的细节,旧媒体会在
        # 下一次 _chat 开头被降级);落库与采集只存文字表示。
        # 存的是不带时间块的干净副本,并各自挂上发生时间:用户行是到达时间,
        # 助手行是回复完成时间——两者能差一两分钟,下一轮算间隔时要用对。
        history.append(dict(user_msg, _ts=arrived))
        history.append({"role": "assistant", "content": reply, "_ts": finished})
        # 会话历史封顶:不封的话进程跑上几个月就能涨到几千条,每轮日切都
        # 得重扫一遭。长期记忆本来就归档案系统管,这里只留近期上下文。
        if len(history) > SESSION_KEEP:
            del history[: len(history) - SESSION_KEEP]
        turn_text = _turn_text(user_text, images, videos)
        self.store.log_conversation(session_id, "user", turn_text, ts=arrived)
        self.store.log_conversation(session_id, "assistant", reply)

        # 被动采集(F1.2) + 再固化反馈 + L1 摘要更新:后台线程执行,不阻塞对话。
        # 采集基准时间用消息到达时间,不用提取时的当下——带图、带视频那几轮
        # 中间隔了转写和看图,相对时间换算会偏。
        t = threading.Thread(
            target=self._extract_async,
            args=(turn_text, reply, family, injected, _now_label(arrived),
                  session_id, images, videos),
            daemon=True,
        )
        t.start()
        self._pending.append(t)

    def _continue_if_truncated(
        self,
        messages: List[dict],
        buf: List[str],
        all_chunks: List[str],
        truncated: bool,
    ) -> Iterator[str]:
        """正文撞 max_tokens 上限被切断时,接着截断处续写,最多 MAX_CONTINUATIONS 轮。

        这条路现在是兜底:主对话的 LLM_MAX_TOKENS 默认已改成 0(不传给模型,
        由它自己决定何时收尾),长回复不再停在半句话、表格不再停在半行。
        放开上限之前的做法是"故意收紧到 800 压时延 + 切了就接着写"
        (2026-10-09 连着四轮被切断就是那时候),现在时延改由飞书侧边生成
        边分段发送化解(见 channels/feishu._reply_streamed),不用两头凑。
        万一以后又把上限配回正整数,这里的续写依旧生效。

        - 续写轮不带工具:免得模型借续写又发起一轮搜索,把时延拉回去;
        - 临时追加的两条消息用完即弹,不污染后续工具轮的上下文;
        - 续写文本直接接在断句后面流出去,不插分隔符,读起来就是一整条;
        - 预算用完仍未收尾时置 _reply_truncated,由 _chat 在末尾补一句明示。

        buf / all_chunks 就地追加续写内容(落库、入会话历史、被动采集都靠它俩)。
        """
        self._reply_truncated = False
        for _ in range(MAX_CONTINUATIONS):
            if not truncated:
                break
            log.warning(
                "回复撞 max_tokens 上限被截断(已生成 %d 字),自动续写",
                len("".join(buf)),
            )
            messages.append({"role": "assistant", "content": "".join(buf)})
            messages.append({"role": "user", "content": CONTINUATION_PROMPT})
            cont_buf: List[str] = []
            cont = self.llm.stream_raw(messages, tools=None)
            for delta in cont:
                if delta.content:
                    cont_buf.append(delta.content)
                    yield delta.content
            # 这两条只为续写而加,弹掉,别污染后面的工具轮上下文
            del messages[-2:]
            buf.extend(cont_buf)
            all_chunks.extend(cont_buf)
            truncated = cont.finish_reason == "length"
        if truncated:
            log.warning(
                "续写 %d 轮后仍未写完,回复保持截断并提示用户", MAX_CONTINUATIONS
            )
        self._reply_truncated = truncated

    def wait_pending_extractions(self, timeout: float = 90.0):
        """等待后台采集完成(短生命周期入口如 CLI --once 使用)。"""
        for t in self._pending:
            if t.is_alive():
                t.join(timeout)
        self._pending.clear()

    def _build_system_prompt(
        self, user_text: str, family: dict | None = None, prev_summary: str = "",
        l1_summary: str = "", chat_type: str = "", group_context: str = "",
    ) -> tuple:
        """四区记忆注入,返回 (system prompt, 本轮注入的档案条目列表)。

        常驻区:核心画像 + 高重要度记忆(永不缺席)
        相关参考区:宽阈值语义检索 + 联想扩散(召回放宽、采用收严)
        兜底区:档案总量低于阈值时全量注入,否则最近 N 条
        family 非空 → 分身模式:基底人格换成分身提示词,过滤 inheritable=0 隐私条目。
        prev_summary 非空 → 会话已日切,把上一段纪要和时间纪律接在最末尾。
        l1_summary 非空 → 当前逻辑会话的滚动摘要,弥补 history[-6:] 的窗口截断。
        chat_type="group" → 群聊模式:追加群聊行为约束。
        group_context 非空 → 群聊近期发言(通道层拉取),接在 prompt 末尾供理解上下文。
        """
        parts = [FAMILY_PROMPT if family else SYSTEM_PROMPT]
        if chat_type == "group":
            parts.append(
                "\n\n## 群聊模式\n"
                "你正在一个群聊里。每条消息开头会标出说话人(如「张三: …」)。"
                "送到你面前的群消息都已经筛过一遍,默认就是在问你:"
                "直接回答,别反问「你是在叫我吗」,也别因为没被 @ 就不吭声。"
                "回复简洁直接,不要主动开启新话题,不必每次先打招呼。"
            )
        group_part = (
            "\n\n## 群聊近期发言(仅供理解上下文,不是对你的新提问,不必逐条回应)\n"
            + group_context
            if group_context
            else ""
        )
        # 时间锚点不再放在这里:开头这个位置后面要压三万多字符的档案,
        # 模型生成时根本回头看不上。规则改到末尾(_time_rules_part),
        # "现在几点"这个事实改贴到最后一条 user 消息尾部(_time_block)。
        injected: List[dict] = []
        seen: set = set()

        def allowed(rows):
            """分身模式只允许可传承(非隐私)条目。"""
            if not family:
                return rows
            return [m for m in rows if m.get("inheritable", 1)]

        def fmt(rows, with_score=False):
            """格式化并去重:已注入过的 id 不重复出现;每条带记录日期。"""
            lines = []
            for m in rows:
                if m["id"] in seen:
                    continue
                seen.add(m["id"])
                injected.append(m)
                tag = DIMENSION_NAMES.get(m["dimension"], m["dimension"])
                date = str(m.get("ts") or "")[:10]
                head = f"[{tag}|{date}]" if date else f"[{tag}]"
                line = f"- {head} {m['content']}"
                if with_score:
                    line += f" _(相关性:{m.get('_score', '?')})_"
                lines.append(line)
            return lines

        # 常驻区:核心画像
        profile = latest_profile(self.db)
        if profile:
            parts.append("\n\n## 核心画像:关于我\n" + profile)

        # 常驻区:高重要度记忆(按语义相关性筛选 top-N)
        # 实测 me 44 条/wife 122 条,全量注入占 2000~5600 字,大部分与当前 query 无关。
        # 只注入与当前话题最相关的 top-10,其余仍在 DB 里,用户问起时语义检索能捞回。
        important_all = allowed(self.store.high_importance())
        if len(important_all) > HIGH_IMPORTANCE_TOP_K and self._retriever.ready():
            # 用 search_subset 在高重要度集合内做语义检索,只取 top-N
            ids = {m["id"] for m in important_all}
            try:
                important = self._retriever.search_subset(
                    user_text.strip(), ids,
                    top_k=HIGH_IMPORTANCE_TOP_K, min_score=0.0,  # 高重要度不设最低分
                )
                # search_subset 返回的是按分数排序的,但可能少于 top_k(如果有些没 embedding)
                # 补全:把没被检索到的(无 embedding 的)按 id 顺序补到后面
                got_ids = {m["id"] for m in important}
                for m in important_all:
                    if m["id"] not in got_ids and len(important) < HIGH_IMPORTANCE_TOP_K:
                        important.append(m)
            except Exception:
                log.exception("高重要度语义筛选失败,降级为全量")
                important = important_all[:HIGH_IMPORTANCE_TOP_K]
        else:
            important = important_all
        lines = fmt(important)
        if lines:
            parts.append(
                "\n\n## 重要记忆(你最熟悉的核心背景;与当前问题确实相关时自然用上,不强行堆砌)\n"
                + "\n".join(lines)
            )

        # 兜底决策:档案总量不大时全量注入,一条不漏
        if self.store.estimate_size() <= FULL_INJECT_CHAR_LIMIT:
            lines = fmt(allowed(self.store.all_active()))
            if lines:
                parts.append(
                    "\n\n## 完整档案\n"
                    "要求:这些是背景参考,不是必须逐条体现的清单。先直接回答当前问题,"
                    "只把真正有助于回答的少数几条自然融入;沾边但非必需的忽略,"
                    "不要罗列记忆、不要借题扩展到无关的事,不必说\"我记得你说过\",回答以简洁为先。\n"
                    + "\n".join(lines)
                )
            self.store.mark_used([m["id"] for m in injected])
            size = sum(len(m["content"]) for m in injected)
            log.info(
                "记忆注入:%d 条 / %d 字符(阈值 %d,全量模式)",
                len(injected),
                size,
                FULL_INJECT_CHAR_LIMIT,
            )
            # 时间纪律必须接在档案之后:这里是 prompt 最末尾,再往后就是对话
            return "\n".join(
            parts + [group_part, _l1_summary_part(l1_summary), _time_rules_part(prev_summary)]
        ), injected

        # 相关参考区:宽阈值语义检索 + 联想扩散
        related = []
        query = user_text.strip()
        if len(query) > 2 and self._retriever.ready():
            try:
                related = allowed(self._retriever.search_associative(query))
            except Exception:
                log.exception("语义检索失败,降级为 recency")
        lines = fmt(related, with_score=True)
        if lines:
            parts.append(
                "\n\n## 与当前话题可能相关的记忆\n"
                "注意:以下记忆与当前话题的关联有强有弱,有的只是轻微沾边。"
                "请先自行判断每条与当前对话的关联程度:只有确实相关且对回答有帮助的,"
                "才自然运用于回复;关联微弱或不确定的,忽略即可,不要提及、不要臆测。\n"
                + "\n".join(lines)
            )

        # 兜底区:最近新增(语义检索可能漏掉刚入库的条目)
        lines = fmt(allowed(self.store.recent(limit=RECENT_FALLBACK)))
        if lines:
            parts.append("\n\n## 最近新增的记忆\n" + "\n".join(lines))

        self.store.mark_used([m["id"] for m in injected])
        size = sum(len(m["content"]) for m in injected)
        log.info(
            "记忆注入:%d 条 / %d 字符(阈值 %d,%s)",
            len(injected),
            size,
            FULL_INJECT_CHAR_LIMIT,
            "全量模式" if self.store.estimate_size() <= FULL_INJECT_CHAR_LIMIT else "分层模式",
        )
        return "\n".join(
            parts + [group_part, _l1_summary_part(l1_summary), _time_rules_part(prev_summary)]
        ), injected

    # ---------- 时间感知:日切与权威时间块 ----------

    def _time_block(self, now: datetime, window: List[dict]) -> str:
        """贴在最后一条 user 消息尾部的权威时间块。

        干三件事:①给出"现在"的绝对时间;②把"跨了多久、跨了几天"用代码算好
        写在明面上——模型口算时长已经错过两次(10-01 把 30 小时说成 40 小时、
        10-08 的"现在 14:54"隔天被原样复读);③重申旧回复里的时间已过期。
        """
        lines = [f"现在:{_now_label(now)}"]
        last_user = next(
            (m for m in reversed(window) if m.get("role") == "user" and m.get("_ts")),
            None,
        )
        if last_user:
            when = last_user["_ts"]
            lines.append(
                f"对方上一条消息:{_now_label(when)},距今 "
                f"{_gap_label((now - when).total_seconds())}"
                f"{_cross_day_note(when, now)}"
            )
        last_ai = next(
            (
                m
                for m in reversed(window)
                if m.get("role") == "assistant" and m.get("_ts")
            ),
            None,
        )
        if last_ai:
            when = last_ai["_ts"]
            lines.append(
                f"你上一次回复:{_now_label(when)},距今 "
                f"{_gap_label((now - when).total_seconds())}"
                f"{_cross_day_note(when, now)}"
                "——那一次说的\"现在几点/今天/今晚\"都是当时,已过期"
            )
        first = next((m for m in window if m.get("_ts")), None)
        if first:
            lines.append(
                f"本段对话最早一条:{_now_label(first['_ts'])},距今 "
                f"{_gap_label((now - first['_ts']).total_seconds())}"
            )
        lines.append(
            "【时间使用规则】当前时间只认上面这些行;过了多久、第几天、还剩几天"
            "也只用上面算好的数字,不要自己推算,更不要沿用历史消息里的时间。"
            "上面没给的就是不确定,如实说不确定。这块是给你看的,别在回复里提及。"
        )
        return "\n\n【系统时间】\n" + "\n".join(lines)

    def _split_session(self, history: List[dict], now: datetime) -> tuple:
        """按时间断层把历史切成 (上一段, 本段)。

        两种断层:
        ① 历史内部的间隔——一天里聊了好几段,只切最靠后那个,不把正聊着的
           这段切开;但切完还得给本段留够 DAY_CUT_TAIL 条,否则宁可不切
           (切点不能从断层上挖下来,那就变成在一段完整对话里乱切了);
        ② 整段历史与当下的间隔——隔了一夜才重新开口时,断层在历史末尾与 now
           之间,只看历史内部是发现不了的。这种情况全切,没有"正在聊的
           上下文"要保护。
        上一段少于 DAY_CUT_MIN_DROP 条不值得摘要,原样留在窗口里。
        """
        if len(history) < DAY_CUT_MIN_DROP:
            return [], history
        threshold = DAY_CUT_HOURS * 3600
        cut = 0
        for i in range(1, len(history)):
            prev = history[i - 1].get("_ts")
            cur = history[i].get("_ts")
            if not prev or not cur:
                continue
            if (cur - prev).total_seconds() < threshold:
                continue
            if len(history) - i >= DAY_CUT_TAIL:
                cut = i
        last_ts = history[-1].get("_ts")
        if last_ts and (now - last_ts).total_seconds() >= threshold:
            cut = len(history)
        if not cut:
            return [], history
        return history[:cut], history[cut:]

    def _session_summary(self, session_id: str, dropped: List[dict]) -> str:
        """把切掉的上一段对话压成纪要;按断层指纹缓存。

        缓存是必须的:同一个断层在后续每一轮都会被重新切出来,不缓存等于每轮
        多打一次 LLM。指纹取 (条数, 最后一条时间),只在断层边界真的变了才重算。
        生成失败返回空串,退化成"不带纪要的日切",不影响正常回复。
        """
        if not dropped:
            return ""
        stamps = [m["_ts"] for m in dropped if m.get("_ts")]
        key = (len(dropped), str(stamps[-1]) if stamps else "")
        cached = self._summaries.get(session_id)
        if cached and cached[0] == key:
            return cached[1]
        text = self._summarize_segment(dropped)
        self._summaries[session_id] = (key, text)
        return text

    def _summarize_segment(self, segment: List[dict]) -> str:
        """调 LLM 把一段旧对话压成 ≤200 字纪要,时间一律写绝对日期。

        输入必须封顶:进程长时间不重启时,"上一段"可能横跨几个月几百条,
        全塞进去一次就能把请求撑爆。只取靠断层那一头(模型真正需要的是
        "刚刚聊的那段"),再按总字数从最旧的一头丢。
        """
        omitted = 0
        if len(segment) > SUMMARY_MAX_MESSAGES:
            omitted = len(segment) - SUMMARY_MAX_MESSAGES
            segment = segment[-SUMMARY_MAX_MESSAGES:]
        lines = []
        for m in segment:
            who = "我" if m.get("role") == "user" else "助理"
            content = m.get("content")
            if isinstance(content, list):
                content = " ".join(
                    str(p.get("text") or "")
                    for p in content
                    if isinstance(p, dict)
                )
            content = " ".join(str(content or "").split())
            if len(content) > 300:
                content = content[:300] + "…"
            if not content:
                continue
            when = m.get("_ts")
            stamp = when.strftime("%m-%d %H:%M") if when else ""
            lines.append(f"[{stamp}] {who}:{content}" if stamp else f"{who}:{content}")
        # 预算把拼接用的换行也算上:这个上限就是为了封住请求体积,得按真发出去的那份算
        while lines and sum(len(x) + 1 for x in lines) > SUMMARY_INPUT_CHAR_LIMIT:
            omitted += 1
            lines.pop(0)
        if not lines:
            return ""
        stamps = [m["_ts"] for m in segment if m.get("_ts")]
        span = (
            f"{stamps[0].strftime('%Y-%m-%d %H:%M')} 至 {stamps[-1].strftime('%Y-%m-%d %H:%M')}"
            if stamps
            else "未知"
        )
        omit_note = (
            f"(这一段前面还有 {omitted} 条更早的消息没给你,纪要里不必提及它们)\n"
            if omitted
            else ""
        )
        prompt = (
            "把下面这段【已经结束】的对话压成不超过 200 字的纪要。\n"
            "要求:①凡涉及时间一律写绝对日期(如 10 月 8 日),不许出现"
            "\"今天/昨天/刚才/现在\";②列出当时提到但还没办完的事和约定的时间;"
            "③只陈述事实,不评价、不建议、不抒怀;④直接输出纪要正文。\n"
            f"{omit_note}对话时间范围:{span}\n\n" + "\n".join(lines)
        )
        try:
            out = self.llm.chat(
                [
                    {"role": "system", "content": "你是对话纪要助手,只做压缩,不发挥。"},
                    {"role": "user", "content": prompt},
                ]
            )
        except Exception:  # noqa: BLE001
            log.exception("上一段对话纪要生成失败,本轮退化为不带纪要")
            return ""
        out = " ".join(str(out or "").split())
        if len(out) > SUMMARY_CHAR_LIMIT:
            out = out[:SUMMARY_CHAR_LIMIT] + "…"
        return out

    # ---------- 工具(MCP + 内部) ----------

    def _internal_tools(self) -> List[dict]:
        """内部工具定义(不走 MCP,由 _call_tool 直接执行)。"""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search_photos",
                    "description": (
                        "检索照片档案:收到过的图片都存了原件并建了索引"
                        "(画面说明、时间、发送者)。当用户问「有没有…的照片」"
                        "「我小时候长什么样」「那张截图还在吗」之类时使用。"
                        "返回候选照片的文件名与画面说明;要把图发给用户,"
                        "再用 send_photo 传回文件名。"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": (
                                    "用自然语言描述要找的照片,如「孩子小时候的照片」"
                                ),
                            },
                            "limit": {
                                "type": "integer",
                                "description": "最多返回几张,默认 5,上限 10",
                            },
                        },
                        "required": ["query"],
                    },
                },
            }
        ]
        # 网页正文抓取:配合联网搜索深读某条结果的详情(不走 MCP,本地 httpx 实现)
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "fetch_url",
                    "description": (
                        "抓取指定网页并提取正文文本,用于深入阅读某条搜索结果的详情。"
                        "url 必须是完整链接(以 https:// 开头)。"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {
                                "type": "string",
                                "description": "要读取的网页完整 URL",
                            }
                        },
                        "required": ["url"],
                    },
                },
            }
        )
        # 附图只在能发图的通道上开放:否则模型会说"发给你了"而实际什么也没发
        if self.supports_image_reply:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "send_photo",
                        "description": (
                            "把照片档案里的一张原图作为附图发给当前对话的人,"
                            "附图会在这条回复的文字之后发出。"
                            "filename 必须原样使用 search_photos 返回的文件名,不要自己拼造。"
                            f"一条回复最多附 {MAX_PHOTOS_PER_REPLY} 张。"
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "filename": {
                                    "type": "string",
                                    "description": "照片文件名(来自 search_photos 结果)",
                                }
                            },
                            "required": ["filename"],
                        },
                    },
                }
            )
        try:
            from assistant.config import FeishuConfig

            cfg = FeishuConfig()
            if cfg.app_id and cfg.app_secret:
                tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": "notify_feishu",
                            "description": (
                                "主动向主人的飞书发送一条消息(飞书机器人单聊)。"
                                "当主人要求通知、转发、发送内容到飞书时使用。"
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "content": {
                                        "type": "string",
                                        "description": "要发送到飞书的消息正文",
                                    }
                                },
                                "required": ["content"],
                            },
                        },
                    }
                )
                # 跨实例主动转达:把消息交给对方实例的助理送达,并拿到送达回执
                book = self.family._read()  # noqa: SLF001(个人项目从简)
                targets = [m.get("name", "") for m in (book.get("members") or []) if m.get("name")]
                owner_name = (book.get("owner") or {}).get("name", "")
                if owner_name:
                    # 家人来聊天时(分身模式)可以向本实例主人转达,主人本人也是可转达对象
                    targets.append(owner_name)
                tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": "relay_message",
                            "description": (
                                "跨实例转达:把一条消息转交给某位家人的助理,由TA的助理"
                                "送达给本人,送达后你会收到回执,再向发起者同步结果。"
                                "当用户要求「转达/转告/告诉某某」时使用。"
                                "content 请用发起者的口吻写完整的话,送达时会标注是转达。"
                                f"当前可转达对象:{'、'.join(targets) or '暂无'}"
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "to": {
                                        "type": "string",
                                        "description": "接收人姓名(家人)",
                                    },
                                    "content": {
                                        "type": "string",
                                        "description": "要转达的消息正文",
                                    },
                                },
                                "required": ["to", "content"],
                            },
                        },
                    }
                )
        except Exception:  # noqa: BLE001
            log.exception("加载内部工具失败")
        return tools

    def _get_tools(self):
        """懒加载工具列表 = 内部工具 + MCP 工具;任何环节失败都降级。"""
        if self._tools_cache is not None:
            return self._tools_cache
        if self._tools_failed:
            return None
        tools = self._internal_tools()
        try:
            from assistant.tools.search_client import get_search_client

            client = get_search_client()
            mcp_tools = client.openai_tools()
            if mcp_tools:
                self._search_client = client
                self._mcp_tool_names = {
                    t["function"]["name"] for t in mcp_tools
                }
                tools += mcp_tools
        except Exception:
            log.exception("MCP 搜索服务不可用,降级为无搜索模式")
        if not tools:
            self._tools_failed = True
            return None
        self._tools_cache = tools
        return tools

    def _call_tool(self, name: str, arguments: str) -> str:
        """执行工具调用;失败时把错误作为结果回填,让模型自行应对。"""
        try:
            args = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            args = {}
        # 内部工具
        if name == "notify_feishu":
            return self._notify_feishu(str(args.get("content", "")).strip())
        if name == "relay_message":
            return self._relay_message(
                str(args.get("to", "")).strip(),
                str(args.get("content", "")).strip(),
            )
        if name == "search_photos":
            return self._search_photos(
                str(args.get("query", "")).strip(), args.get("limit")
            )
        if name == "send_photo":
            return self._send_photo(str(args.get("filename", "")).strip())
        if name == "fetch_url":
            return self._fetch_url(str(args.get("url", "")).strip())
        # MCP 工具
        if self._search_client is None:
            return f"工具调用失败:未知工具 {name}"
        try:
            return self._search_client.call(name, args)
        except Exception as e:  # noqa: BLE001
            log.exception("工具 %s 调用失败", name)
            # 本轮标记搜索降级:工具循环据此摘掉搜索工具,避免模型重复调用再等一次超时
            self._turn_search_failed = True
            return (
                f"工具调用失败:{e}。联网搜索暂时不可用,请基于已有知识直接回答,"
                "不要再重复调用搜索工具。"
            )

    def _fetch_url(self, url: str) -> str:
        """抓取网页正文(去标签);失败时返回错误串,交给模型应对。"""
        if not url:
            return "工具调用失败:fetch_url 缺少 url 参数"
        import re

        import httpx

        try:
            resp = httpx.get(
                url,
                follow_redirects=True,
                timeout=15,
                headers={"User-Agent": "Mozilla/5.0 (compatible; soul-assistant)"},
            )
            resp.raise_for_status()
        except Exception as e:  # noqa: BLE001
            log.exception("fetch_url 抓取失败: %s", url)
            return f"工具调用失败:网页抓取失败({e})"
        html = resp.text
        html = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", html)
        text = re.sub(r"(?s)<[^>]+>", " ", html)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > MAX_FETCH_CHARS:
            text = text[:MAX_FETCH_CHARS] + "\n(内容过长已截断)"
        return text or "页面没有可提取的正文。"

    # ---------- 相册(图片检索与附图) ----------

    @property
    def album(self) -> PhotoAlbum:
        """相册懒加载;通道层也用它给新入库的图片补写说明。"""
        if self._album is None:
            self._album = PhotoAlbum(self.db, self.store, self._retriever)
        return self._album

    def take_pending_images(self) -> List:
        """取走并清空本轮待发附图(支持发图的通道在文字回复后调用)。"""
        buf = getattr(self._turn, "images", None) or []
        self._turn.images = []
        return list(buf)

    def _pending_images(self) -> List:
        buf = getattr(self._turn, "images", None)
        if buf is None:
            buf = []
            self._turn.images = buf
        return buf

    def _search_photos(self, query: str, limit) -> str:
        """search_photos 工具:在相册里找图,返回可读的候选清单。

        分身模式下只找得出对家人开放的照片(标了隐私的不召回也不告知)。
        """
        if not query:
            return "检索失败:请说明要找什么样的照片。"
        try:
            n = max(1, min(int(limit or 5), 10))
        except (TypeError, ValueError):
            n = 5
        try:
            hits = self.album.search(query, limit=n, family=bool(self._current_family))
        except Exception:  # noqa: BLE001
            log.exception("相册检索失败")
            return "照片检索失败,请稍后再试。"
        if not hits:
            return (
                "照片档案里没找到相关的图片。如实告诉对方没找着,"
                "不要描述任何不存在的照片。"
            )
        lines = [
            f"相册里按相似度取出 {len(hits)} 张候选。相似度高不等于真的相关"
            "(相册条目少,分数拉不开差距),请对着画面说明自己判断:"
        ]
        for h in hits:
            when = (h.get("timestamp") or "")[:16] or "时间不详"
            who = h.get("sender_name") or "未知"
            caption = " ".join((h.get("caption") or "").split())
            if len(caption) > 200:
                caption = caption[:200] + "…"
            lines.append(
                f"- filename={h['filename']}｜时间={when}｜发送者={who}｜画面={caption}"
            )
        if self.supports_image_reply:
            lines.append(
                "对得上就用 send_photo 传 filename 发出去;一张都对不上就说没找着,"
                "不要硬发不相干的图,也不要编造画面。"
            )
        else:
            # 发不了图的渠道没给 send_photo 工具,这里得说清楚,否则模型会
            # 答应"发给你"却根本没发
            lines.append(
                "当前这个渠道发不了图片,只能照着画面说明用文字讲给对方;"
                "一张都对不上就说没找着,不要编造画面。"
            )
        return "\n".join(lines)

    def _send_photo(self, filename: str) -> str:
        """send_photo 工具:把一张照片挂到本轮待发附图里,由通道在回复后发出。

        校验全在这儿做完(原件在不在、分身模式下能不能给家人看、张数上限),
        通道只管上传发送;模型给的文件名一律当不可信输入。
        """
        if not self.supports_image_reply:
            return "发送失败:当前通道发不了图片,请把画面内容用文字讲给对方。"
        try:
            info = self.album.get(filename, family=bool(self._current_family))
        except Exception:  # noqa: BLE001
            log.exception("相册取图失败")
            return "发送失败:读照片档案时出了点问题。"
        if info is None:
            return (
                f"发送失败:照片档案里没有 {filename or '(空文件名)'} 这张。"
                "先用 search_photos 拿到真实文件名,不要自己拼造。"
            )
        buf = self._pending_images()
        path = resolve_photo(info["filename"])
        if path in buf:
            return "这张已经在本条回复的附图里了,不用重复发。"
        if len(buf) >= MAX_PHOTOS_PER_REPLY:
            return (
                f"发送失败:一条回复最多附 {MAX_PHOTOS_PER_REPLY} 张照片,这张没有发出。"
            )
        buf.append(path)
        log.info("已挂入本轮附图: %s", info["filename"])
        return (
            f"已加入附图:{info['filename']}(会在这条回复的文字之后发出)。"
            "正文里自然地提一句就行,不要念文件名。"
        )

    def _get_notifier(self):
        """懒加载飞书推送器(任何进程可用)。"""
        if self._feishu_notifier is None:
            from assistant.channels.feishu import FeishuNotifier

            self._feishu_notifier = FeishuNotifier(self.db)
        return self._feishu_notifier

    def _notify_feishu(self, content: str) -> str:
        """跨通道主动触达:向主人的飞书推送消息。"""
        if not content:
            return "发送失败:消息内容为空。"
        try:
            return self._get_notifier().send(content)
        except Exception as e:  # noqa: BLE001
            log.exception("飞书推送失败")
            return f"发送失败:{e}"

    def _relay_message(self, to: str, content: str) -> str:
        """跨实例主动转达:把消息投递到接收人自己实例的中转箱,
        由对方的助理送达本人并回执;回执到达后向发起者同步结果。"""
        if not to or not content:
            return "转达失败:接收人或消息内容为空。"

        data = self.family._read()  # noqa: SLF001(个人项目从简)
        owner = data.get("owner") or {}

        # 接收人是本实例主人(家人在分身模式里要求转告主人):直接推送,无需跨实例
        if owner.get("name") and (to == owner["name"] or to in owner["name"] or owner["name"] in to):
            requester_name = (self._current_family or {}).get("name") or "家人"
            result = self._notify_feishu(f"📮 {requester_name}托我转告你:\n\n{content}")
            if result.startswith("已成功发送"):
                # 转达内容留档:家人→主人,记入本实例(family_relay 保留主观视角语义)
                self._log_relay_memory(
                    f"{requester_name}通过TA的助理向用户转达:{content}",
                    source="family_relay",
                )
                return f"已直接发送到主人的飞书:{result}"
            return f"转达失败:{result}"

        # 在身份簿里找接收人(容忍语音转写的同音字误差:双向包含匹配)
        member = None
        for m in data.get("members") or []:
            name = m.get("name", "")
            if name and (to == name or to in name or name in to):
                member = m
                break
        if member is None:
            return f"转达失败:我不认识「{to}」,请确认TA的名字(已绑定家人可在家庭身份簿中查看)。"

        union_id = member.get("union_id", "") or ""
        target = find_sibling_instance_by_owner(union_id, exclude=INSTANCE)
        if not target:
            return (
                f"转达失败:{member['name']}还没有自己的助理实例,"
                "消息交不出去。你可以把内容复制后手动发给TA。"
            )

        msg_id = f"{INSTANCE}-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}"
        now_iso = datetime.now().isoformat(timespec="seconds")
        envelope = {
            "kind": "message",
            "id": msg_id,
            "ts": now_iso,
            "source_instance": INSTANCE,
            "from": {"name": (self._current_family or {}).get("name") or owner.get("name", "")},
            "to": {"name": member["name"], "union_id": union_id},
            "content": content,
        }
        if not append_entry(target, envelope):
            return "转达失败:写入中转箱失败,请稍后重试。"

        # 发件箱记录:回执到达时按 id 找到发起者同步结果
        requester = self._current_family or {"role": "owner", "name": owner.get("name", "")}
        add_outbox(
            {
                "id": msg_id,
                "ts": now_iso,
                "target_instance": target,
                "to_name": member["name"],
                "content": content,
                "requester": {
                    "role": "member" if self._current_family else "owner",
                    "name": requester.get("name", ""),
                    "open_id": requester.get("open_id", ""),
                },
                "status": "pending",
            }
        )
        log.info("主动转达已投递: %s → 实例 %s(%s)", msg_id, target, member["name"])
        # 转达内容留档:发起侧也记一条,双方实例都有据可查
        if self._current_family:
            # 家人发起转告另一位家人:以 family_relay 保留主观视角
            self._log_relay_memory(
                f"{(self._current_family or {}).get('name') or '家人'}通过助理"
                f"向{member['name']}转达:{content}",
                source="family_relay",
            )
        else:
            self._log_relay_memory(
                f"用户通过助理向{member['name']}转达:{content}",
                source="daily",
            )
        return (
            f"已把消息交给{member['name']}的助理(实例 {target}),"
            "TA的助理会尽快念给TA听;送达后我会收到回执并向发起者同步结果。"
        )

    def _log_relay_memory(self, content: str, source: str):
        """转达内容留档:后台走完整入库管线(去重/合并/embedding),不阻塞工具返回。"""
        item = {
            "content": content,
            "dimension": "fact",
            "emotion": "",
            "confidence": 0.9,
            "importance": 1,
            "memory_type": "episode",
        }
        t = threading.Thread(
            target=self._write_candidates_safe,
            args=([item], source),
            daemon=True,
        )
        t.start()
        self._pending.append(t)

    def _write_candidates_safe(self, items: List[dict], source: str):
        try:
            self._write_candidates(items, source=source)
        except Exception:
            log.exception("转达内容落记忆失败")

    def _extract_async(
        self,
        user_text: str,
        reply: str,
        family: dict | None = None,
        injected: List[dict] | None = None,
        now_label: str | None = None,
        session_id: str | None = None,
        images: List | None = None,
        videos: List | None = None,
    ):
        # L1 短期记忆更新:轮次计数 + 必要时触发摘要压缩(用 flash,不阻塞)
        if session_id:
            try:
                self._session_mgr.on_turn_end(
                    session_id, user_text, reply, images=images, videos=videos
                )
            except Exception:
                log.exception("L1 会话摘要更新失败")

        # 采集基准时间用消息到达时间,不用提取时的当下:带图、带视频那几轮
        # 中间隔着转写和看图,提取时刻可能已经晚了好几分钟,相对时间会换算偏。
        now_label = now_label or _now_label()
        if family:
            # 分身模式:说话人是家人,逐条判定归属后分流,避免把家人的话误记成主人的档案
            owner = self.family.owner_name()
            name = family.get("name") or "家人"
            relation = family.get("relation") or "家人"
            dialogue = (
                f"背景:这是{owner}的数字分身与{name}({owner}的{relation})的对话。\n"
                f"{name}:{user_text}\n{owner}的数字分身:{reply}"
            )
            try:
                fam_items = extract_family_memories(
                    self.llm, dialogue, speaker_name=name, owner_name=owner,
                    now=now_label,
                )
            except Exception:
                log.exception("分身模式被动采集失败")
                fam_items = []
            self._route_family_items(fam_items, family)
        else:
            dialogue = f"用户:{user_text}\n助理:{reply}"
            try:
                items = extract_memories(self.llm, dialogue, now=now_label)
            except Exception:
                log.exception("被动采集失败")
                items = []

            # 经验方案卡:只在主人模式下采集(分身模式不沉淀主人的经验)
            try:
                solutions = extract_solutions(self.llm, user_text, reply)
            except Exception:
                log.exception("方案卡提炼失败")
                solutions = []
            if solutions:
                items = items + solutions
                log.info("方案卡提炼出 %d 条候选", len(solutions))

            if items:
                self._write_candidates(items)

        # 再固化反馈:用户确认过的记忆加固,纠正过的削弱
        if injected:
            try:
                feedback = reconsolidate_feedback(self.llm, injected, dialogue)
            except Exception:
                log.exception("再固化反馈失败")
                feedback = []
            for fb in feedback:
                mid = fb["memory_id"]
                row = next((m for m in injected if m["id"] == mid), None)
                is_solution = bool(row) and row.get("dimension") == "solution"
                if fb["signal"] == "confirm":
                    self.store.adjust_strength(mid, STRENGTH_BOOST)
                    if is_solution:
                        # 验证闭环:用户确认方案有效 → 标记已验证,提为高重要度
                        self.store.set_solution_status(mid, "verified")
                        log.info("再固化:方案卡 %s 被验证有效", mid)
                    else:
                        log.info("再固化:记忆 %s 被确认,加固", mid)
                else:
                    self.store.adjust_strength(mid, -STRENGTH_PENALTY)
                    if is_solution:
                        # 方案被用户反馈无效 → 标记 failed,避免将来再推荐
                        self.store.set_solution_status(mid, "failed")
                        log.info(
                            "再固化:方案卡 %s 被反馈无效(%s)",
                            mid,
                            fb.get("note", ""),
                        )
                    else:
                        log.info(
                            "再固化:记忆 %s 被纠正,削弱(%s)",
                            mid,
                            fb.get("note", ""),
                        )

        # L1→L2 会话级蒸馏:把已归档的逻辑会话摘要提炼进长期记忆
        # 触发时机:会话间隔 >30min 切新会话时,旧会话被归档
        # 与每轮采集(路径A)互补:路径A抓单轮新信息,路径B抓跨轮次稳定认知
        if session_id:
            self._distill_archived_sessions(session_id, now_label)

    def _distill_archived_sessions(self, session_id: str, now_label: str) -> None:
        """L1→L2 会话级蒸馏:把已归档的逻辑会话摘要提炼进长期记忆。

        与每轮采集(路径A)互补:
        - 路径A(每轮):抓单轮新信息,秒级入库
        - 路径B(会话级):抓跨轮次稳定认知,分钟级入库

        触发时机:会话间隔 >30min 切新会话时,旧会话被归档并蒸馏。
        输入:完整的 L1 滚动摘要(已压缩到 400 字以内)
        输出:1~5 条候选档案,走 deduplicate → upsert → embed 管线
        source 标记为 'session_distill',与日常采集区分。
        """
        archived = self._session_mgr.pop_archived_for_distill(session_id)
        if not archived:
            return

        for sess in archived:
            if not sess.summary:
                continue
            # 构建蒸馏输入:把 L1 摘要当作"一段已结束的对话"送入 extract_memories
            dialogue = f"【本次会话摘要】\n{sess.summary}"
            try:
                items = extract_memories(self.llm, dialogue, now=now_label)
            except Exception:
                log.exception("会话级蒸馏提炼失败: logical=%s", sess.logical_id)
                continue

            if not items:
                continue

            # 标记来源为 session_distill,与日常采集区分
            for it in items:
                it["source"] = "session_distill"
                # 会话级蒸馏出的认知通常是跨轮次的稳定模式,提升重要度
                # 但不过度:只把 importance=0 的提到 1,已经是 1/2 的不动
                if it.get("importance", 0) == 0:
                    it["importance"] = 1

            log.info(
                "会话级蒸馏: logical=%s turns=%d → %d 条候选",
                sess.logical_id, sess.turn_count, len(items),
            )
            self._write_candidates(items)

    def _route_family_items(self, items: List[dict], family: dict):
        """分身模式采集结果按归属分流:

        - 关于说话人自己 → 中继到 TA 自己实例的记忆库(TA 没有自己的实例时回落本地);
        - 关于主人 → 双写:本地存"TA觉得你…",同时把"TA觉得<主人>…"视角
          中继到对方库;两侧均以 source=family_relay 保留"TA 的主观视角"语义。
        """
        if not items:
            return
        speaker_items: List[dict] = []
        local_items: List[dict] = []
        for it in items:
            subject = str(it.get("subject", "")).strip().lower()
            content = str(it.get("content", "")).strip()
            if not content:
                continue
            clean = {k: v for k, v in it.items() if k not in ("content_for_owner", "subject")}
            if subject == "owner":
                for_owner = str(it.get("content_for_owner") or content).strip()
                local_items.append({**clean, "content": for_owner})
                speaker_items.append(clean)
            elif subject == "speaker":
                speaker_items.append(clean)
            # 归属为第三方/无法识别的条目:不沉淀

        if local_items:
            self._write_candidates(local_items, source="family_relay")
        if not speaker_items:
            return

        union_id = family.get("union_id", "") or ""
        target = find_sibling_instance_by_owner(union_id, exclude=INSTANCE)
        if not target:
            # 家人没有自己的实例:回落旧行为,存当前实例
            self._write_candidates(speaker_items)
            return
        entry = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "source_instance": INSTANCE,
            "speaker": {
                "name": family.get("name", ""),
                "relation": family.get("relation", ""),
                "union_id": union_id,
            },
            "items": [
                {
                    "content": i["content"],
                    "dimension": i.get("dimension", "other"),
                    "emotion": i.get("emotion", ""),
                    "confidence": float(i.get("confidence", 0.8) or 0.8),
                    "importance": i.get("importance", 1),
                    "memory_type": i.get("memory_type", "semantic"),
                }
                for i in speaker_items
            ],
        }
        if append_entry(target, entry):
            log.info(
                "记忆中继:已投递 %d 条到实例 %s(%s)",
                len(speaker_items),
                target,
                entry["speaker"]["name"],
            )

    # ---------- 群聊消息蒸馏 ----------

    def _reclaim_stuck_group_messages(self):
        """启动时把上次进程崩溃卡在"蒸馏中"的消息放回待蒸馏。"""
        try:
            self.db.execute("UPDATE group_messages SET state = 0 WHERE state = 2")
        except Exception:
            log.exception("回收群消息蒸馏状态失败")

    def _consume_group_messages_loop(self):
        """周期性把暂存的群消息批量蒸馏进主人档案。"""
        while True:
            try:
                self._distill_group_messages_once()
            except Exception:
                log.exception("群消息蒸馏失败")
            time.sleep(GROUP_DISTILL_POLL_SECONDS)

    def _distill_group_messages_once(self):
        """按群聚合待蒸馏消息,攒够批量或等够久就提炼一次。

        进程级文件锁保证同一实例同一时刻只有一个进程在蒸馏:飞书与 web
        两个进程共用一个库,并发不只抢同一批,还会一起打满后台模型配额。
        锁内先回收上次崩溃卡在"蒸馏中"的消息(此时不存在别的处理者,回滚安全)。
        """
        lock = self._acquire_distill_lock()
        if lock is None:
            return
        try:
            if not self._group_reclaimed:
                self._reclaim_stuck_group_messages()
                self._group_reclaimed = True
            self._distill_group_rows_once()
        finally:
            self._release_distill_lock(lock)

    def _acquire_distill_lock(self):
        """尝试拿群蒸馏的跨进程锁;返回锁句柄,None 表示别的进程在处理。"""
        try:
            import msvcrt
        except ImportError:
            return True
        path = DATA_DIR / ".group_distill.lock"
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(path, "a+b")
        try:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            return handle
        except OSError:
            handle.close()
            return None

    @staticmethod
    def _release_distill_lock(lock) -> None:
        if not lock or lock is True:
            return
        try:
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        finally:
            lock.close()

    def _distill_group_rows_once(self):
        rows = self.db.query(
            "SELECT id, chat_id, sender_name, sender_open_id, sender_union_id,"
            " content, ts FROM group_messages WHERE state = 0"
            " ORDER BY id ASC LIMIT ?",
            (GROUP_DISTILL_MAX_ROWS * 4,),
        )
        if not rows:
            return
        by_chat: Dict[str, list] = {}
        for row in rows:
            by_chat.setdefault(row["chat_id"], []).append(row)
        for chat_id, batch in by_chat.items():
            batch = batch[:GROUP_DISTILL_MAX_ROWS]
            ready = len(batch) >= GROUP_DISTILL_BATCH or _group_batch_stale(
                batch[0]["ts"], GROUP_DISTILL_MAX_AGE_MIN
            )
            if not ready:
                continue
            ids = [r["id"] for r in batch]
            if not self._claim_group_rows(ids):
                continue
            try:
                self._distill_group_chat(chat_id, batch)
            except Exception:
                log.exception("群聊 %s 蒸馏失败,消息放回待蒸馏", chat_id)
                self._set_group_rows(ids, 0)
                continue
            self._set_group_rows(ids, 1)

    def _claim_group_rows(self, ids: List[int]) -> bool:
        """认领一批消息(state 0→2);返回 False 说明别的进程已抢先处理。"""
        placeholders = ",".join("?" for _ in ids)
        cur = self.db.execute(
            f"UPDATE group_messages SET state = 2"
            f" WHERE id IN ({placeholders}) AND state = 0",
            tuple(ids),
        )
        return cur.rowcount > 0

    def _set_group_rows(self, ids: List[int], state: int) -> None:
        placeholders = ",".join("?" for _ in ids)
        self.db.execute(
            f"UPDATE group_messages SET state = ? WHERE id IN ({placeholders})",
            tuple([state] + ids),
        )

    def _distill_group_chat(self, chat_id: str, rows: list) -> None:
        """把一群的暂存消息拼成记录,提炼后写入主人档案(source=group_chat)。"""
        log.info("群聊蒸馏开始: chat=%s 消息 %d 条", chat_id, len(rows))
        lines = []
        for row in rows:
            role, _ = self.family.resolve(
                row.get("sender_union_id") or "", row.get("sender_open_id") or ""
            )
            tag = "[主人] " if role == "owner" else ""
            name = row.get("sender_name") or "群友"
            stamp = str(row.get("ts") or "")[5:16]
            lines.append(f"[{stamp}] {tag}{name}: {row['content']}")
        items = extract_group_memories(self.llm, "\n".join(lines), now=_now_label())
        if items is None:
            raise RuntimeError("群聊提炼调用失败")
        if not items:
            log.info("群聊蒸馏: chat=%s 消息 %d 条 → 无新信息", chat_id, len(rows))
            return
        self._write_candidates(
            items, source="group_chat", timeout=GROUP_DISTILL_LLM_TIMEOUT
        )
        log.info(
            "群聊蒸馏: chat=%s 消息 %d 条 → 候选 %d 条",
            chat_id, len(rows), len(items),
        )

    def _consume_relay_loop(self):
        """周期性消费其他实例投递的记忆中继,走本实例完整入库管线。"""
        while True:
            try:
                self._consume_relay_once()
            except Exception:
                log.exception("消费记忆中继失败")
            time.sleep(RELAY_POLL_SECONDS)

    def _consume_relay_once(self):
        entries, claimed = claim_pending(INSTANCE)
        if not entries:
            return
        for entry in entries:
            kind = entry.get("kind", "memory")
            if kind == "message":
                self._handle_relay_message(entry)
            elif kind == "ack":
                self._handle_relay_ack(entry)
            else:
                items = entry.get("items") or []
                if not items:
                    continue
                speaker = (entry.get("speaker") or {}).get("name") or "家人"
                log.info(
                    "消费记忆中继:来自实例 %s 的 %s,%d 条候选",
                    entry.get("source_instance", "?"),
                    speaker,
                    len(items),
                )
                self._write_candidates(items, source="family_relay")
        finish_claimed(claimed)

    def _handle_relay_message(self, entry: dict):
        """目标侧:收到主动转达 → 推送给本实例主人 → 落一条记忆 → 回执源实例。"""
        msg_id = entry.get("id", "")
        if is_message_delivered(msg_id):
            return
        from_name = (entry.get("from") or {}).get("name") or "家人"
        content = str(entry.get("content", "")).strip()
        if not content:
            return

        text = (
            f"📮 {from_name}托我转告你:\n\n{content}\n\n"
            f"(这是{from_name}让TA的助理转交过来的,我原样带到了。)"
        )
        try:
            result = self._get_notifier().send(text)
        except Exception as e:  # noqa: BLE001
            log.exception("转达消息推送失败")
            result = f"发送失败:{e}"
        ok = result.startswith("已成功发送")
        log.info(
            "转达送达%s: %s → 主人(%s)", "成功" if ok else "失败", msg_id, result
        )

        if ok:
            # 送达成功:落一条记忆,让本实例也记得这件事
            try:
                self._write_candidates(
                    [
                        {
                            "content": f"{from_name}通过TA的助理向用户转达:{content}",
                            "dimension": "fact",
                            "emotion": "",
                            "confidence": 0.9,
                            "importance": 1,
                            "memory_type": "episode",
                        }
                    ],
                    source="family_relay",
                )
            except Exception:
                log.exception("转达内容落记忆失败")
            mark_message_delivered(msg_id)

        # 回执源实例(失败时也回,附原因与原文,发起侧可手动兑底)
        source = entry.get("source_instance", "")
        if source:
            append_entry(
                source,
                {
                    "kind": "ack",
                    "id": msg_id,
                    "ts": datetime.now().isoformat(timespec="seconds"),
                    "status": "delivered" if ok else "failed",
                    "reason": "" if ok else result,
                    "source_instance": INSTANCE,
                },
            )

    def _handle_relay_ack(self, entry: dict):
        """发起侧:收到转达回执 → 向发起者同步送达结果。"""
        msg_id = entry.get("id", "")
        record = get_outbox(msg_id)
        if record is None:
            log.warning("收到未知转达回执,忽略: %s", msg_id)
            return
        if record.get("status") in ("delivered", "failed"):
            return  # 已同步过,防重复
        status = entry.get("status", "failed")
        to_name = record.get("to_name", "对方")
        ack_ts = str(entry.get("ts", ""))[-8:] or "刚才"
        if status == "delivered":
            text = f"✅ 转达已送达:{to_name}的助理已于 {ack_ts} 把消息交给TA了。"
        else:
            reason = entry.get("reason", "未知原因")
            text = (
                f"❌ 转达没成功({reason})。原文在这里,你手动转发一下吧:\n\n"
                f"{record.get('content', '')}"
            )

        requester = record.get("requester") or {}
        try:
            notifier = self._get_notifier()
            if requester.get("role") == "member" and requester.get("open_id"):
                notifier.send(text, open_id=requester["open_id"])
            else:
                notifier.send(text)
            log.info("转达回执已同步给发起者: %s(%s)", msg_id, status)
        except Exception:
            log.exception("转达回执通知失败: %s", msg_id)
        update_outbox(msg_id, status=status, ack_ts=entry.get("ts", ""))

    def _write_candidates(
        self, items: List[dict], source: str = "daily",
        timeout: float | None = None,
    ):
        """候选条目去重/合并/矛盾检测后入库,并为新条目建 embedding。"""
        # 语义去重/合并/矛盾检测:候选条目 vs 既有档案
        try:
            existing = self.store.find_similar(items, limit=20)
            decisions = deduplicate_candidates(
                self.llm, items, existing, timeout=timeout
            )
        except Exception:
            log.exception("去重/合并检测失败,降级为全部新增")
            decisions = [
                {
                    "action": "new",
                    "content": item["content"],
                    "dimension": item["dimension"],
                    "emotion": item["emotion"],
                    "confidence": item["confidence"],
                    "merge_into_id": None,
                    "conflict_with_id": None,
                    "conflict_note": "",
                }
                for item in items
            ]

        written = 0
        new_ids = []
        for d in decisions:
            action = d.get("action", "new")
            content = str(d.get("content", "")).strip()
            if not content:
                continue
            if action == "skip":
                continue
            # 重要度与记忆类型:优先取去重决策的,回落候选自身的,再回落默认
            idx = d.get("candidate_index")
            cand = (
                items[idx]
                if isinstance(idx, int) and 0 <= idx < len(items)
                else {}
            )
            importance = int(d.get("importance", cand.get("importance", 1)) or 1)
            mem_type = str(
                d.get("memory_type", cand.get("memory_type", "semantic"))
                or "semantic"
            )
            common = dict(
                content=content,
                dimension=d.get("dimension", "other"),
                source=source,
                emotion=d.get("emotion", ""),
                confidence=float(d.get("confidence", 0.8)),
                importance=importance,
                memory_type=mem_type,
            )
            if action == "merge":
                merge_into = d.get("merge_into_id")
                if merge_into and isinstance(merge_into, int):
                    mid = self.store.upsert(merge_into_id=merge_into, **common)
                    # 方案卡合并后正文被重写,按库中验证状态同步标记
                    if common["dimension"] == "solution" and mid:
                        self.store.sync_solution_marker(mid)
                else:
                    mid = self.store.upsert(**common)
                if mid:
                    written += 1
                    new_ids.append(mid)
            elif action == "conflict":
                mid = self.store.upsert(**common)
                if mid:
                    written += 1
                    new_ids.append(mid)
                    conflict_with = d.get("conflict_with_id")
                    if conflict_with and isinstance(conflict_with, int):
                        self.store.add_conflict(
                            mid,
                            conflict_with,
                            note=str(d.get("conflict_note", "")),
                        )
            else:  # new
                mid = self.store.upsert(**common)
                if mid:
                    written += 1
                    new_ids.append(mid)

        if written:
            log.info(
                "被动采集沉淀 %d 条档案(从 %d 条候选中,含合并/矛盾处理)",
                written,
                len(items),
            )
            # 为新写入的条目建立 embedding(后台)
            for mid in new_ids:
                row = self.db.query(
                    "SELECT content FROM memories WHERE id = ?", (mid,)
                )
                if row:
                    threading.Thread(
                        target=self._retriever.embed_memory,
                        args=(mid, row[0]["content"]),
                        daemon=True,
                    ).start()

    # ---------- 命令实现 ----------

    def _update_profile(self) -> str:
        """手动触发核心画像重建。"""
        profile = generate_profile(self.llm, self.db)
        if profile:
            return (
                "核心画像已更新。以下是新版本:\n\n"
                f"---\n{profile}\n---\n\n"
                "这份画像将始终作为系统提示词的一部分注入。"
            )
        return "画像生成失败。请确认档案不为空,稍后再试。"

    def _profile_report(self) -> str:
        stats = self.store.stats()
        total = sum(stats.values())
        lines = [f"目前我对你共有 {total} 条档案记录:"]
        if total == 0:
            lines.append("还是空白一片。多和我聊聊,或者说「开始访谈」,我们系统地聊。")
            return "\n".join(lines)
        for dim, name in DIMENSION_NAMES.items():
            if stats.get(dim):
                lines.append(f"- {name}:{stats[dim]} 条")
        # 核心画像预览
        profile = latest_profile(self.db)
        if profile:
            lines.append("\n--- 核心画像 ---")
            lines.append(profile[:300] + ("…" if len(profile) > 300 else ""))
        lines.append("\n最近的几条:")
        for m in self.store.recent(limit=8):
            lines.append(f"- {m['content']} _[{m['ts'][:10]}]_")
        try:
            rel_log = EVOLUTION_LOG.relative_to(Path(__file__).resolve().parents[2])
        except ValueError:
            rel_log = EVOLUTION_LOG
        lines.append(f"\n完整的进化日志在 {rel_log},你随时可以查看、纠正。")
        return "\n".join(lines)

    def _member_forget(self, session_id: str, sender: dict | None) -> str:
        """家人版「这条不要记」:豁免上一轮对话,并撤回尚未被消费的中继内容。

        已入对方库的条目来不及撤回,走对方库的正常纠正流程。
        """
        self._mark_last_unrecorded(session_id)
        extra = ""
        union_id = (sender or {}).get("union_id", "") or ""
        if union_id:
            target = find_sibling_instance_by_owner(union_id, exclude=INSTANCE)
            if target and drop_pending_for_speaker(target, union_id):
                extra = ",转交中的内容也已撤回"
        return f"好,刚才那轮对话不会被记住{extra}。"

    def _mark_last_unrecorded(self, session_id: str):
        """行使"这条不要记"豁免:把最近一轮对话标记为不入库。"""
        self.db.execute(
            "UPDATE conversations SET recorded = 0 WHERE id IN ("
            "  SELECT id FROM conversations WHERE session_id = ?"
            "  ORDER BY id DESC LIMIT 2)",
            (session_id,),
        )
        history = self._sessions.get(session_id)
        if history and len(history) >= 2:
            del history[-2:]