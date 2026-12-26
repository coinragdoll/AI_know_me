"""被动采集(F1.2):对话结束后,后台提炼"本次新暴露的信息"为候选档案条目。

原则:只记录用户明确表达的信息,不推测;置信度低于阈值的丢弃。
M2 升级:候选条目入库前,与既有档案对比,做语义去重/合并/矛盾检测(F1.4)。
M3 升级:候选条目带重要度(0/1/2)与记忆类型(情景/语义);
新增再固化反馈:判断用户对本轮注入记忆的确认/纠正,用于强度加固与削弱。
"""
import json
import logging
import threading
from datetime import datetime
from typing import List

from assistant.adapters.llm import LLMAdapter
from assistant.config import LLM_MAX_TOKENS_EXTRACT

log = logging.getLogger("extraction")

MIN_CONFIDENCE = 0.6


def _now_label() -> str:
    """默认时间标签:提取器未显式传入对话时间时使用。"""
    now = datetime.now()
    return (
        now.strftime("%Y-%m-%d ")
        + "星期" + "一二三四五六日"[now.weekday()]
        + now.strftime(" %H:%M")
    )


EXTRACT_PROMPT = """你正在为一位用户维护"个人档案"。请从下面这轮对话中,提取用户新透露的、值得长期记住的信息。
这轮对话发生的时间是:{now}

要求:
1. 只提取用户明确表达的事实、偏好、价值观、情绪、计划、习惯;不推测、不引申;
2. 每条用第三人称陈述,具体而不空泛(好:"用户正在做一个知我项目" ;坏:"用户有想法");
3. 寒暄、闲聊、重复旧信息一律不提取;
4. 内容中出现"昨天/今天早上/上周"等相对时间时,必须以上面的对话时间为基准
   换算成具体日期再写入(如"2026-08-16崴脚"),档案里不要保留无法回溯的相对时间;
5. 为每条评估:
   - importance 重要度:2=人生关键事实/核心价值观/重大偏好与承诺;1=一般信息;0=琐碎随口;
   - memory_type 记忆类型:episode=带时间场景的具体事件("上周和领导吵架了");semantic=稳定的概括认知("用户与上级关系紧张");
6. 输出严格 JSON 数组,不要任何额外文字。格式:
[{{"content":"...","dimension":"fact|preference|value|emotion|plan|style","emotion":"平静|积极|消极|强烈或空","confidence":0到1的小数,"importance":0或1或2,"memory_type":"episode|semantic"}}]
7. 用户一次列举多项事项(待办、清单、计划、安排等)时逐项提取:一项一条,
   保留事项名、状态、时间、负责人、下一步动作;不得把整份清单概括成一条,也不得漏项;
没有值得记录的信息时输出 []。

对话:
{dialogue}"""

# 分身模式提取词:说话人是家人,需同时判定归属与双视角措辞。
# 关于主人的信息是家人的主观视角,措辞必须保留"TA觉得/提到"前缀,
# 不能洗成客观事实——否则会误当成本人自述,与本人日后的说法产生假矛盾。
FAMILY_EXTRACT_PROMPT = """你正在为家庭成员"{speaker}"维护个人档案。下面是TA与{owner}的数字分身的一轮对话,请提取值得长期记住的新信息,并判定每条的归属。
这轮对话发生的时间是:{now}

1. subject 归属判定:
   - "speaker": 关于{speaker}本人的事实、偏好、情绪、计划、观点;
   - "owner": 关于{owner}的信息(由{speaker}转述或评价)。注意这是{speaker}的主观视角,
     措辞必须保留"{speaker}觉得/提到/说"之类的前缀,不能洗成客观事实;
   - 与两人无关的第三方、寒暄闲聊:一律不输出;
2. subject="speaker"的条目:content 用第三人称、以{speaker}为主语;
3. subject="owner"的条目需要两种措辞:
   - content:以{speaker}为主语、直呼{owner}的名字,如"{speaker}觉得{owner}最近经常加班";
   - content_for_owner:同一事实但把{owner}换成"你"(将写入{owner}本人的档案),
     如"{speaker}觉得你最近经常加班";
4. 只提取明确表达的信息,不推测、不引申;重复旧信息不提取;
5. 内容中出现"昨天/今天早上/上周"等相对时间时,必须以上面的对话时间为基准
   换算成具体日期再写入,档案里不要保留无法回溯的相对时间;
6. 为每条评估:
   - importance 重要度:2=人生关键事实/核心价值观/重大偏好与承诺;1=一般信息;0=琐碎随口;
   - memory_type 记忆类型:episode=带时间场景的具体事件;semantic=稳定的概括认知;
7. 输出严格 JSON 数组,不要任何额外文字。格式:
[{{"subject":"speaker或owner","content":"...","content_for_owner":"仅subject=owner时填写","dimension":"fact|preference|value|emotion|plan|style","emotion":"平静|积极|消极|强烈或空","confidence":0到1的小数,"importance":0或1或2,"memory_type":"episode|semantic"}}]
8. 说话人一次列举多项事项(待办、清单、计划、安排等)时逐项提取:一项一条,
   保留事项名、状态、时间、负责人、下一步动作;不得把整份清单概括成一条,也不得漏项;
没有值得记录的信息时输出 []。

对话:
{dialogue}"""

# 群聊蒸馏单次调用硬超时(秒):后台批处理不该因端点偶发无响应无限挂起,
# 超时失败后消息放回待蒸馏,下一轮再试。用线程 join 兜底,不依赖 HTTP 客户端
# 的请求级超时(httpx2 对 OpenAI 的 timeout 参数并不总是生效)。
GROUP_EXTRACT_TIMEOUT_SEC = 180


def _chat_with_hard_timeout(llm: LLMAdapter, messages: list, timeout: float, **kwargs):
    """带硬超时的一次性 LLM 调用;超时返回 None,底层 daemon 线程自行结束。"""
    box: dict = {}

    def _run():
        try:
            box["raw"] = llm.chat(messages, **kwargs)
        except Exception as exc:  # noqa: BLE001
            box["err"] = exc

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        log.error("群聊提炼超时: %.0f 秒未返回", timeout)
        return None
    if "err" in box:
        raise box["err"]
    return box.get("raw", "")

# 群聊批量蒸馏提取词:素材是"一段群消息记录",不是一问一答。
# 主体必须保留说话人:[主人] 用"用户"视角(与主人档案口径一致),
# 其余写"群友<名字>"——不能把群友的事洗成用户自己的事。
GROUP_EXTRACT_PROMPT = """你正在为一个群聊整理"值得长期记住的事"。下面是群消息记录,每行带时间和说话人;标[主人]的是机器人的主人本人。
记录时间:{now}

只提取下面三类,宁缺毋滥:
1. 约定与待办:时间、地点、要做的事、负责人、进度或状态;
2. 事实与决定:群里敲定的结论、共享的事实、安排变更;
3. 群友个人信息:某人明确表达的偏好、身份、近况、计划、情绪。

规则:
1. 每条必须写明是谁:标[主人]的写"用户…";其余写"群友<名字>…"(如"群友张三下周去杭州"),
   不得把群友的事写成用户的事;
2. 不推测、不引申;寒暄、表情、附和、无信息量的闲聊一律不提取;
3. 有人一次列出多项事项(待办、清单、安排)时逐项提取,一项一条,保留事项名、状态、时间、
   负责人、下一步动作,不得概括成一条或漏项;
4. 记录中出现"明天/下周/昨天"等相对时间,以上面的记录时间为基准换算成具体日期;
5. 为每条评估:
   - importance 重要度:2=关键约定/承诺/人生事实;1=一般信息;0=琐碎随口;
   - memory_type 记忆类型:episode=带时间场景的具体事件;semantic=稳定的概括认知;
6. 输出严格 JSON 数组,不要任何额外文字。格式:
[{{"content":"...","dimension":"fact|preference|value|emotion|plan|style","emotion":"平静|积极|消极|强烈或空","confidence":0到1的小数,"importance":0或1或2,"memory_type":"episode|semantic"}}]
没有值得记录的信息时输出 []。

群聊记录:
{dialogue}"""

# 去重/合并/矛盾检测提示词
MERGE_PROMPT = """你正在维护一份用户个人档案。下面有两组信息:

【候选条目】刚从对话中提取的新信息(可能有粗略、重复或矛盾):
{candidates}

【既有档案】数据库中已有的相关条目(供对比):
{existing}

请逐个判断每条候选条目应该如何处理,输出严格 JSON 数组:
[
  {{
    "action": "new|merge|conflict|skip",
    "candidate_index": 候选条目在数组中的序号(从0开始),
    "content": "最终应写入档案的文本(第三人称)",
    "dimension": "fact|preference|value|emotion|plan|style|other",
    "emotion": "平静|积极|消极|强烈或空",
    "confidence": 0到1的小数,
    "importance": 0或1或2,
    "memory_type": "episode|semantic",
    "merge_into_id": 合并到哪条既有档案的id(仅merge时有值,否则null),
    "conflict_with_id": 与哪条既有档案矛盾(仅conflict时有值,否则null),
    "conflict_note": "矛盾说明(仅conflict时填写,如'去年说喜欢安静,现在说喜欢热闹')",
    "reason": "一句话说明判断理由"
  }}
]

判断规则:
- new: 候选条目提供了全新的信息,档案里没有 → 新增
- merge: 候选条目与某条既有档案说的是同一件事,但候选更具体/更新 → 合并,content 应为融合后的最佳版本,merge_into_id 填既有档案的 id
- conflict: 候选条目与某条既有档案明显矛盾(如"喜欢猫" vs "喜欢狗") → 标记冲突,新条目仍写入,同时记录矛盾关系
- skip: 候选条目与既有档案完全重复,没有新信息 → 跳过

注意:只输出 JSON,不要任何额外文字。"""


def extract_memories(llm: LLMAdapter, dialogue: str, now: str | None = None) -> list:
    """调用大模型提炼候选条目;解析失败时静默返回空列表。

    now: 对话发生时间标签(如 '2026-08-21 星期五 14:30'),
    用于把相对时间换算成绝对日期;缺省取当前时间。
    """
    try:
        raw = llm.chat(
            [
                {"role": "system", "content": "你是信息提取器,只输出 JSON。"},
                {
                    "role": "user",
                    "content": EXTRACT_PROMPT.format(
                        dialogue=dialogue, now=now or _now_label()
                    ),
                },
            ],
            simple=True,  # 后台提炼任务走 flash
            max_tokens=LLM_MAX_TOKENS_EXTRACT,
        )
    except Exception:
        log.exception("提炼调用失败")
        return []

    return _parse_json_array(raw)


def extract_family_memories(
    llm: LLMAdapter,
    dialogue: str,
    speaker_name: str,
    owner_name: str,
    now: str | None = None,
) -> list:
    """分身模式被动采集:带 subject 归属与双视角措辞的候选条目。

    返回条目含 subject(speaker/owner);subject=owner 时另带
    content_for_owner(写入主人档案的"你"视角措辞)。
    now: 对话发生时间标签,用于相对时间换算;缺省取当前时间。
    """
    try:
        raw = llm.chat(
            [
                {"role": "system", "content": "你是信息提取器,只输出 JSON。"},
                {
                    "role": "user",
                    "content": FAMILY_EXTRACT_PROMPT.format(
                        speaker=speaker_name,
                        owner=owner_name,
                        dialogue=dialogue,
                        now=now or _now_label(),
                    ),
                },
            ],
            simple=True,  # 后台提炼任务走 flash
            max_tokens=LLM_MAX_TOKENS_EXTRACT,
        )
    except Exception:
        log.exception("提炼调用失败")
        return []
    return _parse_json_array(raw)


def extract_group_memories(
    llm: LLMAdapter, dialogue: str, now: str | None = None
) -> list | None:
    """群聊批量蒸馏:从一段群消息记录里提炼候选条目。

    dialogue 需已按 "[时间] 说话人: 内容" 拼好,[主人] 的发言由调用方标注。
    返回条目格式与 extract_memories 相同(不含 subject)。
    返回 None 表示调用失败(超时/网络),调用方应把消息放回待蒸馏;
    返回 [] 表示调用成功但没有值得记录的信息。
    """
    try:
        raw = _chat_with_hard_timeout(
            llm,
            [
                {"role": "system", "content": "你是信息提取器,只输出 JSON。"},
                {
                    "role": "user",
                    "content": GROUP_EXTRACT_PROMPT.format(
                        dialogue=dialogue, now=now or _now_label()
                    ),
                },
            ],
            GROUP_EXTRACT_TIMEOUT_SEC,
            simple=True,  # 后台提炼任务走 flash
            max_tokens=LLM_MAX_TOKENS_EXTRACT,
        )
    except Exception:
        log.exception("群聊提炼调用失败")
        return None
    if raw is None:
        return None
    return _parse_json_array(raw)


def deduplicate_candidates(
    llm: LLMAdapter,
    candidates: List[dict],
    existing: List[dict],
    timeout: float | None = None,
) -> List[dict]:
    """将候选条目与既有档案比对,返回"应该写入"的决定列表。

    每个决定 = {action, content, dimension, emotion, confidence,
                merge_into_id, conflict_with_id, conflict_note, reason}
    调用方根据 action 决定 add/update/标记矛盾。
    """
    if not candidates:
        return []
    if not existing:
        # 没有既有档案,全部直接新增
        return [
            {
                "action": "new",
                "candidate_index": i,
                "content": c["content"],
                "dimension": c["dimension"],
                "emotion": c.get("emotion", ""),
                "confidence": c.get("confidence", 0.8),
                "importance": c.get("importance", 1),
                "memory_type": c.get("memory_type", "semantic"),
                "merge_into_id": None,
                "conflict_with_id": None,
                "conflict_note": "",
                "reason": "无既有档案,直接新增",
            }
            for i, c in enumerate(candidates)
        ]

    candidates_json = json.dumps(
        [
            {
                "index": i,
                "content": c["content"],
                "dimension": c["dimension"],
                "emotion": c.get("emotion", ""),
                "importance": c.get("importance", 1),
                "memory_type": c.get("memory_type", "semantic"),
            }
            for i, c in enumerate(candidates)
        ],
        ensure_ascii=False,
        indent=2,
    )
    existing_json = json.dumps(
        [
            {"id": e["id"], "content": e["content"], "dimension": e["dimension"]}
            for e in existing
        ],
        ensure_ascii=False,
        indent=2,
    )

    try:
        raw = llm.chat(
            [
                {"role": "system", "content": "你是档案去重/合并/矛盾检测器,只输出 JSON。"},
                {
                    "role": "user",
                    "content": MERGE_PROMPT.format(
                        candidates=candidates_json, existing=existing_json
                    ),
                },
            ],
            simple=True,  # 后台去重/合并任务走 flash
            max_tokens=LLM_MAX_TOKENS_EXTRACT,
            timeout=timeout,
        )
    except Exception:
        log.exception("去重/合并调用失败,降级为全部新增")
        return [
            {
                "action": "new",
                "candidate_index": i,
                "content": c["content"],
                "dimension": c["dimension"],
                "emotion": c.get("emotion", ""),
                "confidence": c.get("confidence", 0.8),
                "importance": c.get("importance", 1),
                "memory_type": c.get("memory_type", "semantic"),
                "merge_into_id": None,
                "conflict_with_id": None,
                "conflict_note": "",
                "reason": "LLM调用失败,降级为新增",
            }
            for i, c in enumerate(candidates)
        ]

    decisions = _parse_json_array(raw)

    # 校验:每个候选至少有一条决定;缺失的降级为新增
    covered = set()
    for d in decisions:
        idx = d.get("candidate_index")
        if isinstance(idx, int) and 0 <= idx < len(candidates):
            covered.add(idx)
    for i, c in enumerate(candidates):
        if i not in covered:
            decisions.append(
                {
                    "action": "new",
                    "candidate_index": i,
                    "content": c["content"],
                    "dimension": c["dimension"],
                    "emotion": c.get("emotion", ""),
                    "confidence": c.get("confidence", 0.8),
                    "importance": c.get("importance", 1),
                    "memory_type": c.get("memory_type", "semantic"),
                    "merge_into_id": None,
                    "conflict_with_id": None,
                    "conflict_note": "",
                    "reason": "LLM未覆盖,降级为新增",
                }
            )

    return decisions


# ---------- 经验方案卡:用户提问 + 助理给出可复用解决方案 ----------

SOLUTION_PROMPT = """你在为用户维护一个"经验库":记录他遇到过的问题和对应的解决方案,
将来遇到类似问题时可以参考。

下面是一轮对话。请判断:用户是否提出了一个具体问题(报错、故障、需求、疑问),
而助理给出了具体、可复用的解决方案(命令、配置步骤、排查思路、方法建议)?

判断规则:
1. 只提取方案具体可执行的:有明确的操作步骤/命令/配置/方法;
   纯知识问答("XX是什么")、闲聊、情感倾诉、一次性不可复用的事情不提取;
2. 问题侧写成"症状式"通用描述,包含关键特征(错误码、工具名、现象),
   方便将来类似问题命中;不要写成"用户问了XX";
3. 方案侧压缩为关键步骤,不超过150字,不保留客套与解释性文字;
4. 若助理只是部分解决/还在排查中,也可以提取,solution 里如实写当前进展;
5. 没有值得记录的解决方案时输出 []。

输出严格 JSON 数组,不要任何额外文字:
[{{"problem":"症状式问题描述","solution":"关键解决步骤","confidence":0到1的小数}}]

对话:
用户:{user_text}
助理:{reply}"""


def extract_solutions(llm: LLMAdapter, user_text: str, reply: str) -> list:
    """从一轮对话中提炼"问题→方案"经验卡;无方案或失败时返回空列表。"""
    if not user_text.strip() or not reply.strip():
        return []
    try:
        raw = llm.chat(
            [
                {"role": "system", "content": "你是经验提取器,只输出 JSON。"},
                {
                    "role": "user",
                    "content": SOLUTION_PROMPT.format(
                        user_text=user_text, reply=reply
                    ),
                },
            ],
            simple=True,  # 后台方案卡提炼走 flash
        )
    except Exception:
        log.exception("方案卡提炼调用失败")
        return []

    cards = []
    for item in _parse_json_array(raw):
        if not isinstance(item, dict):
            continue
        problem = str(item.get("problem", "")).strip()
        solution = str(item.get("solution", "")).strip()
        if not problem or not solution:
            continue
        cards.append(
            {
                "content": f"【问题】{problem}\n【方案】{solution}(待验证)",
                "dimension": "solution",
                "emotion": "",
                "confidence": float(item.get("confidence", 0.8)),
                "importance": 1,
                "memory_type": "semantic",
            }
        )
    return cards


# ---------- 再固化反馈:记忆被唤起后,根据用户的确认/纠正调整强度 ----------

FEEDBACK_PROMPT = """上一轮回复中,助理参考了下面这些关于用户的记忆:
{injected}

紧接着发生了这轮对话:
{dialogue}

请判断:用户的发言是否对上述某条记忆作出了明确的确认或纠正?
- confirm: 用户明确印证了这条记忆(如记忆说"用户在做AI项目",用户说"我的项目进展还行");
  若记忆是【问题】/【方案】形式的经验卡,用户表示方案有效("管用/解决了/成功了")也算 confirm
- correct: 用户明确纠正了这条记忆(如记忆说"用户喝咖啡",用户说"我早不喝咖啡了");
  若记忆是经验卡,用户表示方案无效("没用/不行/还是报错")也算 correct
- 没有明确确认或纠正的,一律不输出(宁可漏报,不可误报)

输出严格 JSON 数组,没有则输出 []:
[{{"memory_id":记忆id,"signal":"confirm|correct","note":"一句话依据"}}]
只输出 JSON,不要任何额外文字。"""


def reconsolidate_feedback(
    llm: LLMAdapter, injected: List[dict], dialogue: str
) -> List[dict]:
    """再固化:判断用户对本轮注入记忆的确认/纠正。

    返回 [{"memory_id","signal","note"}];失败/无信号时返回空列表。
    """
    if not injected:
        return []
    injected_text = "\n".join(
        f"- [id={m['id']}] {m['content']}" for m in injected
    )
    try:
        raw = llm.chat(
            [
                {"role": "system", "content": "你是记忆校准器,只输出 JSON。"},
                {
                    "role": "user",
                    "content": FEEDBACK_PROMPT.format(
                        injected=injected_text, dialogue=dialogue
                    ),
                },
            ],
            simple=True,  # 后台再固化反馈走 flash
        )
    except Exception:
        log.exception("再固化反馈调用失败")
        return []

    valid_ids = {m["id"] for m in injected}
    feedback = []
    for item in _parse_json_array(raw):
        mid = item.get("memory_id")
        signal = str(item.get("signal", "")).strip().lower()
        if isinstance(mid, int) and mid in valid_ids and signal in (
            "confirm",
            "correct",
        ):
            feedback.append(
                {"memory_id": mid, "signal": signal, "note": str(item.get("note", ""))}
            )
    return feedback


def _parse_json_array(raw: str) -> list:
    """从 LLM 返回文本中提取 JSON 数组,失败返回空列表。"""
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        items = json.loads(raw[start : end + 1])
    except json.JSONDecodeError:
        log.warning("无法解析 JSON: %s", raw[:200])
        return []
    if not isinstance(items, list):
        return []
    return items