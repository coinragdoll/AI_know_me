"""把流式生成的 Markdown 切成适合飞书逐条发送的段落。

为什么不按固定字数硬切:
1. 表格切一半,后半段没有表头,飞书渲染不出表格,只剩一坨竖线;
2. 飞书卡片 2.0 的 markdown 组件单个最多渲染 4 张表格,塞第 5 张会整卡
   创建失败(实测 code=230099 / ErrCode 11310 "card table number over
   limit",整条回复退化成纯文本)——wife 实例 2026-09~10 踩过三次,
   所以第 5 张表格到来时先切一段;
3. 代码块切一半,后半段的反引号配对不上。

所以拆段的单位是"不可分块":一个表格、一个代码块各自成一整块,普通正文
按空行分块;块比目标字数还大时再按句末标点 → 逗号 → 硬切逐级降级。
段落边界因此不完全等于目标字数,而是在 limit ~ hard 之间浮动,这是故意的。

拼回原文的规则:每个块带一个 cont 标记,标记它是"上一块的直接续写"
(同一个段落被按句子拆开的后半截、句内降级切开的碎片)。拼接时 cont 块
直接接上去、非 cont 块之间空一行,这样所有段落原样拼回来就是原文,
不会因为拆段而凭空多出空行。

流式用法(边生成边发,第一段不必等全文):
    seg = StreamSegmenter()
    for piece in core.respond(...):
        for s in seg.push(piece):
            send(s)          # 已写满的段,按顺序产出
    last = seg.close()       # 末段(含不足一段的尾巴)
"""

from __future__ import annotations

import logging
import re
from typing import Iterator, List, Tuple

from ..config import FEISHU_SEGMENT_CHARS

log = logging.getLogger("chunking")

# 一段最多多少字:表格/代码块不能拆,单个块就可能超目标字数不少,
# 给它留出余量;超过这个数只记日志,不再硬拆(硬拆必然破坏渲染)。
_OVERSIZE_RATIO = 1.8

# 最多切多少段:模型跑飞时的刷屏保险丝,超出部分并进末段一次性发出
MAX_SEGMENTS = 40

# 代码块围栏(``` 或 ~~~):开围栏与闭围栏同一个样子
_FENCE = re.compile(r"^\s*(```|~~~)")
# 句末标点(含中英文)后断开
_SENT_END = re.compile(r"(?<=[。!?;!?;\n])")
# 逗号/分号/顿号/冒号后断开:单句仍超长时的次级切点
_CLAUSE_END = re.compile(r"(?<=[,,、::])")

# 块 = (文本, 是否不可分, 是否直接续写上一块)
Unit = Tuple[str, bool, bool]


def split_oversize(text: str, budget: int) -> List[Unit]:
    """把超长正文按预算切成几块:句末 → 逗号 → 硬切,逐级降级。

    只用于"一个段落本身就比目标字数大"的情况;表格和代码块不进这里。
    首块是新段落(cont=False),之后各块都是它的续写(cont=True)。
    """
    raw: List[str] = []
    for sent in _SENT_END.split(text):
        if not sent:
            continue
        if len(sent) <= budget:
            raw.append(sent)
            continue
        buf = ""
        for clause in _CLAUSE_END.split(sent):
            if not clause:
                continue
            if buf and len(buf) + len(clause) > budget:
                raw.append(buf)
                buf = clause
            else:
                buf += clause
            # 一整串没标点的长文(链接、数字、英文长词)只能按字数硬切
            while len(buf) > budget:
                raw.append(buf[:budget])
                buf = buf[budget:]
        if buf:
            raw.append(buf)
    return [(p, False, i > 0) for i, p in enumerate(raw) if p]


class _UnitExtractor:
    """把流式文本按行切成块,并记录哪些块不可分、哪些是段落续写。

    流式片段可能在任意字符处断开,所以只处理已经收到换行的整行,残行留在
    缓冲里等下一片;close() 时把尾巴全部吐出来。没有换行的超长流水句
    (模型偶尔会这么写)不能等到 close 才处理,否则全文会挤成一段,
    所以正文攒够一个目标字数就地按句子切开、尾句继续攒。
    """

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._pending = ""
        self._in_fence = False
        self._fence_lines: List[str] = []
        self._table: List[str] = []
        self._normal: List[str] = []
        # 下面两个标记决定块的 cont("直接续写上一块"):拼接时 cont 块不空行。
        # _para_cont: 正文缓冲是不是上一块的续写(同一段落被切开过)
        # _frag_cont: 上一块是从残行里切出的句片段,跟着它的行属于同一段
        self._para_cont = False
        self._frag_cont = False

    def _reset_para(self) -> None:
        self._para_cont = False
        self._frag_cont = False

    def _take_table(self) -> Unit | None:
        text = "\n".join(self._table).strip("\n")
        self._table = []
        self._reset_para()
        return (text, True, False) if text.strip() else None

    def _take_fence(self) -> Unit | None:
        text = "\n".join(self._fence_lines).strip("\n")
        self._fence_lines = []
        self._reset_para()
        return (text, True, False) if text.strip() else None

    def _take_normal(self) -> Unit | None:
        """把攒着的正文整块吐出(段落结束、遇到表格/代码块时调)。"""
        text = "".join(self._normal).strip("\n")
        self._normal = []
        if not text.strip():
            self._reset_para()
            return None
        cont = self._para_cont or self._frag_cont
        self._reset_para()
        return (text, False, cont)

    def _drain_normal(self) -> Iterator[Unit]:
        """正文攒够一个目标字数:按句末标点切,最后那个不完整的尾句留着攒。

        模型写长段落时不一定给换行,全等到 close 就会把整篇挤成一段,
        所以这里就地出块。切出去的块与留下的尾句同属一段,用 cont 标记串起来,
        拼接时不会凭空多出空行。
        """
        text = "".join(self._normal)
        self._normal = []
        sents = [s for s in _SENT_END.split(text) if s]
        # 最后一段可能不是完整句子(没以句末标点结尾),退回缓冲接着攒
        tail = ""
        if sents and not sents[-1].endswith(("。", "!", "?", ";", "\n", "！", "？", "；")):
            tail = sents.pop()
        cont = self._para_cont or self._frag_cont
        out: List[Unit] = []
        for sent in sents:
            for part in split_oversize(sent, self.limit):
                # 首块接在上一块后面算续写,之后的块彼此也都是续写
                out.append((part[0], False, cont or bool(out) or part[2]))
        self._normal = [tail] if tail else []
        # 切出去的块与缓冲里的尾句同属一段,尾句后面接的内容不能空行
        self._frag_cont = bool(out) and bool(tail)
        self._para_cont = False
        yield from out
        # 切完仍然超长(整段一个句末标点都没有),把缓冲也吐出去,免得死攒
        if len("".join(self._normal)) > self.limit:
            rest = "".join(self._normal).strip("\n")
            self._normal = []
            self._para_cont = True
            yield (rest, False, True)

    def feed(self, piece: str) -> Iterator[Unit]:
        """喂进一段流式文本,产出已经完整的块。"""
        self._pending += piece
        while "\n" in self._pending:
            line, self._pending = self._pending.split("\n", 1)
            line += "\n"
            if self._in_fence:
                self._fence_lines.append(line)
                if _FENCE.match(line):
                    self._in_fence = False
                    unit = self._take_fence()
                    if unit:
                        yield unit
                continue
            if _FENCE.match(line):
                # 代码块开始:先把攒着的正文/表格各自成块吐出去
                unit = self._take_normal()
                if unit:
                    yield unit
                if self._table:
                    unit = self._take_table()
                    if unit:
                        yield unit
                self._in_fence = True
                self._fence_lines = [line]
                continue
            if line.lstrip().startswith("|"):
                unit = self._take_normal()
                if unit:
                    yield unit
                self._table.append(line.rstrip("\n"))
                continue
            if self._table:
                # 表格结束:下一个非表格行到来时把整张表吐成一块
                unit = self._take_table()
                if unit:
                    yield unit
            if not line.strip():
                # 空行 = 段落结束
                unit = self._take_normal()
                if unit:
                    yield unit
                self._reset_para()
                continue
            self._normal.append(line)
            # 整篇没有换行时也要能出段,否则全文会攒到 close 才一次性吐出
            if len("".join(self._normal)) >= self.limit:
                yield from self._drain_normal()
        # 残行攒够长也要切:整篇没换行的长文全靠这里出段
        if not self._in_fence and len(self._pending) >= self.limit:
            self._normal.append(self._pending)
            self._pending = ""
            yield from self._drain_normal()

    def close(self) -> Iterator[Unit]:
        """收尾:残行、未闭合的代码块、未结束的表格都要吐干净。"""
        if self._pending:
            line, self._pending = self._pending, ""
            if self._in_fence:
                self._fence_lines.append(line)
            elif line.lstrip().startswith("|"):
                self._table.append(line.rstrip("\n"))
            else:
                self._normal.append(line)
        if self._fence_lines:
            unit = self._take_fence()
            if unit:
                yield unit
        if self._table:
            unit = self._take_table()
            if unit:
                yield unit
        unit = self._take_normal()
        if unit:
            yield unit
        self._in_fence = False


class StreamSegmenter:
    """流式分段器:push() 吃片段、吐已写满的段,close() 返回末段。

    段号(1/4 这种)不在这里加:总数要等生成结束才知道,由调用方在末段
    拿到后统一补(见 feishu._reply_streamed)。
    """

    # 当前段最后一块是"表格引导语"(以冒号结尾的短句)时,不跟前面的正文
    # 一起发出去,留给紧随其后的表格当开头,免得"对比如下:"孤零零占一条消息
    _LEAD_IN = re.compile(r"[:：]\s*$")
    _LEAD_IN_MAX = 80

    # 飞书卡片 2.0 的 markdown 组件单个最多渲染 4 张表格,第 5 张会让整卡
    # 创建失败(230099 / 11310),回复退化成纯文本——满 4 张就先切段
    _MAX_TABLES = 4

    def __init__(self, limit: int = 0, max_segments: int = MAX_SEGMENTS) -> None:
        self.limit = limit or FEISHU_SEGMENT_CHARS
        self.hard = int(self.limit * _OVERSIZE_RATIO)
        self.max_segments = max(1, max_segments)
        self._extractor = _UnitExtractor(self.limit)
        self._buf: List[str] = []
        # 与 _buf 一一对应:该块是否直接续写上一块(拼接时不空行)
        self._conts: List[bool] = []
        # 当前段里装了表格/代码块:这种段放宽到 hard 再切,让表格与紧跟它
        # 的结论待在同一条消息里(读表要看的就是结论);纯正文段按 limit 切
        self._has_atomic = False
        # 当前段已装的表格数(满 _MAX_TABLES 后再来表格要先切段)
        self._tables = 0
        self._count = 0
        # 已产出各段的内部块结构(含 cont 标记),只供校验/调试用:
        # 按“cont 块直接接、非 cont 块空一行、段与段之间空一行”拼回去就是原文
        self.segments: List[List[Tuple[str, bool]]] = []
        # 末段(close 返回那一段)的块结构,close() 会把它补进 segments
        self.last_parts: List[Tuple[str, bool]] = []

    @property
    def count(self) -> int:
        """已经产出的完整段数(不含 close() 返回的末段)。

        注意这不等于"用户实际收到几条":分段器不知道发送成败,某段发失败时
        这里照加。要按实际条数编号(1/N 那个 N)请用 len(已发成功的 id 列表),
        否则分母偏大、编号会跳号。
        """
        return self._count

    def _size(self) -> int:
        return sum(len(x) for x in self._buf)

    def _room(self) -> int:
        """再塞一块进去需要的字数(含拼接用的空行)。"""
        return self._size() + (2 if self._buf else 0)

    def push(self, piece: str) -> Iterator[str]:
        if not piece:
            return
        for unit in self._extractor.feed(piece):
            yield from self._add(unit)

    def _push_unit(self, unit: Unit) -> None:
        text, atomic, cont = unit
        self._buf.append(text)
        self._conts.append(bool(cont) and len(self._buf) > 1)
        if atomic:
            self._has_atomic = True
            if text.lstrip().startswith("|"):
                self._tables += 1

    def _threshold(self) -> int:
        return self.hard if self._has_atomic else self.limit

    def _is_lead_in(self, text: str) -> bool:
        """是不是"表格引导语":以冒号结尾的短句(如"对比如下:")。"""
        return len(text) <= self._LEAD_IN_MAX and bool(self._LEAD_IN.search(text))

    def _holds_lead_in(self) -> bool:
        """当前段是不是只握着一句扣下来等表格的引导语。"""
        return (
            len(self._buf) == 1
            and not self._conts[0]
            and self._is_lead_in(self._buf[0])
        )

    def _flush(self) -> str:
        """把当前段吐出去;末尾的表格引导语扣下来给下一段当开头。"""
        self._count += 1
        parts = list(zip(self._buf, self._conts))
        self._buf = []
        self._conts = []
        self._has_atomic = False
        self._tables = 0
        if len(parts) > 1:
            (text, cont) = parts[-1]
            if cont is False and self._is_lead_in(text):
                # 引导语在原文里是接着上一块的(不空行),扣下来后重置成段首
                self._buf = [text]
                self._conts = [False]
                parts = parts[:-1]
        self.segments.append(parts)
        self.last_parts = parts
        out = parts[0][0]
        for text, cont in parts[1:]:
            out += text if cont else "\n\n" + text
        return out.strip()

    def _add(self, unit: Unit) -> Iterator[str]:
        """把一个块装进当前段;写满了就吐一段。

        阈值分两档:纯正文段按 limit(每段目标字数),含表格/代码块的段放宽到
        hard——否则表格会跟它后面的结论被分到两段,而结论正是读表要看的东西。
        段长因此在 limit~hard 之间浮动。
        """
        text, atomic, _cont = unit
        if not text.strip():
            return
        if self._holds_lead_in():
            if atomic and len(text) + len(self._buf[0]) <= self.hard:
                # 等到了表格,而且两段合起来装得下:引导语带着表格一起发,
                # 免得"对比如下:"孤零零占一条消息
                pass
            else:
                # 等来的不是表格,或表格大到注定要单独成段:引导语先发出去
                yield self._flush()
        if atomic and self._buf and self._tables >= self._MAX_TABLES:
            if text.lstrip().startswith("|"):
                # 第 5 张表格:装进去整卡创建会失败(230099),先切一段
                yield self._flush()
        if len(text) > self.hard and not atomic:
            # 超长正文段落:按句子降级切开逐块装
            for part in split_oversize(text, self.limit):
                if self._buf and self._room() + len(part[0]) > self._threshold():
                    yield self._flush()
                self._push_unit(part)
            return
        if len(text) > self.hard:
            # 超大表格/代码块:拆了就渲染不出来,只能整块单独成段并留痕
            log.warning(
                "不可分块 %d 字超过段上限 %d,单独成段(考虑让模型少画大表)",
                len(text),
                self.hard,
            )
        if self._buf and self._room() + len(text) > self._threshold():
            yield self._flush()
        self._push_unit(unit)

    def close(self) -> str:
        """收尾:返回末段(可能为空串,表示这一轮一个字都没生成)。

        这里刻意不再往外吐段:总段数已经定了,尾巴全并进末段,
        调用方补段号(1/4)时才不会对不上。代价是极端情况下末段偏长
        (整篇没有一个换行、全堆到 close 才处理),正常回复碰不到。
        """
        for unit in self._extractor.close():
            text, atomic, _cont = unit
            if not text.strip():
                continue
            if len(text) > self.hard and not atomic:
                for part in split_oversize(text, self.limit):
                    self._push_unit(part)
                continue
            self._push_unit(unit)
        if self._count >= self.max_segments:
            log.warning(
                "回复已切出 %d 段(上限 %d),剩余内容并进末段一次发出",
                self._count,
                self.max_segments,
            )
        if not self._buf:
            self.last_parts = []
            return ""
        # 末段的引导语不用再扣:后面没表格了
        parts = list(zip(self._buf, self._conts))
        self._count += 1
        self.segments.append(parts)
        self.last_parts = parts
        out = parts[0][0]
        for text, cont in parts[1:]:
            out += text if cont else "\n\n" + text
        self._buf = []
        self._conts = []
        return out.strip()
