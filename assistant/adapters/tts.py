"""语音合成适配器:CosyVoice 声音复刻音色 → 飞书可直接播放的 OGG/Opus。

- voice_id 加载优先级:环境变量 TTS_VOICE_ID > data/<instance>/voice_clone.json;
- 输出格式选 OGG_OPUS_16KHZ_MONO_32KBPS:飞书 im/v1/files 语音消息只接受 opus,
  CosyVoice 原生支持该格式,省去 ffmpeg 二次转码;
- 长回复按目标时长切段,每段单独合成、单独返回一个**完整的** OGG 容器
  (详见 synthesize_segments),由通道分多条语音气泡发出。
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import NamedTuple, Optional

from assistant.config import TTSConfig

log = logging.getLogger("tts")

# Opus 容器的 granulepos 恒按 48 kHz 计数,与 16 kHz 的编码采样率无关;
# 按 16000 换算会把时长高估 3 倍(实测 157s 的音频会算成 471s)。
_OPUS_GRANULE_RATE = 48000
# OGG/Opus 16 kHz mono 32 kbps → 每秒约 4000 字节,容器解析失败时兜底估算
_OPUS_BYTES_PER_SEC = 4000

# 实测 cosyvoice-v3.5-plus 中文朗读约 3.1~3.5 字/秒;这里取偏保守值做初始预算,
# 每段合成后会用真实时长校准语速,所以这个数不需要很准。
_INIT_CHARS_PER_SEC = 3.0
# 每段只填到目标时长的九成,给语速波动留余量
_SEGMENT_FILL = 0.9
# 比这更短就不再往下拆,免得碎成一句话一条语音
_MIN_SEGMENT_CHARS = 30
# CosyVoice 单次合成的安全字数上限(官方约 2000 字,留足余量)
_MAX_BLOCK_CHARS = 900
# 最小朗读单元(句子)的字数上限,超长的无标点长串按逗号再切
_MAX_UNIT_CHARS = 120
# 放宽每段时长时的倍数上限:再长就宁可多发几条,单条太久既不好听也有被截断的风险
_RELAX_CEILING = 1.5
# 放宽时的绝对上限:飞书语音消息实测最长约 90s,超过会被截断。
# 配合 _SEGMENT_FILL 的九成填充,实际音频约 81s,留出余量。
# 若 TTS_MAX_SEGMENT_SEC 本身就配得比这大,以配置值为准。
_HARD_MAX_SEGMENT_SEC = 90.0


class VoiceSegment(NamedTuple):
    """一段可直接上传发送的语音。"""

    opus: bytes       # 完整合法的单个 OGG/Opus 容器
    duration: float   # 真实时长(秒)
    text: str         # 本段朗读的文本(仅供日志与排查)


# 语音合成前需要从文本里剥掉的 Markdown 记号(LLM 输出常带)
_MD_PATTERNS = [
    (re.compile(r"```.*?```", re.DOTALL), ""),        # 代码块整体丢弃
    (re.compile(r"`([^`]*)`"), r"\1"),                 # 行内代码去反引号
    (re.compile(r"\*\*([^*]+)\*\*"), r"\1"),           # 加粗
    (re.compile(r"__([^_]+)__"), r"\1"),
    (re.compile(r"\*([^*\n]+)\*"), r"\1"),             # 斜体
    (re.compile(r"_([^_\n]+)_"), r"\1"),
    (re.compile(r"!\[([^\]]*)\]\([^)]+\)"), r"\1"),    # 图片:保留 alt
    (re.compile(r"\[([^\]]+)\]\([^)]+\)"), r"\1"),     # 链接:保留标题
    (re.compile(r"^#+\s*", re.MULTILINE), ""),         # 标题井号
    (re.compile(r"^>\s?", re.MULTILINE), ""),          # 引用
    (re.compile(r"^[-*+]\s+", re.MULTILINE), ""),      # 列表符号
    (re.compile(r"^\d+\.\s+", re.MULTILINE), ""),      # 有序列表
    (re.compile(r"~~([^~]+)~~"), r"\1"),               # 删除线
    (re.compile(r"\|"), ","),                          # 表格竖线
]


def strip_markdown(text: str) -> str:
    """把 Markdown 记号剥成朗读友好的纯文本(仅用于 TTS,原文字消息不受影响)。"""
    if not text:
        return ""
    for pat, repl in _MD_PATTERNS:
        text = pat.sub(repl, text)
    # 折叠多余空白,保留自然停顿
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


class VoiceSynthesizer:
    """CosyVoice 合成器:一次实例化,多次调用 synthesize_segments。"""

    def __init__(
        self,
        config: Optional[TTSConfig] = None,
        cache_path: Optional[Path] = None,
    ):
        self.config = config or TTSConfig()
        self.cache_path = cache_path
        self.voice_id = self.config.voice_id or self._load_cached_voice_id()
        if not self.voice_id:
            raise RuntimeError(
                "未配置 TTS 音色:请先运行 python main.py voice-clone --instance "
                "<me|wife> 注册音色,或在 .env 设置 TTS_VOICE_ID"
            )
        api_key = os.getenv("DASHSCOPE_API_KEY", "")
        if not api_key:
            raise RuntimeError("未找到 DASHSCOPE_API_KEY,无法调用 CosyVoice")
        # dashscope 通过全局 api_key 认证,导入即配置
        import dashscope

        dashscope.api_key = api_key

    def _load_cached_voice_id(self) -> str:
        if not self.cache_path or not self.cache_path.exists():
            return ""
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            vid = data.get("voice_id", "") or ""
            # 复刻时绑定了 target_model,若配置里的模型换过则不复用旧 voice_id
            bound = data.get("target_model", "")
            if bound and bound != self.config.model:
                log.warning(
                    "voice_clone.json 里的音色绑定的是 %s,与当前 TTS_MODEL=%s 不一致,"
                    "请重新运行 voice-clone",
                    bound,
                    self.config.model,
                )
                return ""
            return vid
        except (json.JSONDecodeError, OSError):
            log.exception("读取 voice_clone.json 失败")
            return ""

    def synthesize_segments(
        self,
        text: str,
        *,
        max_sec: Optional[float] = None,
        max_segments: Optional[int] = None,
        instruction: Optional[str] = None,
        speech_rate: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> list[VoiceSegment]:
        """文本 → 多段语音,每段一个独立可播放的 OGG/Opus。

        为什么不合成一整条:
        - CosyVoice 单次有字数上限,长文本必须分次合成;
        - 分次得到的多段 OGG 直接拼字节会产生带多个 BOS 页的非法容器,
          播放器(包括飞书)只能读出其中一段,剩下的内容直接丢掉
          (实测 491+109 字拼成的 188s 音频,ffmpeg 只能读到 31s);
        - 飞书语音气泡过长也不便收听。
        所以按目标时长切段,每段单独合成、单独发送。

        韵律参数优先级:函数入参 > TTSConfig 字段 > 模型默认。
        - instruction : free-style 自然语言指令(v3.5 系列支持),空字符串视为未设
        - speech_rate : 0.5~2.0,1.0 为原速
        - seed        : 随机种子,固定后同一段文字每次合成韵律一致
        """
        clean = strip_markdown(text)
        if not clean:
            raise ValueError("合成文本为空(可能整段都是代码块/图片)")

        eff_instruction = instruction if instruction is not None else self.config.instruction
        eff_rate = speech_rate if speech_rate is not None else self.config.speech_rate
        eff_seed = seed if seed is not None else self.config.seed

        base = max(15.0, float(max_sec or self.config.max_segment_sec))
        cap = max(1, int(max_segments or self.config.max_segments))
        limit = base
        # 内容长到按 base 切会超过 cap 条时,等比放宽每段时长(不丢内容也不刷屏);
        # 放宽幅度受 _RELAX_CEILING 与飞书 5 分钟硬上限双重封顶,再长就多发几条
        if cap * base * _INIT_CHARS_PER_SEC * _SEGMENT_FILL < len(clean):
            need = len(clean) / (cap * _INIT_CHARS_PER_SEC) / _SEGMENT_FILL
            limit = min(need, base * _RELAX_CEILING, max(base, _HARD_MAX_SEGMENT_SEC))
            log.info("回复 %d 字偏长,单段语音时长放宽到 %.0fs", len(clean), limit)

        units = _split_units(clean)
        segments: list[VoiceSegment] = []
        chars_per_sec = _INIT_CHARS_PER_SEC
        idx = 0
        while idx < len(units):
            budget = _segment_budget(limit, chars_per_sec)
            end = idx
            block = ""
            while end < len(units):
                if block and len(block) + len(units[end]) > budget:
                    # 剩下的凑不够一小段就并进本段,免得尾巴单独成一条几秒的语音
                    if sum(len(u) for u in units[end:]) > _MIN_SEGMENT_CHARS:
                        break
                block += units[end]
                end += 1
            if not block:                      # 单元本身就超预算,至少取一个
                block, end = units[idx], idx + 1

            opus, duration = self._synth_one(
                block, instruction=eff_instruction, speech_rate=eff_rate, seed=eff_seed
            )
            # 实测语速比预估慢就会超时:回退一半句子重合成本段(只重试一次)
            if duration > limit and end - idx > 1 and len(block) > _MIN_SEGMENT_CHARS:
                chars_per_sec = _clamp_rate(len(block) / duration)
                end = idx + max(1, (end - idx) // 2)
                block = "".join(units[idx:end])
                log.info(
                    "语音段超时(%.1fs > %.0fs),回退到 %d 字重合: %s",
                    duration, limit, len(block), block[:20],
                )
                opus, duration = self._synth_one(
                    block, instruction=eff_instruction, speech_rate=eff_rate, seed=eff_seed
                )
            chars_per_sec = _clamp_rate(len(block) / max(duration, 0.1))
            segments.append(VoiceSegment(opus=opus, duration=duration, text=block))
            idx = end
        return segments

    def _synth_one(
        self,
        chunk: str,
        *,
        instruction: str,
        speech_rate: float,
        seed: int,
    ) -> tuple[bytes, float]:
        """单段文本 → (OGG/Opus 二进制, 真实时长秒)。"""
        from dashscope.audio.tts_v2 import AudioFormat, SpeechSynthesizer

        kwargs = dict(
            model=self.config.model,
            voice=self.voice_id,
            format=AudioFormat.OGG_OPUS_16KHZ_MONO_32KBPS,
            speech_rate=speech_rate,
            seed=seed,
        )
        # instruction 为空字符串时不传,避免模型报错
        if instruction:
            kwargs["instruction"] = instruction
        synth = SpeechSynthesizer(**kwargs)
        audio = synth.call(chunk)
        if not audio:
            raise RuntimeError(
                f"CosyVoice 返回空音频 (requestId={synth.get_last_request_id()})"
            )
        return audio, opus_duration(audio)


def _segment_budget(limit_sec: float, chars_per_sec: float) -> int:
    """目标时长 → 本段字数预算。"""
    budget = int(limit_sec * chars_per_sec * _SEGMENT_FILL)
    return max(_MIN_SEGMENT_CHARS, min(_MAX_BLOCK_CHARS, budget))


def _clamp_rate(chars_per_sec: float) -> float:
    """实测语速限幅,避免异常值把后续切分带偏。"""
    return min(6.0, max(1.5, chars_per_sec))


def _split_units(text: str) -> list[str]:
    """切成最小朗读单元:先按句末标点/换行,单句仍超长再按逗号切。"""
    units: list[str] = []
    for piece in re.split(r"(?<=[。!?;?\n])", text):
        piece = piece.strip()
        if not piece:
            continue
        if len(piece) <= _MAX_UNIT_CHARS:
            units.append(piece)
            continue
        buf = ""
        for sub in re.split(r"(?<=[,,、:])", piece):
            if buf and len(buf) + len(sub) > _MAX_UNIT_CHARS:
                units.append(buf)
                buf = sub
            else:
                buf += sub
            # 一整串没标点的长文(数字/链接等)按字数硬切,保证单元不超上限
            while len(buf) > _MAX_UNIT_CHARS:
                units.append(buf[:_MAX_UNIT_CHARS])
                buf = buf[_MAX_UNIT_CHARS:]
        if buf.strip():
            units.append(buf)
    return units


def opus_duration(blob: bytes) -> float:
    """解析 OGG/Opus 容器算真实时长(秒):最后一页的 granulepos / 48000。

    只适用于单流容器(本模块每段都是单独合成、不拼接,天然满足);
    解析失败时按固定码率兜底估算。
    """
    try:
        idx = blob.rfind(b"OggS")
        if idx > 0 and idx + 16 <= len(blob):
            granulepos = int.from_bytes(blob[idx + 6 : idx + 14], "little", signed=True)
            if granulepos > 0:
                return granulepos / _OPUS_GRANULE_RATE
    except Exception:
        pass
    return len(blob) / _OPUS_BYTES_PER_SEC
