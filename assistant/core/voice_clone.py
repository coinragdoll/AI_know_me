"""CosyVoice 声音复刻:自动挑主人本人的语音样本、拼接、上传 OSS、注册音色。

设计要点:
- 样本源:data/<instance>/voice/ 里已有的 wav(飞书语音下载后 ffmpeg 转过 16kHz/mono/s16),
  按 voice_log.json 里的 sender_open_id 精确过滤,只留主人本人;
- "尽量多用上":CosyVoice max_prompt_audio_length 上限 30 秒,采用贪心拼接
  多条 5~15 秒的完整句,让参考音频覆盖尽可能多的说话风格与音素;
- 公网 URL:CosyVoice create_voice 强制要求音频 URL 公网可达,复用现有 OSS 桶
  (与语音备份同一凭证),用 1 小时签名 URL 提交,注册成功后 URL 即失效不影响后续;
- 预处理:enable_preprocess + enable_volume_normalization 都开启,因为飞书 amr
  转来的样本压缩损失+环境噪音+多条音量不一致,交给百炼先降噪规整;
- 缓存:voice_id 落 data/<instance>/voice_clone.json,含 target_model 绑定信息,
  TTS_MODEL 变更后适配器会自动拒绝复用旧 voice_id。

用法:
    python main.py voice-clone --instance me
    python main.py voice-clone --instance wife
    python main.py voice-clone --instance me --dry-run   # 只挑样本不注册
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from assistant.config import INSTANCE, TTSConfig
from assistant.storage.db import DATA_DIR

log = logging.getLogger("voice_clone")

VOICE_DIR = DATA_DIR / "voice"
VOICE_LOG = VOICE_DIR / "voice_log.json"
FAMILY_FILE = DATA_DIR / "family.json"
CACHE_FILE = DATA_DIR / "voice_clone.json"

# CosyVoice 复刻接口(华北2/北京地域,与 dashscope SDK 默认域名一致)
CREATE_VOICE_URL = "https://dashscope.aliyuncs.com/api/v1/services/audio/tts/customization"

# 拼接目标时长:上限 30 秒,留 2 秒余量给容器元数据
TARGET_TOTAL_SEC = 28.0
MIN_SAMPLE_SEC = 4.0        # 太短的样本信息量不足,跳过
MAX_SINGLE_SEC = 28.0       # 单条超过这个时长的截断到 28 秒
MIN_TRANSCRIPT_CHARS = 6    # transcript 少于 6 字的多为语气词,跳过
# 单条优先阈值:候选里有一条时长 >= 此值且打分靠前,直接用它不拼接
# (拼接会引入韵律断裂,声纹一致性反而不如单条连续陈述)
SINGLE_PREFER_SEC = 15.0
# 单条优先搜索窗口:在前 N 个高分候选里找最长的达标样本
SINGLE_PREFER_TOP_N = 5
# 手动录制的高质量样本文件名(放在 data/<inst>/voice/ 下),存在则优先使用
MANUAL_CLONE_NAME = "manual_clone.wav"

# 纯语气词/短应答,即便达到长度也不算"完整句子"
_STOPWORDS = {
    "嗯", "哦", "啊", "呃", "唉", "喂", "诶",
    "嗯嗯", "哦哦", "好的", "好", "行", "对", "是", "不是",
    "嗯,好", "嗯,知道了", "我知道了", "好的,知道了",
}


@dataclass
class Sample:
    path: Path
    duration: float
    transcript: str
    score: float = 0.0


@dataclass
class CloneResult:
    voice_id: str
    target_model: str
    prefix: str
    sample_files: list[str] = field(default_factory=list)
    sample_duration_sec: float = 0.0
    oss_key: str = ""
    created_at: str = ""


# ---------------------------------------------------------------------------
# 样本挑选
# ---------------------------------------------------------------------------

def _wav_duration(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as w:
            return w.getnframes() / w.getframerate()
    except Exception:
        return 0.0


def _load_owner_identity() -> tuple[str, str]:
    """返回 (主人 open_id, 主人姓名);family.json 缺失时抛异常。"""
    if not FAMILY_FILE.exists():
        raise RuntimeError(
            f"未找到 {FAMILY_FILE}:请先在飞书里发送「记住我是<名字>」绑定主人"
        )
    data = json.loads(FAMILY_FILE.read_text(encoding="utf-8"))
    owner = data.get("owner") or {}
    open_id = owner.get("open_id", "")
    name = owner.get("name", "")
    if not open_id:
        raise RuntimeError("family.json 里 owner.open_id 为空,无法定位主人语音")
    return open_id, name


def _score_sample(s: Sample) -> float:
    """样本打分:越高越优先入选。

    策略调整(2026-09):
    - 时长偏好从 6~12 秒改为 12~25 秒:更长的连续陈述能保留更完整的韵律,
      且有机会命中 SINGLE_PREFER_SEC 阈值走"单条不拼接"路径;
    - transcript 长度偏好 25~60 字(对应 12~25 秒的自然语速);
    - 完整句(以句号结尾)加分,疑问/感叹略降分(情绪起伏大会带进复刻音色)。
    """
    tlen = len(s.transcript)
    score = 0.0
    # transcript 长度:25~60 字区间给满分,区间外线性衰减
    if 25 <= tlen <= 60:
        score += 3.0
    elif tlen < 25:
        score += 3.0 * (tlen / 25)
    else:
        score += 3.0 * max(0.0, 1 - (tlen - 60) / 60)
    # 时长:12~25 秒区间给满分
    if 12 <= s.duration <= 25:
        score += 2.5
    elif s.duration < 12:
        score += 2.5 * (s.duration / 12)
    else:
        score += 2.5 * max(0.0, 1 - (s.duration - 25) / 15)
    # 完整句加分
    if s.transcript.endswith(("。", "?", "!", "?", "!")):
        score += 1.0
    # 疑问/感叹略降分
    if s.transcript.endswith(("?", "?")):
        score -= 0.5
    return score


def pick_samples() -> list[Sample]:
    """从 voice_log.json 挑主人本人的候选样本,按打分降序返回。

    若 data/<inst>/voice/manual_clone.wav 存在(用户手动录制的高质量样本),
    直接返回它作为唯一候选,跳过自动挑选。
    """
    # 手动样本优先
    manual = VOICE_DIR / MANUAL_CLONE_NAME
    if manual.exists():
        dur = _wav_duration(manual)
        if dur < MIN_SAMPLE_SEC:
            raise RuntimeError(
                f"{manual} 时长仅 {dur:.1f} 秒,低于 {MIN_SAMPLE_SEC} 秒下限,"
                "请重新录制 25~30 秒的连续陈述"
            )
        s = Sample(
            path=manual,
            duration=min(dur, MAX_SINGLE_SEC),
            transcript="(手动录制样本)",
            score=99.0,
        )
        log.info("检测到手动录制样本 %s (%.1f 秒),优先使用", manual.name, dur)
        return [s]

    if not VOICE_LOG.exists():
        raise RuntimeError(f"未找到 {VOICE_LOG}:实例还没有收到过语音消息")
    entries = json.loads(VOICE_LOG.read_text(encoding="utf-8"))
    owner_oid, owner_name = _load_owner_identity()

    candidates: list[Sample] = []
    for e in entries:
        # 归属过滤:open_id 精确匹配主人;open_id 缺失时按 sender_name 兜底
        sender_oid = e.get("sender_open_id", "") or ""
        sender_name = e.get("sender_name", "") or ""
        if sender_oid:
            if sender_oid != owner_oid:
                continue
        elif sender_name not in (owner_name, owner_name.replace("汪", "")):
            continue

        transcript = (e.get("transcript") or "").strip()
        if len(transcript) < MIN_TRANSCRIPT_CHARS:
            continue
        if transcript in _STOPWORDS:
            continue
        # 只保留标点/中文/字母数字,过滤纯表情或特殊符号
        if not re.search(r"[\u4e00-\u9fa5a-zA-Z0-9]", transcript):
            continue

        base = e["filename"].rsplit(".", 1)[0]
        wav = VOICE_DIR / f"{base}.wav"
        if not wav.exists():
            continue
        dur = _wav_duration(wav)
        if dur < MIN_SAMPLE_SEC:
            continue

        s = Sample(path=wav, duration=min(dur, MAX_SINGLE_SEC), transcript=transcript)
        s.score = _score_sample(s)
        candidates.append(s)

    # 打分相同时优先选时长更长的,让单条优先策略更容易命中
    candidates.sort(key=lambda x: (x.score, x.duration), reverse=True)
    return candidates


def select_concat_plan(candidates: list[Sample]) -> list[Sample]:
    """挑选方案:
    1. 在前 SINGLE_PREFER_TOP_N 个高分候选里找时长 >= SINGLE_PREFER_SEC 的最长一条,
       直接用它单条(截断到 TARGET_TOTAL_SEC),避免拼接引入的韵律断裂;
    2. 否则贪心拼接:按分数从高到低选,累计时长不超过 TARGET_TOTAL_SEC。
    """
    if not candidates:
        return []

    # 单条优先:在前 N 个高分候选里找最长的达标样本
    top_pool = candidates[:SINGLE_PREFER_TOP_N]
    long_ones = [s for s in top_pool if s.duration >= SINGLE_PREFER_SEC]
    if long_ones:
        best = max(long_ones, key=lambda s: s.duration)
        dur = min(best.duration, TARGET_TOTAL_SEC)
        s = Sample(path=best.path, duration=dur, transcript=best.transcript, score=best.score)
        log.info(
            "命中单条优先策略:%s (%.1f 秒),不拼接",
            s.path.name, dur,
        )
        return [s]

    # 贪心拼接
    chosen: list[Sample] = []
    total = 0.0
    for s in candidates:
        if total + s.duration > TARGET_TOTAL_SEC:
            # 已经装了 20 秒以上就不再为小样本继续挤
            if total >= TARGET_TOTAL_SEC - 8:
                continue
            # 否则截断该样本填满剩余空间
            remain = TARGET_TOTAL_SEC - total
            if remain >= MIN_SAMPLE_SEC:
                s2 = Sample(
                    path=s.path, duration=remain, transcript=s.transcript, score=s.score
                )
                chosen.append(s2)
                total += remain
            break
        chosen.append(s)
        total += s.duration
        if total >= TARGET_TOTAL_SEC - 2:
            break
    return chosen


# ---------------------------------------------------------------------------
# 音频拼接
# ---------------------------------------------------------------------------

def _get_ffmpeg() -> str:
    """与 feishu.py 保持一致:优先用 imageio-ffmpeg 内置二进制。"""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    # 回退系统 ffmpeg
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, timeout=5)
        return "ffmpeg"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        raise RuntimeError(
            "未找到 ffmpeg:请 pip install imageio-ffmpeg 或安装系统 ffmpeg"
        )


def concat_samples(samples: list[Sample], out_path: Path) -> float:
    """用 ffmpeg filter_complex 拼接多条 wav(必要时截断末条),返回实际时长。

    前处理:每条输入先过 highpass=80Hz 去掉低频噪音(空调嗡嗡/手持震动),
    再做 atrim 截断。百炼侧 enable_preprocess 会进一步降噪,这里只做最保守的
    高通滤波,避免过度处理削弱人声。
    """
    if not samples:
        raise RuntimeError("没有可用样本")
    ffmpeg = _get_ffmpeg()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    args = [ffmpeg, "-y"]
    for s in samples:
        args.extend(["-i", str(s.path)])

    # 构造 filter_complex:每条输入 highpass → atrim → concat
    parts: list[str] = []
    concat_inputs = ""
    for i, s in enumerate(samples):
        need_trim = s.duration < _wav_duration(s.path) - 0.1
        chain = f"[{i}:a]highpass=f=80"
        if need_trim:
            chain += f",atrim=0:{s.duration:.2f}"
        chain += f",asetpts=PTS-STARTPTS[a{i}]"
        parts.append(chain)
        concat_inputs += f"[a{i}]"
    parts.append(f"{concat_inputs}concat=n={len(samples)}:v=0:a=1[out]")
    filter_str = ";".join(parts)

    args.extend(
        [
            "-filter_complex",
            filter_str,
            "-map",
            "[out]",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-sample_fmt",
            "s16",
            str(out_path),
        ]
    )
    log.info("拼接 %d 条样本 → %s", len(samples), out_path.name)
    result = subprocess.run(args, capture_output=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg 拼接失败: {result.stderr.decode(errors='replace')[-500:]}"
        )
    return _wav_duration(out_path)


# ---------------------------------------------------------------------------
# OSS 上传 + 签名 URL
# ---------------------------------------------------------------------------

def upload_to_oss(local_path: Path) -> tuple[str, str]:
    """上传到 OSS 并生成 1 小时签名 URL,返回 (oss_key, signed_url)。"""
    endpoint = os.getenv("OSS_ENDPOINT", "")
    bucket_name = os.getenv("OSS_BUCKET", "")
    ak = os.getenv("OSS_ACCESS_KEY_ID", "")
    sk = os.getenv("OSS_ACCESS_KEY_SECRET", "")
    if not (endpoint and bucket_name and ak and sk):
        raise RuntimeError(
            "OSS 未配置:CosyVoice 复刻需要公网 URL,请在 .env 设置 "
            "OSS_ENDPOINT / OSS_BUCKET / OSS_ACCESS_KEY_ID / OSS_ACCESS_KEY_SECRET"
        )
    try:
        import oss2
    except ImportError:
        raise RuntimeError("oss2 未安装:pip install oss2")

    bucket = oss2.Bucket(oss2.Auth(ak, sk), endpoint, bucket_name)
    ts = time.strftime("%Y%m%d_%H%M%S")
    key = f"ai-life/{INSTANCE}/voice_clone/sample_{ts}.wav"
    bucket.put_object_from_file(key, str(local_path))
    # slash_safe=True 保留 key 里的斜杠不转义,签名 URL 才能被 CosyVoice 正确 GET
    url = bucket.sign_url("GET", key, 3600, slash_safe=True)
    log.info("已上传音色样本到 OSS: %s", key)
    return key, url


# ---------------------------------------------------------------------------
# 调 CosyVoice create_voice
# ---------------------------------------------------------------------------

def create_voice(audio_url: str, target_model: str, prefix: str) -> str:
    """调用百炼声音复刻 API,返回 voice_id。"""
    api_key = os.getenv("DASHSCOPE_API_KEY", "")
    if not api_key:
        raise RuntimeError("未找到 DASHSCOPE_API_KEY")
    try:
        import httpx
    except ImportError:
        raise RuntimeError("httpx 未安装:pip install httpx")

    payload = {
        "model": "voice-enrollment",
        "input": {
            "action": "create_voice",
            "target_model": target_model,
            "prefix": prefix,
            "url": audio_url,
            # 上限 30 秒,我们拼到 28 秒正好吃满
            "max_prompt_audio_length": 30.0,
            # 飞书 amr 转来的样本有压缩损失和环境噪音,开启预处理
            "enable_preprocess": True,
            # 多条拼接音量不齐,统一归一化
            "enable_volume_normalization": "true",
        },
    }
    with httpx.Client(timeout=60) as client:
        resp = client.post(
            CREATE_VOICE_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
    if resp.status_code != 200:
        raise RuntimeError(
            f"create_voice 失败: HTTP {resp.status_code}, {resp.text[:500]}"
        )
    data = resp.json()
    # 返回体:{'output': {'voice_id': '...'}, 'request_id': '...', 'usage': {...}}
    voice_id = (data.get("output") or {}).get("voice_id", "")
    if not voice_id:
        raise RuntimeError(f"create_voice 响应里没有 voice_id: {data}")
    return voice_id


# ---------------------------------------------------------------------------
# 缓存
# ---------------------------------------------------------------------------

def save_cache(result: CloneResult) -> None:
    CACHE_FILE.write_text(
        json.dumps(
            {
                "voice_id": result.voice_id,
                "target_model": result.target_model,
                "prefix": result.prefix,
                "sample_files": result.sample_files,
                "sample_duration_sec": round(result.sample_duration_sec, 2),
                "oss_key": result.oss_key,
                "created_at": result.created_at,
                "instance": INSTANCE,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def load_cached_voice_id() -> str:
    if not CACHE_FILE.exists():
        return ""
    try:
        data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        return data.get("voice_id", "") or ""
    except (json.JSONDecodeError, OSError):
        return ""


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def register_voice(dry_run: bool = False) -> CloneResult:
    """端到端注册音色:挑样本 → 拼接 → 上传 → 创建 → 缓存。"""
    cfg = TTSConfig()
    _, owner_name = _load_owner_identity()
    log.info("实例 %s 主人 %s,开始注册 CosyVoice 音色", INSTANCE, owner_name)

    candidates = pick_samples()
    if not candidates:
        raise RuntimeError(
            "挑不出可用样本:请确认 data/%s/voice/ 里有主人本人、时长>=4秒、"
            "transcript>=6字的语音" % INSTANCE
        )
    log.info("候选样本 %d 条,前 5 条打分:", len(candidates))
    for s in candidates[:5]:
        log.info(
            "  %.2f分 %5.1fs %s | %s",
            s.score,
            s.duration,
            s.path.name,
            s.transcript[:40],
        )

    plan = select_concat_plan(candidates)
    total = sum(s.duration for s in plan)
    log.info("拼接计划:%d 条,预计 %.1f 秒", len(plan), total)
    for s in plan:
        log.info("  %5.1fs %s | %s", s.duration, s.path.name, s.transcript[:40])

    if dry_run:
        return CloneResult(
            voice_id="",
            target_model=cfg.model,
            prefix="",
            sample_files=[s.path.name for s in plan],
            sample_duration_sec=total,
        )

    if len(plan) < 1:
        raise RuntimeError("没有可用样本")
    # 单条策略下允许 len(plan)==1(命中 SINGLE_PREFER_SEC 或 manual_clone);
    # 拼接策略下仍要求 >=2 条,否则信息量太少
    if len(plan) < 2 and plan[0].duration < SINGLE_PREFER_SEC:
        raise RuntimeError(
            f"可用样本仅 {len(plan)} 条且时长 {plan[0].duration:.1f} 秒 < "
            f"{SINGLE_PREFER_SEC} 秒,拼接后信息量太少;"
            "请让主人多发几条 5 秒以上的完整句子,或录一段 manual_clone.wav"
        )

    # 拼接
    ts = time.strftime("%Y%m%d_%H%M%S")
    concat_path = VOICE_DIR / f"_clone_sample_{ts}.wav"
    actual_dur = concat_samples(plan, concat_path)
    log.info("拼接完成: %s (%.1f 秒)", concat_path.name, actual_dur)

    try:
        # 上传 OSS 拿签名 URL
        oss_key, signed_url = upload_to_oss(concat_path)

        # 调 CosyVoice 创建音色
        # prefix 只允许字母数字下划线,用 ai<instance> 保证唯一
        prefix = f"ai{INSTANCE}"
        voice_id = create_voice(signed_url, cfg.model, prefix)
        log.info("音色创建成功: %s", voice_id)
    finally:
        # 拼接的临时 wav 保留(便于日后审计/复现),但改名标记
        try:
            final_path = VOICE_DIR / f"clone_sample_{ts}.wav"
            concat_path.rename(final_path)
        except OSError:
            final_path = concat_path

    result = CloneResult(
        voice_id=voice_id,
        target_model=cfg.model,
        prefix=prefix,
        sample_files=[s.path.name for s in plan],
        sample_duration_sec=actual_dur,
        oss_key=oss_key,
        created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    save_cache(result)
    log.info("已缓存 voice_id 到 %s", CACHE_FILE)
    return result
