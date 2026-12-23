"""图像适配层:图片 → 模型能吃的形式。

主路径(原生多模态):主模型 qwen4-max 本身能看图,图片编成 base64 data URL
后与文字一起送入即可(见 image_data_url),不必转述,细节不失真。
退化路径(LLM_VISION=false):主模型换成纯文本模型时,由视觉模型
(Qwen-VL)先把图片转述成文字(见 VisionAdapter.describe)。
相册索引(VisionAdapter.caption):不论走哪条路径,图片入库后都用视觉模型
补写一段可检索的说明,存进 image_log.json 与 photo 维度档案(见 storage/photos.py)。
以上路径都不影响人格、记忆注入与工具——那些都在主模型那一层。
"""
import base64
import logging
import mimetypes
import os
import subprocess
import tempfile
from pathlib import Path

from openai import OpenAI

from assistant.config import VisionConfig

log = logging.getLogger("vision")

# 模型单图上限约 10MB,留出 base64 膨胀的余量;超限先压缩再送
MAX_IMAGE_BYTES = 8 * 1024 * 1024

# 转述要求:写给"看不到图的人",客观、完整、文字照抄,不猜不编
_DESCRIBE_PROMPT = """请客观描述这张图片,你的描述要给一个看不到图的人看。要求:
1. 先用一句话说明这是什么类型的图(生活照/手机截图/文档/票据/聊天记录/图表/证件等);
2. 再说清具体内容:画面里的人、场景、动作、物品,以及关键的数字、日期、金额;
3. 图里出现的文字要照抄出来(标题、正文、聊天内容、按钮、地址、姓名),不要翻译、不要改写;
4. 如果是聊天记录或截图,说明大致是谁在跟谁讲什么;
5. 看不清或不确定的地方直说"看不清",绝对不要猜测编造;
6. 用中文,只讲事实,不要评价、不要抒情、不要"这张图片展示了"之类的套话;
7. 分段说清就行,不要用 •、*、#、- 之类的列表符号或 Markdown 格式。"""

# 相册说明:写给"以后要靠它把这张图找回来"的检索索引,重点是人物、年代、场景
_CAPTION_PROMPT = """请给这张图片写一段相册索引用的说明,将来要靠这段文字把图片找回来。要求:
1. 先说图片类型(生活照/合影/儿童照/风景/宠物/手机截图/文档/票据等);
2. 说清画面里的人:几个、大致年龄段(婴儿/幼儿/儿童/少年/青年/中年/老人)、性别、在做什么、表情神态;
3. 说清场景与时间线索:室内还是户外、什么场合、季节、大致年代(从衣着、画质、物品判断;拿不准就写"年代不详");
4. 图里出现的文字、日期、地名照抄出来;
5. 看不清的地方直说"看不清",不要猜测编造,不要抒情、不要评价;
6. 用中文写成一到三段白话,不要用 •、*、#、- 之类的列表符号或 Markdown 格式;
7. 最后另起一行,给出 5 到 10 个检索关键词,用顿号隔开,以「关键词:」开头;
8. 如果图里是证件、病历、财务账户、密码、私人聊天截图这类不该给家人看的内容,再另起一行只写「隐私」两个字。"""

# 图片文件头 → 扩展名(飞书图片消息不带文件名,按二进制判断)
_MAGIC = (
    (b"\xff\xd8\xff", ".jpg"),
    (b"\x89PNG\r\n\x1a\n", ".png"),
    (b"GIF8", ".gif"),
    (b"BM", ".bmp"),
    (b"RIFF", ".webp"),  # RIFF....WEBP,前 4 字节足够区分
)


def guess_image_ext(data: bytes) -> str:
    """按文件头猜图片扩展名;认不出来时回落 .jpg(模型对格式不敏感)。"""
    for magic, ext in _MAGIC:
        if data[: len(magic)] == magic:
            return ext
    if b"ftypheic" in data[:32] or b"ftypheix" in data[:32]:
        return ".heic"
    return ".jpg"


_ffmpeg_path: str | None = None
_ffmpeg_checked = False


def find_ffmpeg() -> str | None:
    """获取 ffmpeg 可执行文件路径(全进程缓存),优先用 imageio-ffmpeg 内置二进制。"""
    global _ffmpeg_checked, _ffmpeg_path
    if _ffmpeg_checked:
        return _ffmpeg_path
    _ffmpeg_checked = True
    try:
        import imageio_ffmpeg

        _ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
        return _ffmpeg_path
    except ImportError:
        pass
    # 回退到系统 PATH 中的 ffmpeg
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, timeout=5)
        _ffmpeg_path = "ffmpeg"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        _ffmpeg_path = None
    return _ffmpeg_path


def image_data_url(path: Path | str) -> str:
    """把本地图片编成 base64 data URL(原生多模态入参)。

    超过体积上限时先用 ffmpeg 压到长边 2048 再编(临时文件用完即删,
    不动 images/ 里的一手原件);压不下来则抛异常,由调用方决定如何降级。
    """
    p = Path(path)
    data = p.read_bytes()
    mime = mimetypes.guess_type(p.name)[0] or (
        "image/png" if guess_image_ext(data) == ".png" else "image/jpeg"
    )
    shrunk: Path | None = None
    try:
        if len(data) > MAX_IMAGE_BYTES:
            shrunk = shrink_image(p, find_ffmpeg())
            if shrunk is None:
                raise ValueError(
                    f"图片过大({len(data) / 1024 / 1024:.1f}MB)且无法压缩"
                )
            data = shrunk.read_bytes()
            mime = "image/jpeg"
        return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
    finally:
        if shrunk is not None:
            shrunk.unlink(missing_ok=True)


def shrink_image(src: Path, ffmpeg_exe: str, max_side: int = 2048) -> Path | None:
    """超大图片用 ffmpeg 压成长边不超过 max_side 的 JPEG,输出到临时文件。

    返回临时文件路径(调用方负责删除);ffmpeg 不可用或压缩失败返回 None。
    """
    if not ffmpeg_exe:
        return None
    fd, tmp_name = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    dst = Path(tmp_name)
    try:
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i", str(src),
                "-vf", f"scale={max_side}:{max_side}:force_original_aspect_ratio=decrease",
                "-q:v", "3",
                str(dst),
            ],
            capture_output=True,
            timeout=60,
            check=True,
        )
        if dst.exists() and dst.stat().st_size > 0:
            log.info(
                "图片已压缩: %s (%d → %d bytes)",
                src.name,
                src.stat().st_size,
                dst.stat().st_size,
            )
            return dst
    except (subprocess.SubprocessError, OSError):
        log.exception("图片压缩失败: %s", src.name)
    dst.unlink(missing_ok=True)
    return None


class VisionAdapter:
    """视觉模型适配器:仅在主模型不能原生看图(LLM_VISION=false)时用作转述。"""

    def __init__(self, config: VisionConfig | None = None):
        self.config = config or VisionConfig()
        if not self.config.api_key:
            raise RuntimeError(
                "未找到 DASHSCOPE_API_KEY。请设置系统环境变量或在 .env 中配置。"
            )
        self._client = OpenAI(
            base_url=self.config.base_url, api_key=self.config.api_key
        )

    def describe(self, image_path: Path | str, hint: str = "") -> str:
        """看图说话:返回图片的客观文字转述。失败抛异常,由调用方决定如何降级。

        hint:用户随图发来的话,给视觉模型一点上下文(如"这个多少钱"),
        让它优先转述与问题相关的细节。
        """
        prompt = _DESCRIBE_PROMPT
        if hint.strip():
            prompt += f"\n\n用户发这张图时说的话:{hint.strip()}"
        return self._ask(image_path, prompt)

    def caption(self, image_path: Path | str, hint: str = "") -> str:
        """写相册索引用的说明(人物/年代/场景/关键词)。失败抛异常。

        与 describe 的区别:describe 是替这一轮对话转述细节,要全;caption 是给
        相册建目录,要能被"我小时候长什么样"这类问法检索到。
        """
        prompt = _CAPTION_PROMPT
        if hint.strip():
            prompt += f"\n\n发这张图时附的话:{hint.strip()}"
        return self._ask(image_path, prompt)

    def _ask(self, image_path: Path | str, prompt: str) -> str:
        """图片 + 提示词 → 视觉模型文本回复。"""
        resp = self._client.chat.completions.create(
            model=self.config.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": image_data_url(image_path)},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        text = (resp.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError("视觉模型返回空内容")
        return text
