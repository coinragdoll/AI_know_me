# 知我 · Phase 1 — 个人 AI 助理

> **一个以"使用即积累"为核心机制的个人 AI 助理。**
> 它为我工作、与我讨论、不断加深对"我"的刻画；
> 终局是在我不在之后，代替我继续陪伴我的家人。

详见 [PRD](docs/PRD.md)。

## 快速开始

```bash
# 1. 创建虚拟环境
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # macOS/Linux

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置凭证
cp .env.example .env
# 编辑 .env 填入你的飞书/大模型凭证

# 4. 启动
python main.py cli           # 命令行对话
python main.py web           # 网页版 http://127.0.0.1:8000
python main.py feishu        # 飞书机器人
python main.py wecom         # 企业微信机器人
python main.py sync          # 飞书多维表格全量对账
```

## 通道说明

| 命令 | 通道 | 说明 |
|------|------|------|
| `python main.py cli` | 命令行 | 本地调试，无需凭证 |
| `python main.py cli --once "你好"` | 单轮问答 | 适合自动化验证 |
| `python main.py web` | 网页 | `http://127.0.0.1:8000`，SSE 流式对话 + 档案管理 |
| `python main.py feishu` | 飞书 | 主力通道，自建应用 WebSocket 长连接 |
| `python main.py wecom` | 企业微信 | 备用通道，智能机器人长连接 |
| `python main.py sync` | 对账 | 飞书多维表格全量对账兜底 |

### 飞书机器人能读什么

| 消息类型 | 处理方式 |
|----------|----------|
| 文字 | 直接进对话 |
| 语音 | 下载原件 → 转 WAV 存 `data/<实例>/voice/` → Paraformer 转写 → 当文字对话，回复附转写标注 |
| 图片 / 图文混排 / 图片文件 | 下载原图存 `data/<实例>/images/` → 原图与你随图说的话一起送主模型（原生看图）→ 直接对话 |
| 视频 / 视频文件 | 下载原片存 `data/<实例>/videos/` → 传 OSS 换 1 小时签名 URL → `video_url` 与音轨转写一起送主模型 → 直接对话 |
| 其他（表情包、名片、合并转发等） | 婉拒并提示换个方式 |

主模型 `qwen4-max` 本身能看图，所以图片编成 base64 与文字同一条消息送入，不经转述、细节不失真；
人格、四区记忆注入、工具调用与被动采集全部照旧生效，对话记录里以 `[图片:文件名]` 标注，顺着名字就能找到原图。
上下文里只保留最近一轮的图（更早的降级成文字），免得 base64 每轮重传把请求撑大。

两条退化路径，无需改代码：

- `LLM_VISION=false`（主模型换成纯文本模型）或原生调用没出结果 → 自动改由视觉模型（Qwen-VL）把图转述成客观文字再对话，回复附“图片我看到的是…”摘要供核对；
- `VISION_ENABLED=false` → 图片只存盘留档不入模，机器人如实告知看图功能关着。

### 视频怎么读

`qwen4-max` 原生支持 `video_url`（公网 URL、时长 2 秒~2 小时、≤2GB），所以视频走的是和图片一样的原生路径：

1. 原片存 `data/<实例>/videos/`，写进 `video_log.json`（文件名、体积、时长、sha256、转写、OSS key、发送者）；
2. 传 OSS（key 与每日备份同一套规则 `ai-life/<实例>/videos/`，重传是幂等覆盖）换 1 小时签名 URL；
3. **百炼明确不理解视频里的声音**，所以音轨另外抽出来走 Paraformer 转写，以「（视频里的声音：…）」标注后与视频同一条消息送入 —— 画面和说话内容都不丢；
4. 抽帧密度 `fps` 按时长自适应（总帧数压在 `VIDEO_TARGET_FRAMES` 内），长视频自动抽稀；超过 `VIDEO_MAX_SECONDS` 只看前一段（顺手压到 720p 再传），并如实告知；
5. 看视频要等（实测 12 秒视频 48~85 秒），所以先回一句「视频收到了（156KB，12 秒），正在看…」，免得像是卡死。

人格、记忆注入、工具调用与被动采集全部照旧生效，对话记录里以 `[视频:文件名]` 标注；上下文里只保留最近一轮的视频（更早的降级成文字 —— 签名 URL 一小时就过期，留着下一轮只会报错）。

退化路径：

- OSS 未配置 / 上传失败 / 原生调用没出结果 → 自动改抽帧成图片序列走 `image_url`（不需要公网 URL，但实测慢得多：129s vs 48s）；
- `VIDEO_ENABLED=false` 或体积超 `VIDEO_MAX_MB` → 原片只存盘留档不入模，机器人如实告知。

## 家庭分身模式（家人和机器人聊天）

每个机器人会认人：

| 谁在聊 | 模式 | 说明 |
|--------|------|------|
| 主人 → 自己的机器人 | 助理模式 | 日常助理 + 沉淀自己的档案（默认行为） |
| 家人 → 这个机器人 | **分身模式** | 机器人以"主人的数字分身"回应，用主人的记忆陪家人聊；聊天内容按说话人标注沉淀（如「家人说……」），不会误记成主人的偏好 |
| 陌生人 | 婉拒 | 礼貌拒绝，不记录任何记忆 |

绑定（在飞书里对机器人说）：

1. 主人发 `记住我是张三` → 绑定主人为张三；
2. 主人发 `绑定家人 李四 妻子` → 李四下一次发消息（文字/语音/图片均可）自动被记住。

身份簿在 `data/<实例>/family.json`，用飞书 union_id 认人（跨应用一致）。
主人还可随时重发「记住我是…」改名字；`notify_feishu` 推送永远只发给主人。

## 对话中可用命令

| 命令 | 功能 |
|------|------|
| `开始访谈` / `/interview` | 启动深潜式访谈，AI 主动追问了解你 |
| `结束访谈` / `/stop` | 退出访谈模式，已回答部分自动沉淀 |
| `我的档案` / `/profile` | 查看已积累的档案概况 |
| `导出档案` / `/export` | 导出 JSON + Markdown 到 `data/export/` |
| `这条不要记` / `/forget` | 豁免上一轮对话，不入档案 |

## 项目结构

```
zhiwo/
├── main.py                  # 入口：多通道分发
├── assistant/
│   ├── core/                # 核心引擎
│   │   ├── assistant.py     # 对话编排、系统提示词、工具循环
│   │   ├── extraction.py    # 被动采集 + 语义去重/合并/矛盾检测
│   │   └── interview.py     # 深潜式访谈引擎（五维提问）
│   ├── storage/             # 持久化
│   │   ├── db.py            # SQLite 封装（线程安全）
│   │   ├── memory_store.py  # 灵魂档案仓储 + 进化日志 + 导出
│   │   ├── contacts.py      # 跨通道联系人
│   │   └── logfile.py       # 文件日志
│   ├── channels/            # 通道适配器
│   │   ├── feishu.py        # 飞书 WebSocket 长连接
│   │   ├── wecom.py         # 企业微信长连接
│   │   ├── web.py           # FastAPI + SSE + 档案管理 API
│   │   ├── cli.py           # 命令行调试
│   │   └── static/          # Web 前端
│   ├── adapters/            # 大模型适配层
│   │   ├── llm.py           # DashScope (qwen) OpenAI 兼容接口
│   │   ├── tts.py           # CosyVoice 克隆音色语音回复
│   │   └── vision.py        # 图像适配（base64 编码 / 超大图压缩 / Qwen-VL 转述退化路径）
│   ├── tools/               # 工具
│   │   └── search_client.py # 直连百炼联网搜索 MCP（Streamable HTTP，工具 bailian_web_search）
│   ├── sync/                # 云端镜像
│   │   └── bitable.py       # 飞书多维表格单向同步
│   └── config.py            # 全部配置来自环境变量
├── docs/
│   └── PRD.md               # 产品需求文档
├── profiles/                # 人格定义：每个实例一份，可单独定制
│   ├── me/persona.md        # 默认实例人格
│   └── wife/persona.md      # 家人实例人格（示例，按需自行创建）
├── scripts/
│   ├── install-service.ps1  # Windows 计划任务常驻（-Instance 支持多实例）
│   └── cleanup-processes.ps1
└── data/                    # 运行时数据（gitignore），按实例隔离
    └── <instance>/          # me（默认）/ wife / …
        ├── assistant.db     # SQLite 数据库
        ├── evolution_log.md # 进化日志
        ├── voice/           # 语音原件 + voice_log.json（转写留档）
        ├── images/          # 图片原件 + image_log.json（相册索引）
        ├── videos/          # 视频原件 + video_log.json（时长/转写/OSS key）
        ├── export/          # 导出目录
        └── bitable_sync.json # 多维表格同步状态
```

## 技术栈

- **LLM**: 阿里百炼 DashScope (qwen4-max)，OpenAI 兼容接口，可替换
- **语音/图像/视频**: CosyVoice 克隆音色回复 + Paraformer 转写 + qwen4-max 原生看图看视频（Qwen-VL 转述、抽帧序列兜底，同一 API Key）
- **对象存储**: 阿里云 OSS（异地备份原件 + 给视频/声音复刻换公网签名 URL）
- **存储**: SQLite（本地，无厂商锁定）
- **通道**: 飞书 lark-oapi / 企业微信 wecom-aibot-python-sdk / FastAPI
- **搜索**: MCP 协议 + DashScope 内置联网搜索
- **部署**: Windows 计划任务（`scripts/install-service.ps1`）

## 设计原则

1. **使用即积累** — 数据采集是日常使用的副产品
2. **助理价值优先** — 先是最有用的个人助理，才谈得上永生
3. **数据主权与百年保存** — 纯文本/开放格式，可完整导出，不锁定厂商
4. **与我共同演化** — 观点改变、记忆修正、演化轨迹保留
5. **矛盾不抹平** — 自相矛盾是人格最有信息量的部分

## 环境变量

参见 `.env.example`。核心变量：

| 变量 | 必填 | 说明 |
|------|------|------|
| `DASHSCOPE_API_KEY` | 是 | 阿里百炼按量 API 密钥（TTS/转写/embedding/搜索 MCP 用） |
| `LLM_API_KEY` | 否 | 主 LLM 专用密钥；设了就走它（如 Token Plan 套餐 sk-sp key），不设回落 `DASHSCOPE_API_KEY` |
| `LLM_BASE_URL` | 否 | 主 LLM 端点（默认百炼按量兼容端点；Token Plan 填 `https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1`） |
| `FEISHU_APP_ID` | 飞书通道 | 飞书自建应用 ID |
| `FEISHU_APP_SECRET` | 飞书通道 | 飞书自建应用密钥 |
| `WECHAT_BOT_ID` | 企业微信通道 | 企业微信机器人 ID |
| `WECHAT_BOT_SECRET` | 企业微信通道 | 企业微信机器人密钥 |
| `FEISHU_SYNC_ENABLED` | 否 | 多维表格镜像开关（true/false） |
| `LLM_MODEL_COMPLEX` | 否 | 复杂任务模型名（主对话、工具决策、多模态；默认 qwen4-max） |
| `LLM_MODEL_SIMPLE` | 否 | 简单任务模型名（摘要压缩、提炼、去重判断；默认 qwen3.8-flash） |
| `LLM_VISION` | 否 | 主模型能否原生看图（默认 true；置 false 则图片改走视觉模型转述） |
| `VISION_ENABLED` | 否 | 看图总开关（默认 true；置 false 则图片只存盘不入模） |
| `VISION_MODEL` | 否 | 退化转述用的视觉模型名（默认 qwen3-vl-plus） |
| `VIDEO_ENABLED` | 否 | 看视频总开关（默认 true；置 false 则视频只存盘不入模） |
| `VIDEO_TRANSCRIBE` | 否 | 是否抽视频音轨转写（默认 true；模型听不见视频里的声音，关掉就只看画面） |
| `VIDEO_TARGET_FRAMES` / `VIDEO_MAX_FPS` | 否 | 抽帧密度（默认 60 帧 / fps 上限 2；帧数直接决定 token 与耗时） |
| `VIDEO_MAX_SECONDS` / `VIDEO_MAX_MB` | 否 | 只看前 N 秒（默认 600）/ 超 N MB 只存盘（默认 200） |
| `OSS_ENDPOINT` `OSS_BUCKET` `OSS_ACCESS_KEY_ID` `OSS_ACCESS_KEY_SECRET` | 视频/备份/声音复刻 | 阿里云 OSS；视频理解靠它换公网签名 URL，未配置时自动退化成抽帧 |

## 多实例（给家人再做一个）

每个实例拥有完全隔离的数据、人格与凭证，互不可见：

| 项 | 默认实例（me） | 示例（wife） |
|------|--------------|--------------|
| 凭证文件 | `.env` | `.env.wife`（未覆盖项回落 `.env`） |
| 数据目录 | `data/me/` | `data/wife/` |
| 人格 | `profiles/me/persona.md` | `profiles/wife/persona.md` |
| 日志 | `logs/me/` | `logs/wife/` |
| Web 端口 | 8000 | 8001（`--port` 可覆盖） |

为新实例部署：

```bash
# 1. 为她新建一个飞书自建应用，创建私有凭证文件
cp .env.example .env.wife    # 填入她的 FEISHU_APP_ID / FEISHU_APP_SECRET

# 2. 写她的人格文件（可从 profiles/me/persona.md 复制后定制）

# 3. 启动并验证
python main.py cli --once "你好" --instance wife
python main.py feishu --instance wife

# 4. 注册常驻计划任务
powershell -ExecutionPolicy Bypass -File scripts\install-service.ps1 -Instance wife
```

**家庭视图**：在某个实例的 `profiles/<名>/` 下放一个 `family_view` 文件，
该实例的网页端顶部就会出现切换页签，可**只读**查看其他实例的对话历史与档案概况
（每 20 秒自动刷新；默认只有 `me` 开启，家人的页面看不到你的记录）。

## License

本项目采用 [MIT](LICENSE) 许可证。Copyright (c) 2026 罗祥。