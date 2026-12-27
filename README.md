# 知我 · Zhiwo

> **越用越懂你的本地个人 AI 助理。数据在你手里，记忆随使用生长。**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

🌐 **English**: [README.en.md](README.en.md)

🎬 **先看视频**：[【我和老婆各养了一个 AI，它俩替我们把架吵完了】](https://www.bilibili.com/video/BV1DASJz1Euv/)（B 站）——几分钟看懂知我是什么、为什么做它。

**知我**是一个跑在你自己机器上的个人 AI 助理。它陪你日常聊天、帮你查资料、处理事务，并在每一次使用中悄悄沉淀关于你的记忆——你的偏好、经历、说话习惯与思维方式。用得越久，它越懂你。所有数据存在本地 SQLite，可完整导出，不锁定任何厂商。

它和普通聊天机器人的区别在于四点：

- **使用即积累** — 记忆是日常使用的副产品，不需要你刻意"喂数据"或坚持写日记。
- **数据主权** — 纯文本 / 开放格式，本地存储，一键导出 JSON + Markdown，百年保存不锁定厂商。
- **家庭分身** — 给家人各建一个独立实例；家人来聊时，机器人以"你的数字分身"回应，用你的记忆陪他们。
- **多模态** — 文字、语音、图片、视频都能聊（基于通义千问原生多模态能力）。

> **关于长期愿景**：在日复一日的相处中真正理解一个人，未来有一天作为"他的延续"继续陪伴家人。这是一个数十年的方向，不是当下的承诺。当前阶段，它首先是一个**真正有用的日常助理**——先有用，才谈得上延续。

---

## 界面预览

> 以下为界面示意（示例数据，非真实运行截图）。

**飞书对话**：流式卡片回复，联网搜索注明来源，对话中自动沉淀记忆，可一键听语音。

![飞书对话示意](docs/images/feishu-chat.png)

**网页版**：左侧 SSE 流式对话，右侧档案与四区记忆管理，一键导出。

![网页版示意](docs/images/web-ui.png)

**使用看板**：按日 / 按月的提问统计（按人堆叠）、渠道分布、记忆结构与固化状态，只读、不额外调用大模型。

![使用看板示意](docs/images/dashboard.png)

## 为什么和通用聊天助手不一样

| 维度 | 通用聊天助手 | 知我 |
|------|--------------|------|
| 记忆 | 会话级或有限的长期记忆 | 四区记忆系统，随使用持续生长、可演化、可修正 |
| 数据归属 | 存在平台云端 | 本地 SQLite，可完整导出，你自己掌握 |
| 身份 | 单一助手 | 多实例隔离 + 家庭分身模式 |
| 采集方式 | 需要主动告知 | 被动采集，日常对话的副产品 |
| 矛盾处理 | 通常抹平 | 保留自相矛盾——那是人格最有信息量的部分 |

## 功能特性

- **四区记忆注入**：常驻区（核心画像 + 高重要度）→ 相关参考区（语义检索 + 联想扩散）→ 兜底区 → 潜伏区（按艾宾浩斯式衰减，永不删除，被检索命中仍可浮现）。
- **被动采集**：对话中自动提炼记忆，语义去重 / 合并 / 矛盾检测。
- **深潜式访谈**：AI 主动追问，五维了解你（`开始访谈`）。
- **夜间固化**：合并同类项、蒸馏情景、矛盾裁决、核心画像重建（用量驱动自动触发）。
- **多通道**：命令行 / 网页（SSE 流式）/ 飞书 / 企业微信。
- **使用看板**：网页端 `/dashboard`，对话统计 + 记忆与梳理两个只读页签，可观测记忆生长与固化过程。
- **多模态**：原生看图看视频、语音转写（Paraformer）、克隆音色语音回复（CosyVoice）。
- **联网搜索**：直连百炼 WebSearch MCP，关键信息注明来源。
- **相册索引**：发过的图片存原件建索引，可按语义检索找回。
- **家人转达**：让助理替你给家人的助理传话，带送达回执。
- **云端镜像 / 异地备份**（可选）：飞书多维表格单向同步、阿里云 OSS 增量备份。

## 快速开始（3 分钟）

**要求**：Python 3.10+，一个[阿里百炼](https://bailian.console.aliyun.com/) API Key。

```bash
# 1. 克隆与虚拟环境
git clone git@github.com:coinragdoll/AI_know_me.git
cd AI_know_me
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置凭证
cp .env.example .env
# 编辑 .env，至少填入 DASHSCOPE_API_KEY=sk-xxxx

# 4. 跑起来
python main.py cli --once "你好"   # 单轮问答，验证通路
python main.py cli                 # 命令行交互对话
python main.py web                 # 网页版 http://127.0.0.1:8000
```

> CLI 与网页版**只需一个百炼 API Key**，无需飞书应用。飞书 / 企业微信通道另需对应应用凭证（见下文）。

## 架构

```mermaid
flowchart TD
    subgraph 通道
        CLI[命令行]
        WEB[网页 FastAPI+SSE]
        FS[飞书 WebSocket]
        WC[企业微信]
    end
    CLI --> CORE
    WEB --> CORE
    FS --> CORE
    WC --> CORE
    CORE[核心引擎<br/>对话编排 / 工具循环 / 系统提示词]
    CORE --> MEM[四区记忆注入]
    CORE --> EXT[被动采集 + 去重/矛盾检测]
    CORE --> ADP[大模型适配层<br/>LLM / 视觉 / TTS]
    MEM --> DB[(本地 SQLite)]
    EXT --> DB
    CORE --> SEARCH[联网搜索 MCP]
    DB --> SYNC[多维表格镜像 / OSS 备份<br/>可选]
```

- **通道适配器**把各平台消息归一化后交给核心引擎；
- **核心引擎**编排对话、注入记忆、调用工具；
- **存储层**用本地 SQLite 持久化档案与对话，开放格式可导出；
- **适配层**对接通义千问（OpenAI 兼容接口，可替换其他模型）。

## 配置

全部配置来自环境变量 / `.env`，不硬编码。完整说明见 [`.env.example`](.env.example)。核心变量：

| 变量 | 必填 | 说明 |
|------|------|------|
| `DASHSCOPE_API_KEY` | 是 | 阿里百炼 API 密钥（主对话 / TTS / 转写 / embedding / 搜索） |
| `LLM_API_KEY` | 否 | 主 LLM 专用密钥；设了优先用，不设回落 `DASHSCOPE_API_KEY` |
| `LLM_BASE_URL` | 否 | 主 LLM 端点（默认百炼 OpenAI 兼容端点，可换其他兼容服务） |
| `LLM_MODEL_COMPLEX` | 否 | 复杂任务模型（主对话 / 工具 / 多模态，默认 `qwen4-max`） |
| `LLM_MODEL_SIMPLE` | 否 | 简单任务模型（摘要 / 提炼 / 去重，默认 `qwen3.8-flash`） |
| `FEISHU_APP_ID` / `FEISHU_APP_SECRET` | 飞书通道 | 飞书自建应用凭证 |
| `WECHAT_BOT_ID` / `WECHAT_BOT_SECRET` | 企业微信通道 | 企业微信智能机器人凭证 |
| `OSS_*` | 视频 / 备份 / 声音复刻 | 阿里云 OSS（未配置时视频自动退化为抽帧） |

## 接入飞书（主力通道，手把手）

飞书是体验最完整的通道（流式卡片、语音按钮、看图看视频）。步骤：

1. **创建应用**：[飞书开放平台](https://open.feishu.cn/) → 开发者后台 → 创建**企业自建应用**。
2. **拿凭证**：「凭证与基础信息」页取 App ID / App Secret，填入 `.env` 的 `FEISHU_APP_ID` / `FEISHU_APP_SECRET`。
3. **加机器人能力**：「应用功能 → 机器人」启用机器人。
4. **开权限**（「权限管理」）：
   - `im:message`：接收与发送消息；
   - `im:resource`：下载图片 / 语音 / 视频原件；
   - `im:message.group_msg`：获取群组所有消息（**敏感权限**，仅群聊模式 `FEISHU_GROUP_CHAT_ENABLED=true` 需要）；
   - `cardkit:card:write`：流式卡片（打字机效果）。
5. **配事件与回调**（「事件与回调」）：
   - 订阅方式选「**使用长连接接收回调**」（本项目无公网服务，靠 WebSocket 长连接）；
   - 添加事件 `im.message.receive_v1`（接收消息）；
   - 如需卡片上的「🔊 听语音」按钮，添加回调 `card.action.trigger`。
6. **发布版本**：权限 / 事件变更后需创建并发布新版本才生效。
7. **启动**：`python main.py feishu`。

> 具体权限名称与开通入口以飞书后台实际提示为准。群聊判定、流式卡片分段等细节见 `.env.example` 注释。

## 家庭分身与多实例

每个机器人会认人：

| 谁在聊 | 模式 | 行为 |
|--------|------|------|
| 主人 → 自己的机器人 | 助理模式 | 日常助理 + 沉淀主人档案 |
| 家人 → 这个机器人 | **分身模式** | 以"主人的数字分身"回应，用主人的记忆陪家人；内容按说话人标注沉淀，不会误记成主人偏好 |
| 陌生人 | 婉拒 | 礼貌拒绝，不记录任何记忆 |

绑定（在飞书里对机器人说）：

1. 主人发 `记住我是张三` → 绑定主人；
2. 主人发 `绑定家人 李四 妻子` → 李四下一次发消息自动被记住。

**多实例**：每个实例拥有完全隔离的数据、人格与凭证。给家人再建一个：

```bash
cp .env.example .env.wife                 # 填她自己的飞书应用凭证
# 创建 profiles/wife/persona.md（可从 profiles/me/persona.md 复制后定制）
python main.py cli --once "你好" --instance wife
python main.py feishu --instance wife     # 网页版自动用 8001 端口
```

身份簿在 `data/<实例>/family.json`，用飞书 union_id 认人（跨应用一致）。

## 对话中可用命令

| 命令 | 功能 |
|------|------|
| `开始访谈` / `/interview` | 启动深潜式访谈，AI 主动追问了解你 |
| `结束访谈` / `/stop` | 退出访谈，已回答部分自动沉淀 |
| `我的档案` / `/profile` | 查看已积累的档案概况 |
| `导出档案` / `/export` | 导出 JSON + Markdown 到 `data/export/` |
| `这条不要记` / `/forget` | 豁免上一轮对话，不入档案 |

## 使用看板

网页端访问 `/dashboard`（或右上角「📊 看板」），两个**只读**页签，不额外调用大模型：

- **对话统计**：按日 / 按月查看提问总数、活跃周期与渠道分布；柱状图按说话人堆叠并在条内显示条数；点某一天 / 某个月可下钻看到该周期的全部问题与精简回答。
- **记忆与梳理**：记忆总量、潜伏数量、向量索引、待裁决矛盾、维度 / 来源 / 类型结构、近 30 天记忆增长、最近入库记忆；以及每个实例的固化状态（上次运行 / 触发原因 / 静默累计 / 最近 24 小时对话数）、核心画像版本与最近运行报告。

固化（夜间梳理）由用量驱动：最近 24 小时对话超过阈值即触发，否则静默累计到一定天数再跑，把零散记忆合并、蒸馏、裁决矛盾并重建核心画像。

## 成本估算

知我本身免费开源，运行成本主要是大模型 API 调用费（按 token 计费）：

- **日常文字对话**：轻度使用每月大约几元到几十元人民币量级，取决于对话频率与回复长度；
- **语音 / 看图 / 看视频**：转写、视觉、视频理解另计，视频抽帧密度直接影响 token（见 `VIDEO_TARGET_FRAMES`）；
- **OSS**（可选）：少量存储与请求费用；
- 简单任务走 flash 档模型、夜间固化批量处理，都是为了压成本。

> 以上为量级估算，**实际以[百炼官网实时价格](https://bailian.console.aliyun.com/)为准**。可通过 `LLM_MODEL_SIMPLE`、思考预算、抽帧密度等参数调节开销。

## 数据与隐私

- **本地优先**：对话与档案存在你机器上的 SQLite，原件（语音 / 图片 / 视频）存本地目录，不默认上传云端。
- **可完整导出**：`导出档案` 输出开放的 JSON + Markdown，数据随时可迁移。
- **云端功能皆可选**：多维表格镜像、OSS 备份、视频签名 URL 均需你显式配置才启用。
- **尊重家人知情同意**：家庭分身会处理家人的对话与记忆。请在家人知情同意的前提下使用，并妥善保管导出数据。
- **密钥安全**：`.env` 已被 `.gitignore` 排除，切勿提交真实凭证；建议开启 GitHub Secret Scanning。

## 平台与边界

- **中国生态**：飞书、企业微信、阿里百炼主要面向国内用户。海外用户可改用其他 OpenAI 兼容模型（改 `LLM_BASE_URL` / `LLM_MODEL_*`），但飞书 / 企业微信通道需自行适配其他平台。
- **模型可替换**：适配层走 OpenAI 兼容接口，换模型只改环境变量，不改代码。
- **部署偏 Windows**：常驻脚本（`scripts/*.ps1`）面向 Windows 计划任务；macOS / Linux 可用 CLI / Web 通道，常驻需自行用 systemd / supervisor 等托管。

## 已知限制与路线图

- 当前为个人维护项目，精力有限，Issue 不保证及时回复；
- 部署脚本以 Windows 为主，跨平台常驻待完善；
- 欢迎贡献：其他通道适配（微信 / Telegram / Discord 等）、Docker 化、测试覆盖、文档改进。

## 参与贡献

欢迎 Issue 与 PR！请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)（issue-first 协作流程）。行为准则见 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)，安全问题请按 [SECURITY.md](SECURITY.md) 私密上报。

## 许可证

本项目采用 [MIT](LICENSE) 许可证。Copyright (c) 2026 罗祥。