# Zhiwo (知我) — a local-first personal AI assistant that learns you

> **The more you use it, the better it knows you. Your data stays yours; memory grows with everyday use.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

🌐 中文版：[README.md](README.md)

🎬 **Video intro (Chinese, Bilibili)**: [We each raised an AI — and they had the argument for us](https://www.bilibili.com/video/BV1DASJz1Euv/) — a quick look at what Zhiwo is and why I built it.

## It had the arguments for us

Most of the friction between my wife and me was never about right or wrong — it was "I thought" vs "you thought": when the baby can start salt, who's free on the weekend, who actually said that thing last time. Each holding a version, drifting apart.

Then we each raised an AI. Now, when we disagree, we let it check the facts and dig up what we actually said, put the evidence on the table, and compare notes with the result — many arguments get defused by facts before they even start. It remembers each of our preferences, relays messages without distortion, never drops a reminder.

Slowly we stopped being two people pulling against each other and became comrades side by side: hand the checking, note-keeping, and message-relaying to it, and keep the patience and the kind words for each other.

Zhiwo is like a chariot we share — it rolls over the small frictions of daily life so we can free our hands and look ahead, together.

---

**Zhiwo** is a personal AI assistant that runs on your own machine. It chats with you, looks things up, and handles everyday tasks — while quietly accumulating memory about you along the way: your preferences, experiences, speaking style, and way of thinking. The longer you use it, the better it understands you. All data lives in a local SQLite database, is fully exportable, and is never locked to any vendor.

What makes it different from a generic chatbot:

- **Use = accumulation** — memory is a by-product of daily use; no need to deliberately "feed" it data or keep a diary.
- **Data sovereignty** — plain text / open formats, local storage, one-click export to JSON + Markdown.
- **Family avatars** — create a separate, isolated instance for each family member; when they chat, the bot replies as *your digital twin*, using your memories to keep them company.
- **Multimodal** — text, voice, images, and video (built on Qwen's native multimodal capabilities).

> **Long-term vision**: to truly understand a person through years of daily interaction, and one day continue as "their continuation" to keep their family company. This is a decades-long direction, not a present-day promise. Today, it is first and foremost a **genuinely useful everyday assistant**.

---

## Preview

> Illustrative mockups with sample data, not real runtime screenshots.

**Feishu (Lark) chat** — streaming card replies, web search with cited sources, memory captured mid-conversation, one-tap voice playback.

![Feishu chat](docs/images/feishu-chat.png)

**Web UI** — SSE streaming chat on the left, profile and four-zone memory management on the right, one-click export.

![Web UI](docs/images/web-ui.png)

**Dashboard** — daily/monthly question stats (stacked per person), channel breakdown, memory structure and consolidation status. Read-only, no extra LLM calls.

![Dashboard](docs/images/dashboard.png)

## How it differs from a generic assistant

| Aspect | Generic chatbot | Zhiwo |
|--------|-----------------|-------|
| Memory | Session-level or limited long-term | Four-zone memory system; grows, evolves, and is correctable |
| Data ownership | Stored in the platform's cloud | Local SQLite, fully exportable, yours |
| Identity | A single assistant | Multi-instance isolation + family avatar mode |
| Capture | You must tell it explicitly | Passive capture as a by-product of conversation |
| Contradictions | Usually smoothed away | Preserved — contradictions are the most informative part of a personality |

## Features

- **Four-zone memory injection**: resident zone (core profile + high importance) → relevant-reference zone (semantic retrieval + associative spread) → fallback zone → latent zone (Ebbinghaus-style decay; never deleted, can resurface when retrieved).
- **Passive capture**: auto-extracts memories from chat, with semantic dedup / merge / contradiction detection.
- **Deep interview**: the AI proactively asks questions to understand you across five dimensions (`开始访谈`).
- **Nightly consolidation**: merge similar items, distill episodes, adjudicate contradictions, rebuild the core profile (usage-driven).
- **Multiple channels**: CLI / Web (SSE) / Feishu / WeCom.
- **Dashboard**: read-only observability of memory growth and consolidation at `/dashboard`.
- **Multimodal**: native image/video understanding, voice transcription (Paraformer), cloned-voice replies (CosyVoice).
- **Web search**: via Bailian WebSearch MCP, with sources cited.
- **Photo archive**: originals stored and indexed; retrieve them semantically.
- **Family relay**: ask your assistant to pass a message to a family member's assistant, with delivery receipts.
- **Cloud mirror / off-site backup** (optional): one-way sync to a Feishu Bitable, incremental backup to Alibaba Cloud OSS.

## Quick start (3 minutes)

**Requirements**: Python 3.10+, an [Alibaba Bailian](https://bailian.console.aliyun.com/) API key.

```bash
git clone git@github.com:coinragdoll/AI_know_me.git
cd AI_know_me
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
cp .env.example .env
# edit .env, set at least DASHSCOPE_API_KEY=sk-xxxx

python main.py cli --once "hello"   # single turn, verify the pipeline
python main.py cli                  # interactive CLI
python main.py web                  # web UI at http://127.0.0.1:8000
```

> CLI and Web need **only a Bailian API key** — no Feishu app required. Feishu / WeCom channels need their own app credentials (below).

## Architecture

```mermaid
flowchart TD
    CLI[CLI] --> CORE
    WEB[Web FastAPI+SSE] --> CORE
    FS[Feishu WebSocket] --> CORE
    WC[WeCom] --> CORE
    CORE[Core engine<br/>orchestration / tool loop / system prompt]
    CORE --> MEM[Four-zone memory injection]
    CORE --> EXT[Passive capture + dedup/contradiction]
    CORE --> ADP[Model adapters<br/>LLM / vision / TTS]
    MEM --> DB[(Local SQLite)]
    EXT --> DB
    CORE --> SEARCH[Web search MCP]
    DB --> SYNC[Bitable mirror / OSS backup<br/>optional]
```

## Configuration

All config comes from environment variables / `.env` — nothing hardcoded. See [`.env.example`](.env.example). Key variables:

| Variable | Required | Description |
|----------|----------|-------------|
| `DASHSCOPE_API_KEY` | Yes | Bailian API key (chat / TTS / transcription / embedding / search) |
| `LLM_API_KEY` | No | Dedicated key for the main LLM; falls back to `DASHSCOPE_API_KEY` |
| `LLM_BASE_URL` | No | Main LLM endpoint (default Bailian OpenAI-compatible; swappable) |
| `LLM_MODEL_COMPLEX` | No | Model for complex tasks (default `qwen4-max`) |
| `LLM_MODEL_SIMPLE` | No | Model for simple tasks (default `qwen3.8-flash`) |
| `FEISHU_APP_ID` / `FEISHU_APP_SECRET` | Feishu | Feishu self-built app credentials |
| `WECHAT_BOT_ID` / `WECHAT_BOT_SECRET` | WeCom | WeCom bot credentials |
| `OSS_*` | Video / backup / voice clone | Alibaba Cloud OSS (video falls back to frame extraction if unset) |

## Feishu (Lark) setup

1. Create a **self-built enterprise app** at the [Feishu Open Platform](https://open.feishu.cn/).
2. Copy App ID / App Secret into `.env`.
3. Enable the **Bot** capability.
4. Grant permissions: `im:message`, `im:resource`, `cardkit:card:write`; add `im:message.group_msg` (sensitive) only for group mode.
5. Under **Events & Callbacks**, choose **long-connection (WebSocket)** delivery; subscribe to `im.message.receive_v1`; add `card.action.trigger` for the voice button.
6. Publish a new app version, then run `python main.py feishu`.

> Exact permission names follow the Feishu console. See `.env.example` for group-judgment and streaming-card details.

## Family avatars & multi-instance

| Who chats | Mode | Behavior |
|-----------|------|----------|
| Owner → own bot | Assistant | Everyday assistant + builds the owner's profile |
| Family → this bot | **Avatar** | Replies as the owner's digital twin using the owner's memory; content attributed to the speaker |
| Stranger | Declined | Politely refuses; records nothing |

Bind by telling the bot: `记住我是张三` (bind owner), then `绑定家人 李四 妻子` (bind a family member on their next message).

Each instance has fully isolated data, persona, and credentials:

```bash
cp .env.example .env.wife
# create profiles/wife/persona.md (copy from profiles/me/persona.md and customize)
python main.py feishu --instance wife   # web auto-uses port 8001
```

## In-chat commands

| Command | Function |
|---------|----------|
| `开始访谈` / `/interview` | Start a deep interview |
| `结束访谈` / `/stop` | End interview; answers are consolidated |
| `我的档案` / `/profile` | View accumulated profile |
| `导出档案` / `/export` | Export JSON + Markdown |
| `这条不要记` / `/forget` | Exempt the last turn from memory |

## Cost

Zhiwo itself is free and open source; running cost is mainly LLM API usage (per token):

- **Daily text chat**: roughly a few to a few dozen RMB per month for light use, depending on frequency and reply length.
- **Voice / image / video**: transcription, vision, and video understanding are billed separately; video frame density drives token usage.
- **OSS** (optional): small storage/request fees.

> These are order-of-magnitude estimates; **actual prices follow the [Bailian console](https://bailian.console.aliyun.com/)**. Tune spend via `LLM_MODEL_SIMPLE`, thinking budget, and frame density.

## Data & privacy

- **Local-first**: conversations and profiles live in SQLite on your machine; media originals stay in local directories.
- **Fully exportable**: open JSON + Markdown; migrate anytime.
- **Cloud features are opt-in**: Bitable mirror, OSS backup, and video signed URLs require explicit configuration.
- **Respect family consent**: avatar mode processes family members' conversations — use it with their informed consent and safeguard exports.
- **Keep secrets safe**: `.env` is gitignored; never commit real credentials. Enable GitHub Secret Scanning.

## Platform & scope

- **China-centric ecosystem**: Feishu, WeCom, and Bailian mainly serve users in China. International users can swap in any OpenAI-compatible model (`LLM_BASE_URL` / `LLM_MODEL_*`), but the Feishu / WeCom channels would need adapting to other platforms.
- **Swappable models**: the adapter layer uses an OpenAI-compatible interface; change models via env vars, no code changes.
- **Windows-first deployment**: the service scripts (`scripts/*.ps1`) target Windows Task Scheduler; on macOS/Linux use CLI/Web and supervise the process yourself (systemd/supervisor).

## Contributing

Issues and PRs welcome! Read [CONTRIBUTING.md](CONTRIBUTING.md) (issue-first workflow). See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and report security issues privately per [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE). Copyright (c) 2026 罗祥.