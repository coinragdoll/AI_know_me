# 参与贡献

谢谢你愿意帮知我变得更好！这是一个个人维护的开源项目，维护者精力有限，下面的流程能让协作更高效。

## 协作方式：issue-first

1. **先开 Issue 聊**：想改什么、为什么改，先在 Issue 里说清楚。维护者确认方向后你再动手，避免做了大量工作却不符合项目方向。
2. **小步提交**：一个 PR 聚焦一件事，便于审查。
3. **重大改动先讨论**：架构调整、新增依赖、改变默认行为，务必先在 Issue 达成共识。

## 开发环境

```bash
git clone git@github.com:coinragdoll/AI_know_me.git
cd AI_know_me
python -m venv .venv
.venv\Scripts\activate        # Windows；macOS/Linux 用 source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # 填入 DASHSCOPE_API_KEY
python main.py cli --once "你好"   # 验证通路
```

- Python 3.10+。
- 不需要飞书凭证即可用 CLI / Web 通道开发调试。
- 运行产生的 `data/`、`logs/` 已被 gitignore，**不要提交**真实数据或 `.env`。

## 代码风格

- 跟随现有代码风格：中文注释、简洁直白，注释只解释"为什么"而非"做什么"。
- 配置一律走环境变量 / `.env`，**不硬编码**凭证、个人信息或路径。
- 不引入与任务无关的重构或抽象；保持改动聚焦。
- 新增依赖需在 PR 中说明理由。

## 提交规范

沿用约定式提交（conventional commits），中文描述：

```
feat: 新增 XX 通道适配
fix: 修复 XX 场景下的记忆丢失
docs: 补充飞书权限开通说明
refactor: 简化 XX 逻辑
```

## PR 流程

1. 从 `main` 拉分支，命名如 `feat/xxx`、`fix/xxx`。
2. 自测：至少跑通 `python main.py cli --once "你好"`；涉及通道/记忆的改动请说明验证方式。
3. 填写 PR 模板，关联对应 Issue。
4. 维护者审查后合并。请保持耐心——这是业余维护的项目。

## 隐私红线（重要）

知我处理个人与家庭数据。贡献时**严禁**提交：

- 真实 API 密钥、飞书/企业微信凭证、OSS AccessKey；
- 真实姓名、飞书 open_id/union_id、手机号等个人标识；
- 真实对话记录、档案、语音/图片/视频原件。

示例一律用占位符（如 `张三` / `李四` / `sk-xxxx` / `ou_xxx`）。

## 行为准则

参与本项目即表示同意遵守 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。