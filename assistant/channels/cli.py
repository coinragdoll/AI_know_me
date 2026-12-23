"""命令行通道:本地调试与测试,不依赖企业微信凭证。"""
from assistant.core.assistant import AssistantCore


def run(once: str | None = None):
    """启动 CLI 对话。once 非空时只做单轮问答(便于自动化验证)。"""
    core = AssistantCore()
    session = "cli"

    if once:
        for piece in core.respond(session, once):
            print(piece, end="", flush=True)
        print()
        core.wait_pending_extractions()  # 等后台采集落盘后再退出
        return

    print("=== 个人 AI 助理(CLI 模式),输入 exit 退出 ===")
    while True:
        try:
            user = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user.lower() in ("exit", "quit"):
            break
        if not user:
            continue
        print("助理> ", end="", flush=True)
        for piece in core.respond(session, user):
            print(piece, end="", flush=True)
        print()
