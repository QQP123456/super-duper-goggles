"""内置命令集"""

import json
import logging
import subprocess
from datetime import datetime
from pathlib import Path

from .bot import Message, WeChatBot

logger = logging.getLogger("wechat.commands")

TASKS_FILE = Path(__file__).parent / "pending_tasks.json"
_bot_instance: WeChatBot | None = None


def set_bot_instance(bot: WeChatBot) -> None:
    global _bot_instance
    _bot_instance = bot


def _get_bot() -> WeChatBot | None:
    return _bot_instance


def register_all(bot: WeChatBot) -> None:
    bot.register_command("help", cmd_help)
    bot.register_command("ping", cmd_ping)
    bot.register_command("echo", cmd_echo)
    bot.register_command("status", cmd_status)
    bot.register_command("whitelist", cmd_whitelist)
    bot.register_command("run", cmd_run)
    bot.register_command("ai", cmd_ai)
    bot.register_command("tasks", cmd_tasks)
    logger.info(f"已注册 {len(bot._commands)} 个内置命令")


# ─── 命令实现 ────────────────────────────────────────────────

def cmd_help(msg: Message, args: str) -> str:
    return (
        "可用命令:\n"
        "━━━━━━━━━━━━━━━━\n"
        "  /ping          — 测试机器人是否在线\n"
        "  /echo <文字>   — 复读你说的话\n"
        "  /status        — 查看机器人运行状态\n"
        "  /whitelist add <昵称> | remove <昵称> | list\n"
        "  /run <命令>    — 在服务器执行命令\n"
        "  /ai <问题>     — 提交给 AI 处理\n"
        "  /tasks         — 查看待处理任务\n"
        "  /help          — 显示此帮助\n"
        "━━━━━━━━━━━━━━━━\n"
        "直接发消息（不带/前缀）会自动由 AI 回复"
    )


def cmd_ping(msg: Message, args: str) -> str:
    return f"pong! (消息时间: {msg.time})"


def cmd_echo(msg: Message, args: str) -> str:
    if not args:
        return "用法: /echo <文字>"
    return args


def cmd_status(msg: Message, args: str) -> str:
    bot = _get_bot()
    if not bot:
        return "无法获取状态"
    s = bot.status
    return (
        f"机器人状态 @ {datetime.now().strftime('%H:%M:%S')}\n"
        f"  运行中: {s['running']}\n"
        f"  已收消息: {s['messages']}\n"
        f"  已注册命令: {s['commands']}\n"
        f"  白名单用户: {s['whitelist_count']}\n"
        f"  白名单模式: {'开启' if s['whitelist_only'] else '关闭'}"
    )


def cmd_whitelist(msg: Message, args: str) -> str:
    bot = _get_bot()
    if not bot:
        return "内部错误"
    parts = args.split(maxsplit=1)
    action = parts[0].lower() if parts else ""

    if action == "list":
        users = "\n  ".join(sorted(bot.whitelist))
        return f"白名单用户:\n  {users}" if users else "白名单为空"

    if action == "add" and len(parts) > 1:
        name = parts[1].strip()
        bot.whitelist.add(name)
        from .config import save_whitelist
        save_whitelist(bot.whitelist)
        return f"已将 [{name}] 加入白名单"

    if action == "remove" and len(parts) > 1:
        name = parts[1].strip()
        bot.whitelist.discard(name)
        from .config import save_whitelist
        save_whitelist(bot.whitelist)
        return f"已将 [{name}] 移出白名单"

    return "用法: /whitelist add <昵称> | remove <昵称> | list"


def cmd_run(msg: Message, args: str) -> str:
    bot = _get_bot()
    if not bot:
        return "内部错误"
    if msg.sender not in bot.whitelist:
        return "你没有权限执行命令"

    if not args:
        return "用法: /run <命令>"

    logger.warning(f"[{msg.sender}] 执行远程命令: {args}")
    try:
        result = subprocess.run(args, shell=True, capture_output=True, text=True,
                                timeout=30, encoding="gbk", errors="replace")
        output = result.stdout.strip() or result.stderr.strip()
        if not output:
            output = "(命令已执行，无输出)"
        if len(output) > 800:
            output = output[:800] + "\n...(输出已截断)"
        return f"执行结果:\n{output}"
    except subprocess.TimeoutExpired:
        return "命令执行超时（30秒）"
    except Exception as e:
        return f"执行异常: {e}"


def cmd_ai(msg: Message, args: str) -> str:
    if not args:
        return "用法: /ai <你的问题>"
    task = {
        "id": datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
        "sender": msg.sender,
        "question": args.strip(),
        "time": datetime.now().isoformat(),
        "status": "pending",
    }
    _save_task(task)
    count = len(_load_tasks())
    return f"任务已提交 (#{count} 个待处理)\n问题: {args[:100]}{'...' if len(args) > 100 else ''}"


def cmd_tasks(msg: Message, args: str) -> str:
    tasks = _load_tasks()
    if not tasks:
        return "暂无待处理任务"
    lines = [f"待处理任务 ({len(tasks)} 个):"]
    for t in tasks[-10:]:
        status = "PENDING" if t["status"] == "pending" else "DONE" if t["status"] == "done" else "FAIL"
        lines.append(f"  [{status}] [{t['sender']}] {t['question'][:60]}")
    return "\n".join(lines)


def _load_tasks() -> list[dict]:
    if TASKS_FILE.exists():
        try:
            return json.loads(TASKS_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, IOError):
            return []
    return []


def _save_task(task: dict) -> None:
    tasks = _load_tasks()
    tasks.append(task)
    if len(tasks) > 200:
        tasks = tasks[-200:]
    TASKS_FILE.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
