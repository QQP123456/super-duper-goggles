"""微信机器人启动入口

用法:
    python -m wechat.main            # 基本模式
    python -m wechat.main --api      # 同时启动 HTTP API
    python -m wechat.main --whitelist # 开启白名单
"""

import argparse
import logging
import sys

from .bot import WeChatBot
from .commands import register_all, set_bot_instance
from .config import load_config
from .server import run_server

logger = logging.getLogger("wechat.main")


def main():
    if sys.stdout.encoding != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="WeChat Bot - 基于 wxauto 的消息收发引擎")
    parser.add_argument("--api", action="store_true", help="启动 HTTP API 服务")
    parser.add_argument("--port", type=int, default=None, help="API 端口")
    parser.add_argument("--whitelist", action="store_true", help="仅白名单用户可交互")
    parser.add_argument("--anchor", type=str, default=None, help="锚点聊天窗口")
    args = parser.parse_args()

    config = load_config()
    if args.whitelist:
        config.whitelist_only = True
    if args.anchor:
        config.anchor_chat = args.anchor
    if args.port:
        config.api_port = args.port

    print("=" * 50)
    print("  WeChat Bot v1.0")
    print("  基于 wxauto - 模拟点击，安全稳定")
    print("=" * 50)

    bot = WeChatBot(config)
    set_bot_instance(bot)
    register_all(bot)

    if args.api:
        run_server(bot, config)

    bot.start()


if __name__ == "__main__":
    main()
