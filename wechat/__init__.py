"""
微信机器人 — 基于 wxauto 的消息收发引擎

核心模块:
  - bot.py       消息收发引擎
  - commands.py  内置命令集
  - server.py    HTTP API 服务
  - config.py    配置管理
  - ai.py        AI 调用封装
  - main.py      启动入口
"""

from .bot import WeChatBot, Message
from .config import BotConfig, load_config
from .commands import register_all

__version__ = "1.0.0"
__all__ = ["WeChatBot", "Message", "BotConfig", "load_config", "register_all"]
