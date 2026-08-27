"""
微信机器人配置管理
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_DIR = Path(__file__).parent
CONFIG_FILE = CONFIG_DIR / "config.json"
WHITELIST_FILE = CONFIG_DIR / "whitelist.json"


@dataclass
class BotConfig:
    """机器人主配置"""

    anchor_chat: str = "文件传输助手"

    # 自动回复规则（AI 模式关闭时使用）
    auto_reply: dict[str, str] = field(default_factory=lambda: {
        "你好": "你好！我是自动回复机器人",
        "在吗": "我在的，有什么可以帮你？",
    })

    # 命令前缀
    cmd_prefix: str = "/"

    # 白名单
    whitelist_only: bool = True

    # AI 模式
    ai_enabled: bool = True
    ai_provider: str = "deepseek"
    ai_api_key: str = ""
    ai_model: str = "deepseek-chat"
    ai_system_prompt: str = (
        "你是一个通过微信与朋友聊天的 AI 助手。"
        "回复要自然、有温度、简洁，像真人朋友聊天一样。"
        "不要使用 markdown。用中文回复。"
    )
    ai_max_tokens: int = 500

    # HTTP API
    api_host: str = "127.0.0.1"
    api_port: int = 18888

    # 其他
    poll_interval: float = 1.0
    log_level: str = "INFO"


def load_config() -> BotConfig:
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return BotConfig(**{k: v for k, v in data.items() if k in BotConfig.__dataclass_fields__})
    config = BotConfig()
    save_config(config)
    return config


def save_config(config: BotConfig) -> None:
    data = {k: v for k, v in config.__dict__.items() if not k.startswith("_")}
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_whitelist() -> set[str]:
    if WHITELIST_FILE.exists():
        with open(WHITELIST_FILE, "r", encoding="utf-8") as f:
            return set(json.load(f))
    return set()


def save_whitelist(users: set[str]) -> None:
    with open(WHITELIST_FILE, "w", encoding="utf-8") as f:
        json.dump(list(users), f, ensure_ascii=False, indent=2)
