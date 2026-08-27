#!/usr/bin/env python
"""微信机器人 — 一键启动脚本

用法:
    python run_bot.py              基本模式
    python run_bot.py --api        同时启动 HTTP API
    python run_bot.py --whitelist  开启白名单模式
"""

import sys
import os

# Windows GBK 终端编码修复
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from wechat.main import main

if __name__ == "__main__":
    main()
