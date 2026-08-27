"""
微信机器人核心 — 基于 wxauto 的消息收发引擎
"""

import logging
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime

from wxauto import WeChat

from .config import BotConfig, load_config, load_whitelist

logger = logging.getLogger("wechat.bot")


@dataclass
class Message:
    sender: str
    content: str
    time: str
    is_group: bool = False
    group_name: str = ""


class WeChatBot:

    def __init__(self, config: BotConfig | None = None):
        self.config = config or load_config()
        self.whitelist = load_whitelist()
        self._wx: WeChat | None = None
        self._running = False
        self._history: list[Message] = []
        self._history_max = 200
        self._lock = threading.Lock()
        self._seen: set[str] = set()
        self._sent_msgs: set[str] = set()
        self._outbox: queue.Queue[tuple[str, str]] = queue.Queue()
        self._current_chat: str = ""
        self._commands: dict[str, callable] = {}
        self._setup_logging()

    def _setup_logging(self) -> None:
        level = getattr(logging, self.config.log_level.upper(), logging.INFO)
        logging.basicConfig(
            level=level,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )

    # ─── 生命周期 ───────────────────────────────────────────

    def start(self) -> None:
        logger.info("正在初始化微信连接...")
        try:
            self._wx = WeChat()
        except Exception as e:
            logger.error("无法连接微信！请确保 PC 微信已登录且版本为 3.9.11.17")
            raise SystemExit(1) from e

        logger.info(f"打开锚点窗口: {self.config.anchor_chat}")
        try:
            self._wx.ChatWith(self.config.anchor_chat)
        except Exception as e:
            logger.warning(f"无法打开锚点窗口: {e}")

        self._running = True
        threading.Thread(target=self._sender_loop, daemon=True, name="sender").start()
        logger.info("机器人已启动！")
        logger.info(f"  白名单模式: {'开启' if self.config.whitelist_only else '关闭'}")
        logger.info(f"  AI 模式: {self.config.ai_provider}")

        try:
            self._listen_loop()
        except KeyboardInterrupt:
            logger.info("收到退出信号")
        finally:
            self._running = False

    def stop(self) -> None:
        self._running = False

    # ─── 消息监听 ───────────────────────────────────────────

    def _listen_loop(self) -> None:
        while self._running:
            try:
                msgs = self._wx.GetAllNewMessage()
                if msgs:
                    for sender, msg_list in msgs.items():
                        for content in msg_list:
                            if not isinstance(content, str):
                                content = str(content)
                            self._handle_incoming(sender, content)
            except Exception as e:
                logger.error(f"消息监听异常: {e}")
            time.sleep(self.config.poll_interval)

    def _handle_incoming(self, sender: str, content: str) -> None:
        is_group = "@" in sender and sender.count("@") >= 1
        group_name = ""
        if is_group:
            parts = sender.split("@", 1)
            group_name, real_sender = parts[0], parts[1]
        else:
            real_sender = sender

        msg = Message(
            sender=real_sender,
            content=content,
            time=datetime.now().strftime("%H:%M:%S"),
            is_group=is_group,
            group_name=group_name if is_group else "",
        )

        self._history.append(msg)
        if len(self._history) > self._history_max:
            self._history = self._history[-self._history_max:]

        # 去重
        dedup_key = f"{real_sender}|{content[:200]}"
        if dedup_key in self._seen:
            return
        self._seen.add(dedup_key)
        if len(self._seen) > 5000:
            self._seen = set(list(self._seen)[-2500:])

        # 过滤自己发出的消息
        if content in self._sent_msgs:
            return

        # 白名单检查
        if self.config.whitelist_only and real_sender not in self.whitelist:
            return

        logger.info(f"消息 [{real_sender}]: {content}")

        # 命令优先
        if content.startswith(self.config.cmd_prefix):
            self._handle_command(msg)
            return

        # AI 模式
        if self.config.ai_enabled:
            self._queue_for_ai(msg)
            return

        # 兜底关键词回复
        for keyword, reply in self.config.auto_reply.items():
            if keyword in content:
                self.send_message(msg.sender, reply)
                return

    # ─── AI 调用 ────────────────────────────────────────────

    def _queue_for_ai(self, msg: Message) -> None:
        from .ai import call_claude

        logger.info(f"调用 AI: [{msg.sender}] {msg.content[:50]}")
        api_key = self.config.ai_api_key
        if not api_key:
            self.send_message(msg.sender, "AI 模式未配置 API key")
            return

        def _do_ai():
            reply = call_claude(
                user_message=msg.content,
                sender=msg.sender,
                api_key=api_key,
                model=self.config.ai_model,
                system_prompt=self.config.ai_system_prompt,
                max_tokens=self.config.ai_max_tokens,
                timeout=20.0,
                provider=self.config.ai_provider,
            )
            if reply:
                self.send_message(msg.sender, reply)
            else:
                self.send_message(msg.sender, "抱歉，暂时无法回复，请稍后再试")

        threading.Thread(target=_do_ai, daemon=True).start()

    # ─── 命令系统 ───────────────────────────────────────────

    def register_command(self, name: str, handler: callable) -> None:
        self._commands[name] = handler

    def _handle_command(self, msg: Message) -> None:
        text = msg.content[len(self.config.cmd_prefix):].strip()
        if not text:
            return
        parts = text.split(maxsplit=1)
        cmd_name = parts[0].lower()
        cmd_args = parts[1] if len(parts) > 1 else ""

        if cmd_name in self._commands:
            try:
                reply = self._commands[cmd_name](msg, cmd_args)
                if reply:
                    self.send_message(msg.sender, reply)
            except Exception as e:
                logger.error(f"命令失败 [{cmd_name}]: {e}")
                self.send_message(msg.sender, f"命令执行失败: {e}")
        else:
            self.send_message(msg.sender, f"未知命令: {cmd_name}。发送 /help 查看可用命令")

    # ─── 发送消息 ───────────────────────────────────────────

    def send_message(self, target: str, content: str) -> bool:
        if not self._wx:
            return False
        self._outbox.put((target, content))
        return True

    def _sender_loop(self) -> None:
        while self._running:
            try:
                target, content = self._outbox.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                with self._lock:
                    self._wx._show()
                    if self._current_chat != target:
                        self._wx.ChatWith(target)
                        self._current_chat = target
                        time.sleep(0.3)
                    self._wx.SendMsg(content)
                self._sent_msgs.add(content)
                if len(self._sent_msgs) > 500:
                    self._sent_msgs = set(list(self._sent_msgs)[-250:])
                logger.info(f"发送 -> [{target}]: {content[:50]}{'...' if len(content) > 50 else ''}")
            except Exception as e:
                logger.error(f"发送失败 -> [{target}]: {e}")

    # ─── 状态 ───────────────────────────────────────────────

    @property
    def recent_messages(self) -> list[dict]:
        return [{"sender": m.sender, "content": m.content, "time": m.time}
                for m in self._history[-50:]]

    @property
    def status(self) -> dict:
        return {
            "running": self._running,
            "commands": len(self._commands),
            "messages": len(self._history),
            "whitelist_count": len(self.whitelist),
            "whitelist_only": self.config.whitelist_only,
        }
