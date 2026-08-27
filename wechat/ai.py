"""AI 调用封装 — 支持 Claude 和 DeepSeek"""

import logging
import threading
import time
from collections import deque

logger = logging.getLogger("wechat.ai")

_conversations: dict[str, deque[dict]] = {}
_lock = threading.Lock()
MAX_HISTORY = 10


def _get_history(sender: str) -> list[dict]:
    with _lock:
        if sender not in _conversations:
            _conversations[sender] = deque(maxlen=MAX_HISTORY)
        return list(_conversations[sender])


def _add_to_history(sender: str, role: str, content: str) -> None:
    with _lock:
        if sender not in _conversations:
            _conversations[sender] = deque(maxlen=MAX_HISTORY)
        _conversations[sender].append({"role": role, "content": content})


def call_claude(
    user_message: str,
    sender: str,
    api_key: str,
    model: str = "deepseek-chat",
    system_prompt: str = "",
    max_tokens: int = 500,
    timeout: float = 15.0,
    provider: str = "deepseek",
) -> str | None:
    if not api_key:
        return None

    history = _get_history(sender)
    messages = history + [{"role": "user", "content": user_message}]

    if provider == "claude":
        return _call_anthropic(api_key, model, messages, system_prompt, max_tokens, timeout, sender, user_message)
    else:
        return _call_openai_compat(api_key, model, messages, system_prompt, max_tokens, timeout, sender, user_message, provider)


def _call_anthropic(api_key, model, messages, system_prompt, max_tokens, timeout, sender, user_message) -> str | None:
    import requests
    payload = {"model": model, "max_tokens": max_tokens, "messages": messages}
    if system_prompt:
        payload["system"] = system_prompt
    try:
        start = time.time()
        resp = requests.post(
            "https://api.anthropic.com/v1/messages",
            json=payload,
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            timeout=timeout,
        )
        if resp.status_code == 200:
            data = resp.json()
            reply = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
            if reply:
                _add_to_history(sender, "user", user_message)
                _add_to_history(sender, "assistant", reply)
                logger.info(f"Claude 回复 [{sender}] ({time.time()-start:.1f}s): {reply[:60]}...")
                return reply.strip()
        logger.error(f"Claude API 错误 {resp.status_code}")
        return None
    except Exception as e:
        logger.error(f"Claude API 异常: {e}")
        return None


def _call_openai_compat(api_key, model, messages, system_prompt, max_tokens, timeout, sender, user_message, provider) -> str | None:
    import requests
    api_messages = []
    if system_prompt:
        api_messages.append({"role": "system", "content": system_prompt})
    api_messages.extend(messages)

    base_urls = {"deepseek": "https://api.deepseek.com/v1", "openai": "https://api.openai.com/v1"}
    base_url = base_urls.get(provider, f"https://api.{provider}.com/v1")

    try:
        start = time.time()
        resp = requests.post(
            f"{base_url}/chat/completions",
            json={"model": model, "messages": api_messages, "max_tokens": max_tokens},
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=timeout,
        )
        if resp.status_code == 200:
            data = resp.json()
            reply = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            if reply:
                _add_to_history(sender, "user", user_message)
                _add_to_history(sender, "assistant", reply)
                logger.info(f"{provider} 回复 [{sender}] ({time.time()-start:.1f}s): {reply[:60]}...")
                return reply.strip()
        logger.error(f"{provider} API 错误 {resp.status_code}: {resp.text[:200]}")
        return None
    except Exception as e:
        logger.error(f"{provider} API 异常: {e}")
        return None


def clear_history(sender: str) -> None:
    with _lock:
        _conversations.pop(sender, None)
