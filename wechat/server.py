"""HTTP API 服务"""

import logging
import threading

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .bot import WeChatBot
from .config import BotConfig

logger = logging.getLogger("wechat.server")


class SendRequest(BaseModel):
    target: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)


def create_app(bot: WeChatBot, config: BotConfig) -> FastAPI:
    app = FastAPI(title="WeChat Bot API", version="1.0.0")

    @app.post("/api/send")
    async def send_message(req: SendRequest):
        ok = bot.send_message(req.target, req.content)
        if ok:
            return {"ok": True, "target": req.target, "detail": "消息已发送"}
        raise HTTPException(status_code=500, detail="消息发送失败")

    @app.get("/api/messages")
    async def get_messages(limit: int = 20):
        msgs = bot.recent_messages[-limit:]
        return {"count": len(msgs), "messages": msgs}

    @app.get("/api/status")
    async def get_status():
        return bot.status

    @app.get("/api/health")
    async def health():
        return {"ok": True, "running": bot._running}

    return app


def run_server(bot: WeChatBot, config: BotConfig) -> threading.Thread:
    import uvicorn
    app = create_app(bot, config)

    def _serve():
        logger.info(f"API 服务: http://{config.api_host}:{config.api_port}")
        uvicorn.run(app, host=config.api_host, port=config.api_port, log_level="warning")

    t = threading.Thread(target=_serve, daemon=True, name="api-server")
    t.start()
    return t
