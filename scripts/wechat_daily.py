"""Single-message Horizon digest. Run each phase with only its own credentials."""
import asyncio
import base64
import io
import json
import logging
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

from cryptography.fernet import Fernet, InvalidToken
from rich.console import Console

from src.ai.localization import normalize_language
from src.ai.summarizer import _escape_markdown
from src.ai.tokens import get_usage_snapshot
from src.common.links import encode_digest_url, http_link
from src.models import WeChatConfig
from src.orchestrator import HorizonOrchestrator
from src.services.publisher import localized_items
from src.services.wechat import SESSION_FILE, WeChatNotifier, WeChatSession, plan_chunks
from src.storage.manager import StorageManager

CONFIG = "data/config.wechat-daily.json"
CACHE = Path(".wx-state/session.fernet")
OUT = Path("data/summaries/wechat-today.txt")
ZONE = timezone(timedelta(hours=8))
QUIET = Console(file=io.StringIO(), width=110)
FIELDS = ("context_token", "context_sends", "context_updated_at", "get_updates_buf")


def today():
    return datetime.now(ZONE).date().isoformat()


def load_state():
    raw = os.environ.get("HORIZON_WECHAT", "").strip()
    if not raw:
        raise SystemExit("请先在 Actions Secrets 设置 HORIZON_WECHAT。")
    try:
        obj = json.loads(base64.urlsafe_b64decode(raw))
        box = Fernet(obj["key"].encode())
        session = WeChatSession(**obj["session"])
        endpoint = urlsplit(session.base_url)
        if not (session.ready and endpoint.scheme == "https" and
                (endpoint.hostname or "").endswith(".weixin.qq.com") and
                endpoint.username is None and endpoint.password is None and
                endpoint.port in (None, 443) and endpoint.path in ("", "/") and
                not endpoint.query and not endpoint.fragment):
            raise ValueError
    except Exception:
        raise SystemExit("微信绑定值无效或不完整，请重新绑定并更新 HORIZON_WECHAT。") from None
    last = None
    if CACHE.is_file():
        try:
            state = json.loads(box.decrypt(CACHE.read_bytes()))
        except InvalidToken:
            # A fresh binding uses an independent encryption key.
            pass
        else:
            for name in FIELDS:
                setattr(session, name, state[name])
            last = state["sent"]
    return box, session, last


def save_state(box, session, last):
    # The bot credential, recipient ID, message body and encryption key are never cached.
    payload = {k: getattr(session, k) for k in FIELDS}
    payload["sent"] = last
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_bytes(box.encrypt(json.dumps(payload).encode()))


async def renew_if_needed(box, session, last):
    """Avoid paying for a new digest while the bot is waiting for a reply."""
    if session.remaining_budget or last == today():
        return
    with tempfile.TemporaryDirectory() as tmp:
        session.save(Path(tmp) / SESSION_FILE)
        bot = WeChatNotifier(WeChatConfig(enabled=True), StorageManager(tmp), console=QUIET)
        await bot.refresh_context()
        if not bot.session.remaining_budget:
            raise SystemExit("微信预计回复额度已用完，已暂停模型调用。请给机器人发一句话后再运行。")
        save_state(box, bot.session, last)


def compact(items, day):
    parts = [f"☀️ AI 与开源日报 · {day}\n过去 24 小时 · 精选 {len(items)} 条"]
    if not items:
        parts.append("今天暂无达到评分门槛的新内容。")
    for index, item in enumerate(items, 1):
        artifact = item.processing.artifacts["zh"]
        def clip(value, limit):
            plain = " ".join(normalize_language(value, "zh").split())
            return _escape_markdown(plain if len(plain) <= limit else plain[:limit - 1] + "…")
        url = http_link(item.url)
        title = clip(artifact.title or item.title, 56)
        if url and len(url) <= 160:
            title = f"[{title}]({encode_digest_url(url)})"
        elif url:
            title += " · " + (urlsplit(url).hostname or "")
        block = next((b.content for b in artifact.blocks if b.primary and b.content), "")
        if not block and artifact.blocks:
            block = artifact.blocks[0].content
        body = clip(block, 115)
        parts.append(f"{index}. {title}\n{body}".rstrip())
    message = "\n\n".join(parts)
    if len(plan_chunks(message, 4000, "zh", 1)) != 1:
        # Keep every headline, shortening summaries first and links only if necessary.
        message = "\n\n".join(part.split("\n")[0] for part in parts)
        if len(plan_chunks(message, 4000, "zh", 1)) != 1:
            message = parts[0] + "\n\n" + "\n\n".join(
                f"{n}. {clip(x.processing.artifacts['zh'].title, 70)}"
                for n, x in enumerate(items, 1)
            )
    if len(plan_chunks(message, 4000, "zh", 1)) != 1:
        raise RuntimeError("message does not fit")
    return message


async def generate():
    if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        raise SystemExit("请在 Actions Secrets 设置 DEEPSEEK_API_KEY。")
    storage = StorageManager(config_path=CONFIG)
    cfg = storage.load_config()
    horizon = HorizonOrchestrator(cfg, storage, QUIET)
    since = datetime.now(timezone.utc) - timedelta(hours=cfg.collection.time_window_hours)
    report, candidates = await horizon.collect_for_digest(since)
    if report.status == "failure":
        raise SystemExit("全部资讯源采集失败，请检查来源和网络。")
    # Limit the cost of unusual release bursts, keeping the newest candidates.
    batch = sorted(candidates, key=lambda x: x.published_at, reverse=True)[:60]
    articles = []
    if batch:
        analyzed = await horizon.analyze_items(batch)
        selected = (await horizon.select_digest_items(analyzed)).items
        await horizon.enrich_items(selected)
        articles = localized_items(selected, "zh")
        if selected and not articles:
            raise SystemExit("没有生成有效的中文摘要，请检查模型额度与模型配置。")
    OUT.write_text(compact(articles, today()), encoding="utf-8")
    usage = get_usage_snapshot()
    print(f"评分 {len(batch)} 条，精选 {len(articles)} 条。"
          f"输入 {usage.total_input_tokens} tokens，输出 {usage.total_output_tokens} tokens。")


async def deliver():
    box, session, last = load_state()
    if last == today():
        print("今天已投递，跳过重复发送。")
        return
    message = OUT.read_text(encoding="utf-8")
    if len(plan_chunks(message, 4000, "zh", 1)) != 1:
        raise SystemExit("日报长度异常，未发送。")
    with tempfile.TemporaryDirectory() as tmp:
        session.save(Path(tmp) / SESSION_FILE)
        bot = WeChatNotifier(WeChatConfig(enabled=True, languages=["zh"], chunk_size=4000),
                             StorageManager(tmp), console=QUIET)
        result = await bot.send_daily_summary(message, "zh")
        save_state(box, bot.session, today() if result.sent else last)
        if not result.sent:
            raise SystemExit("微信未确认送达。请先给机器人回一句话再重试，持续失败时请重新绑定。")
        print("微信已确认接收 1 条日报。")


def main(mode):
    logging.disable(logging.CRITICAL)
    if mode == "check":
        cfg = StorageManager(config_path=CONFIG).load_config()
        HorizonOrchestrator(cfg, StorageManager(), QUIET)
        assert cfg.ai.languages == ["zh"] and cfg.digest.max_items == 12
        assert len(plan_chunks(compact([], today()), 4000, "zh", 1)) == 1
        print("配置与排版验证通过。本次不调用模型，不投递。")
    elif mode == "ready":
        box, session, last = load_state()
        asyncio.run(renew_if_needed(box, session, last))
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            print("send=" + ("no" if last == today() else "yes"), file=f)
        if last == today():
            print("今天已投递，跳过重复运行。")
    elif mode == "generate":
        asyncio.run(generate())
    elif mode == "send":
        asyncio.run(deliver())
    else:
        raise SystemExit(2)


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception as exc:
        # Public logs must not include model prompts, identifiers, tokens or API responses.
        sys.exit(f"步骤 {sys.argv[1]} 失败（{type(exc).__name__}），请检查对应配置和网络。")
