# vendored from _shared/llm_client.py v0.1.0 sha256=3bf4748b485e7c39ad8b4c5ee7463d78142c29e4a378e6f65567ff433faa22ec
"""Stdlib client for deterministic mock, live calls and cache replay."""

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import re
import urllib.error
import urllib.request
import uuid

DEFAULT_MODEL = "google/gemini-2.5-flash-lite"
PRICES = {DEFAULT_MODEL: (Decimal("0.10"), Decimal("0.40"))}
NANOUSD = Decimal("0.000000001")


class LLMError(RuntimeError):
    """A client configuration, replay or budget error."""


class LLMClient:
    def __init__(self, root=".", *, transport=None):
        self.root = Path(root)
        self.mode = os.environ.get("LLM_MODE", "mock")
        self.model = os.environ.get("LLM_MODEL") or DEFAULT_MODEL
        self.base_url = os.environ.get("LLM_BASE_URL") or "https://openrouter.ai/api/v1"
        self.transport = transport or urllib.request.urlopen
        try:
            self.cap = Decimal(os.environ.get("LLM_MAX_USD", "0.10"))
        except InvalidOperation as error:
            raise LLMError("LLM_MAX_USD cần là số hữu hạn.") from error
        if self.mode not in {"mock", "live", "replay"} or not self.cap.is_finite() or self.cap < 0:
            raise LLMError("Kiểm tra LLM_MODE và LLM_MAX_USD.")
        self.spent = Decimal(0)

    def complete(self, messages, *, temperature=0.8, max_tokens=128, seed=2222, sample_idx=0):
        payload = {"model": self.model, "messages": messages, "temperature": temperature,
                   "max_tokens": max_tokens, "seed": seed}
        key_data = json.dumps([payload, sample_idx], ensure_ascii=False, sort_keys=True).encode()
        digest = hashlib.sha256(key_data).hexdigest()
        cache = self.root / ".cache/llm" / f"{digest}.json"
        cache_hit, cost = False, Decimal(0)
        if self.mode == "mock":
            operands = re.findall(r"[0-9]+", messages[-1]["content"])
            value = int(operands[-1]) if operands and int(digest[:2], 16) < 128 else 0
            response = {"text": f"Đáp số: {value}", "truncated": False,
                        "prompt_tokens": 0, "completion_tokens": 0}
        elif self.mode == "replay":
            if not cache.is_file():
                raise LLMError("Cache replay chưa có completion cho yêu cầu này.")
            response = json.loads(cache.read_text(encoding="utf-8"))
            cache_hit = True
        else:
            response, cost = self._live(payload)
            self.spent += cost
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(response, ensure_ascii=False) + "\n", encoding="utf-8")
        log = self.root / "results/llm_usage.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8", newline="\n") as stream:
            entry = {
                "call_id": uuid.uuid4().hex, "mode": self.mode, "model": self.model,
                "prompt_tokens": response["prompt_tokens"], "completion_tokens": response["completion_tokens"],
                "cost_usd": format(cost.quantize(NANOUSD), "f"), "cache_hit": cache_hit,
                "ts": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            }
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return response

    def _live(self, payload):
        if self.model not in PRICES:
            raise LLMError("Chưa cấu hình biểu giá cho LLM_MODEL.")
        # UTF-8 byte length plus chat overhead gives a conservative token estimate.
        prompt_upper = sum(len(item["content"].encode("utf-8")) + 16 for item in payload["messages"]) + 16
        in_price, out_price = PRICES[self.model]
        estimate = (prompt_upper * in_price + payload["max_tokens"] * out_price) / 1_000_000
        if self.spent + estimate > self.cap:
            raise LLMError("Đạt trần LLM_MAX_USD trước lượt gọi.")
        key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise LLMError("Chế độ live cần LLM_API_KEY hoặc OPENROUTER_API_KEY.")
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        request = urllib.request.Request(f"{self.base_url.rstrip('/')}/chat/completions",
                                         data=json.dumps(payload).encode(), headers=headers, method="POST")
        try:
            with self.transport(request, timeout=30) as response:
                body = json.load(response)
        except (OSError, urllib.error.URLError, ValueError) as error:
            raise LLMError("Không nhận được phản hồi LLM hợp lệ.") from error
        usage = body.get("usage", {})
        choice = body["choices"][0]
        prompt_tokens, completion_tokens = usage.get("prompt_tokens", prompt_upper), usage.get("completion_tokens", payload["max_tokens"])
        cost = (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000
        if usage.get("cost") is not None:
            cost = Decimal(str(usage["cost"]))
        return {"text": choice["message"]["content"], "truncated": choice["finish_reason"] == "length",
                "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}, cost
