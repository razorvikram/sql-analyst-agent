"""LLM backends: Groq (free cloud tier, OpenAI-compatible) or local Ollama.

    LLM_PROVIDER=groq   GROQ_API_KEY=...  GROQ_MODEL (default openai/gpt-oss-120b)
    LLM_PROVIDER=ollama OLLAMA_MODEL (default qwen2.5:7b)
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

DEFAULTS = {"groq": "openai/gpt-oss-120b", "ollama": "qwen2.5:7b"}


def _load_dotenv(path: str = os.path.join(os.path.dirname(__file__), "..", ".env")) -> None:
    """Minimal .env loader (KEY=VALUE lines); real environment variables win."""
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8-sig"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if v.strip():
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def provider() -> str:
    return os.environ.get("LLM_PROVIDER", "groq").lower()


def model_name() -> str:
    p = provider()
    return os.environ.get(f"{p.upper()}_MODEL", DEFAULTS.get(p, ""))


def label() -> str:
    return f"{provider()}:{model_name()}"


class LLMError(RuntimeError):
    pass


def _post(url: str, payload: dict, headers: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 # Cloudflare in front of Groq rejects urllib's default UA (error 1010)
                                 headers={"Content-Type": "application/json",
                                          "User-Agent": "sql-analyst-agent/1.0", **headers})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:400]
            wait = float(e.headers.get("retry-after", 2 ** (attempt + 1)))
            # Per-minute limits clear in seconds: wait. Daily limits (long retry-after or
            # x-should-retry: false) fail fast instead of blocking the caller for minutes.
            if e.code == 429 and attempt < 3 and wait <= 60 and e.headers.get("x-should-retry") != "false":
                time.sleep(wait)
                continue
            raise LLMError(f"HTTP {e.code}: {body}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            raise LLMError(f"connection error: {e}") from None
    raise LLMError("rate limited")


def chat(messages: list[dict], json_mode: bool = False, temperature: float = 0.0) -> str:
    p = provider()
    if p == "groq":
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise LLMError("GROQ_API_KEY is not set")
        payload = {"model": model_name(), "messages": messages, "temperature": temperature,
                   "max_tokens": 2048}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        data = _post("https://api.groq.com/openai/v1/chat/completions", payload,
                     {"Authorization": f"Bearer {key}"})
        return data["choices"][0]["message"]["content"] or ""
    if p == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        payload = {"model": model_name(), "messages": messages, "stream": False,
                   "options": {"temperature": temperature}}
        if json_mode:
            payload["format"] = "json"
        return _post(f"{host}/api/chat", payload, {})["message"]["content"]
    raise LLMError(f"unknown LLM_PROVIDER {p!r}")


def chat_json(messages: list[dict]) -> dict:
    text = chat(messages, json_mode=True)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise LLMError(f"model did not return JSON: {text[:200]}") from None
