"""Local Ollama LLM client.

Talks to a local Ollama server via the OpenAI-compatible HTTP API
(default port 11434). Uses only `requests` so it has no hard dependency
on langchain. Text models and vision models share the same client; the
`chat_with_image` method encodes an image as base64 for vision models
(e.g. moondream).

Everything is local-first and free — no API keys.
"""
from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import requests

DEFAULT_BASE_URL = "http://127.0.0.1:11434"


class LLMError(RuntimeError):
    """Raised when the Ollama server is unreachable or returns a bad response."""


@dataclass
class LLMConfig:
    base_url: str = DEFAULT_BASE_URL
    # Ultra-light, CPU-friendly defaults (~1 GB text + ~1.7 GB vision):
    # qwen2.5:1.5b plans fast even with no GPU, and the planner prompt
    # includes a worked example so it stays reliable at this size.
    # Override in config/llm.json (text_model/vision_model) for heavier,
    # more accurate models (llama3.2:3b, qwen2.5:7b, qwen2.5vl:3b/7b).
    text_model: str = "qwen2.5:1.5b"
    vision_model: str = "moondream"
    timeout: int = 180
    temperature: float = 0.0   # 0 for deterministic tool/JSON output
    max_retries: int = 2

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "LLMConfig":
        """Load config from JSON if present, else fall back to defaults.

        Default location: <project root>/config/llm.json.
        """
        if path is None:
            path = Path(__file__).resolve().parents[2] / "config" / "llm.json"
        path = Path(path)
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return cls(**data)
        return cls()


class OllamaClient:
    def __init__(self, config: Optional[LLMConfig] = None):
        self.cfg = config or LLMConfig.load()

    # ---- low level -------------------------------------------------------
    def _post(self, payload: dict, retries: Optional[int] = None) -> dict:
        url = f"{self.cfg.base_url}/v1/chat/completions"
        last_err: Optional[str] = None
        for attempt in range((retries if retries is not None else self.cfg.max_retries) + 1):
            try:
                resp = requests.post(url, json=payload, timeout=self.cfg.timeout)
                if resp.status_code == 200:
                    return resp.json()
                last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
            except requests.RequestException as exc:
                last_err = str(exc)
            if attempt < self.cfg.max_retries:
                time.sleep(2)
        raise LLMError(f"Ollama request failed ({url}): {last_err}")

    def chat(self, messages: list[dict], model: Optional[str] = None,
              temperature: Optional[float] = None) -> str:
        """Single-turn chat. Returns the assistant's text content."""
        payload = {
            "model": model or self.cfg.text_model,
            "messages": messages,
            "temperature": self.cfg.temperature if temperature is None else temperature,
        }
        data = self._post(payload)
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as exc:
            raise LLMError(f"Unexpected Ollama response shape: {str(data)[:300]}") from exc

    def chat_with_image(self, image_path: Path | str, prompt: str,
                        model: Optional[str] = None) -> str:
        """Send a screenshot to a vision model with a text prompt."""
        p = Path(image_path)
        b64 = base64.b64encode(p.read_bytes()).decode()
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }]
        payload = {
            "model": model or self.cfg.vision_model,
            "messages": messages,
            "temperature": 0.0,
        }
        data = self._post(payload)
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as exc:
            raise LLMError(f"Unexpected Ollama response shape: {str(data)[:300]}") from exc

    # ---- helpers ---------------------------------------------------------
    def check_health(self) -> bool:
        try:
            r = requests.get(f"{self.cfg.base_url}/api/tags", timeout=5)
            return r.status_code == 200
        except requests.RequestException:
            return False
