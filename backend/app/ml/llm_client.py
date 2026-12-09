"""Ollama client with actionable errors for a missing runtime, missing model, and timeouts."""
from dataclasses import dataclass

import httpx

from app.core.errors import LLMTimeout, LLMUnavailable, ModelNotFound


@dataclass(frozen=True)
class ChatResult:
    text: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None


class OllamaClient:
    def __init__(self, base_url: str, model: str, timeout_s: float):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s

    def status(self) -> dict:
        """Cheap connectivity + model-availability check (never pulls models)."""
        try:
            r = httpx.get(f"{self.base_url}/api/tags", timeout=3.0)
            r.raise_for_status()
            names = {m.get("name") for m in r.json().get("models", [])}
        except Exception:
            return {"reachable": False, "model": self.model, "model_available": False}
        available = self.model in names or f"{self.model}:latest" in names
        return {"reachable": True, "model": self.model, "model_available": available}

    def chat(self, messages: list[dict], temperature: float = 0.0, json_mode: bool = False) -> ChatResult:
        payload = {"model": self.model, "messages": messages, "stream": False,
                   "options": {"temperature": temperature}}
        if json_mode:
            payload["format"] = "json"
        try:
            r = httpx.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout_s)
        except httpx.ConnectError:
            raise LLMUnavailable(
                f"Cannot reach Ollama at {self.base_url}. Install and start it (`ollama serve`)."
            ) from None
        except httpx.TimeoutException:
            raise LLMTimeout(f"Ollama did not respond within {self.timeout_s:.0f}s.") from None
        if r.status_code == 404:
            raise ModelNotFound(f"Model '{self.model}' is not installed. Run: ollama pull {self.model}")
        if r.status_code >= 400:
            raise LLMUnavailable(f"Ollama returned HTTP {r.status_code}.")
        body = r.json()
        return ChatResult(
            text=(body.get("message") or {}).get("content", "").strip(),
            model=self.model,
            prompt_tokens=body.get("prompt_eval_count"),
            completion_tokens=body.get("eval_count"),
        )
