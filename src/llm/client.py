"""OpenAI-compatible LLM client (OpenAI / Groq / OpenRouter / Ollama / HF router)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI

from src import ROOT

load_dotenv(ROOT / ".env")


@dataclass
class LLMConfig:
    provider: str
    model: str
    base_url: str | None
    api_key: str


PROVIDERS: dict[str, dict[str, str | None]] = {
    "openai": {
        "base_url": None,
        "default_model": "gpt-4o-mini",
        "key_env": "OPENAI_API_KEY",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.1-8b-instant",
        "key_env": "GROQ_API_KEY",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "meta-llama/llama-3.1-8b-instruct",
        "key_env": "OPENROUTER_API_KEY",
    },
    "ollama": {
        "base_url": "http://127.0.0.1:11434/v1",
        "default_model": "llama3.1",
        "key_env": None,  # local
    },
    "hf": {
        # OpenAI-compatible router for chat completions
        "base_url": "https://router.huggingface.co/v1",
        "default_model": "meta-llama/Meta-Llama-3-8B-Instruct",
        "key_env": "HF_TOKEN",
    },
}


def resolve_config(provider: str | None = None, model: str | None = None) -> LLMConfig:
    """Pick the first available provider unless explicitly set."""
    preferred = (provider or os.getenv("LLM_PROVIDER") or "").strip().lower()
    order = [preferred] if preferred else ["groq", "openai", "openrouter", "hf", "ollama"]
    order = [p for p in order if p in PROVIDERS]

    last_err = "No LLM provider configured"
    for name in order:
        meta = PROVIDERS[name]
        key_env = meta["key_env"]
        if key_env:
            api_key = os.getenv(key_env) or ""
            if not api_key or "your_token" in api_key.lower():
                last_err = f"Missing {key_env} for provider={name}"
                continue
        else:
            api_key = "ollama"
        return LLMConfig(
            provider=name,
            model=model or os.getenv("LLM_MODEL") or str(meta["default_model"]),
            base_url=meta["base_url"],  # type: ignore[arg-type]
            api_key=api_key,
        )
    raise RuntimeError(
        last_err
        + ". Set GROQ_API_KEY / OPENAI_API_KEY / OPENROUTER_API_KEY in .env, "
        "or LLM_PROVIDER=ollama with a local Ollama server."
    )


class LLMClient:
    def __init__(self, provider: str | None = None, model: str | None = None):
        self.config = resolve_config(provider, model)
        kwargs = {"api_key": self.config.api_key}
        if self.config.base_url:
            kwargs["base_url"] = self.config.base_url
        self.client = OpenAI(**kwargs)

    def chat_json(self, system: str, user: str, *, temperature: float = 0.0) -> str:
        """Return assistant text; caller parses JSON."""
        resp = self.client.chat.completions.create(
            model=self.config.model,
            temperature=temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        content = resp.choices[0].message.content or "{}"
        return content
