"""Optional LLM access with an on-disk cache.

Nothing in the default pipeline calls an LLM. If you enable one (query rewriting, or the LLM
proposer in the improvement loop) every response is cached in ``cache/llm_cache.jsonl`` keyed by
(provider, model, system, prompt), so evaluation can be replayed without calling the model again.

Providers
  none      raises if called
  ollama    local model through http://localhost:11434 (contracts never leave the machine)
  anthropic hosted; needs ANTHROPIC_API_KEY in the environment (never committed)
  fake      a Python callable, used by tests
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path


class LLMClient:
    def __init__(self, provider: str = "none", model: str = "", cache_path: str = "cache/llm_cache.jsonl", fake=None):
        self.provider, self.model, self.fake = provider, model, fake
        self.cache_path = Path(cache_path)
        self.cache: dict[str, str] = {}
        self.calls = 0
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    self.cache[d["key"]] = d["response"]

    @property
    def enabled(self) -> bool:
        return self.provider != "none"

    def _key(self, system: str, prompt: str) -> str:
        return hashlib.sha256(f"{self.provider}\x00{self.model}\x00{system}\x00{prompt}".encode("utf-8")).hexdigest()

    def complete(self, prompt: str, system: str = "", max_tokens: int = 400) -> str:
        key = self._key(system, prompt)
        if key in self.cache:
            return self.cache[key]
        out = self._call(prompt, system, max_tokens)
        self.calls += 1
        self.cache[key] = out
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "provider": self.provider, "model": self.model, "response": out}) + "\n")
        return out

    def _call(self, prompt: str, system: str, max_tokens: int) -> str:
        if self.provider == "fake":
            return self.fake(prompt, system)
        if self.provider == "ollama":
            body = {"model": self.model, "stream": False,
                    "messages": ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}],
                    "options": {"temperature": 0, "num_predict": max_tokens}}
            req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read())["message"]["content"]
        if self.provider == "anthropic":
            key = os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise RuntimeError("ANTHROPIC_API_KEY is not set")
            body = {"model": self.model, "max_tokens": max_tokens, "temperature": 0,
                    "messages": [{"role": "user", "content": prompt}]}
            if system:
                body["system"] = system
            req = urllib.request.Request("https://api.anthropic.com/v1/messages", json.dumps(body).encode(),
                                         {"Content-Type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return "".join(b.get("text", "") for b in json.loads(r.read())["content"])
        raise RuntimeError(f"LLM provider {self.provider!r} is not usable (set llm.provider in the config)")


def client_from_cfg(cfg: dict) -> LLMClient:
    l = cfg["llm"]
    return LLMClient(l["provider"], l["model"], l["cache"])
