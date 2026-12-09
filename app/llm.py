"""LLM provider for the bandleader and auto-arranger.

Supports Anthropic (Claude) and Ollama Cloud (or any Ollama host) via the
Anthropic Messages API. Choose with LLM_PROVIDER=anthropic|ollama.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional, TypeVar

import anthropic
from pydantic import BaseModel

Provider = Literal["anthropic", "ollama"]
T = TypeVar("T", bound=BaseModel)

DEFAULT_ANTHROPIC_CHAT = "claude-opus-5-5"
DEFAULT_ANTHROPIC_PICK = "claude-haiku-5-5"
DEFAULT_OLLAMA_CHAT = "gpt-oss:120b"
DEFAULT_OLLAMA_PICK = "gpt-oss:120b"
DEFAULT_OLLAMA_BASE = "https://ollama.com"


@dataclass(frozen=True)
class Settings:
    provider: Provider
    chat_model: str
    pick_model: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None

    def public(self) -> dict:
        return {
            "provider": self.provider,
            "chat_model": self.chat_model,
            "pick_model": self.pick_model,
        }


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable[..., str]

    def as_api(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def settings() -> Settings:
    """Resolve provider from env. Default anthropic; use ollama when asked or when
    only an Ollama key is present."""
    raw = _env("LLM_PROVIDER").lower()
    if raw in ("anthropic", "ollama"):
        provider: Provider = raw  # type: ignore[assignment]
    elif _env("OLLAMA_API_KEY") and not _env("ANTHROPIC_API_KEY"):
        provider = "ollama"
    else:
        provider = "anthropic"

    if provider == "ollama":
        return Settings(
            provider="ollama",
            chat_model=_env("OLLAMA_MODEL", DEFAULT_OLLAMA_CHAT),
            pick_model=_env("OLLAMA_PICK_MODEL") or _env("OLLAMA_MODEL", DEFAULT_OLLAMA_PICK),
            api_key=_env("OLLAMA_API_KEY") or None,
            base_url=_env("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE).rstrip("/") or DEFAULT_OLLAMA_BASE,
        )
    return Settings(
        provider="anthropic",
        chat_model=_env("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_CHAT),
        pick_model=_env("ANTHROPIC_PICK_MODEL", DEFAULT_ANTHROPIC_PICK),
        api_key=_env("ANTHROPIC_API_KEY") or None,
        base_url=None,
    )


def client(cfg: Optional[Settings] = None) -> anthropic.Anthropic:
    cfg = cfg or settings()
    if cfg.provider == "ollama":
        if not cfg.api_key:
            raise RuntimeError(
                "LLM_PROVIDER=ollama but OLLAMA_API_KEY is empty — "
                "create a key at https://ollama.com/settings/keys"
            )
        return anthropic.Anthropic(api_key=cfg.api_key, base_url=cfg.base_url)
    # Anthropic SDK also picks up `ant auth login` credentials when no key is set.
    return anthropic.Anthropic(api_key=cfg.api_key) if cfg.api_key else anthropic.Anthropic()


def run_tool_loop(
    *,
    system: str,
    tools: list[Tool],
    messages: list[dict],
    model: Optional[str] = None,
    cfg: Optional[Settings] = None,
    max_tokens: int = 4000,
    max_rounds: int = 8,
) -> tuple[str, list[str]]:
    """Run a Messages API tool loop. Returns (assistant text, action log)."""
    cfg = cfg or settings()
    api = client(cfg)
    model = model or cfg.chat_model
    by_name = {t.name: t for t in tools}
    tool_defs = [t.as_api() for t in tools]
    msgs: list[dict] = list(messages)
    actions: list[str] = []
    reply = ""

    for _ in range(max_rounds):
        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "system": system,
            "tools": tool_defs,
            "messages": msgs,
        }
        # Native Anthropic only: low effort keeps chat snappy for live looping.
        if cfg.provider == "anthropic":
            kwargs["output_config"] = {"effort": "low"}

        resp = api.messages.create(**kwargs)
        tool_uses = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
        text = " ".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip()

        if resp.stop_reason == "refusal":
            return "I can't help with that one.", actions

        if tool_uses:
            msgs.append({"role": "assistant", "content": resp.content})
            results = []
            for tu in tool_uses:
                tool = by_name.get(tu.name)
                args = dict(tu.input or {})
                arg_s = ", ".join(f"{k}={v!r}" for k, v in args.items())
                actions.append(f"{tu.name}({arg_s})")
                if tool is None:
                    out = json.dumps({"error": f"unknown tool: {tu.name}"})
                else:
                    try:
                        out = tool.fn(**args)
                    except TypeError as e:
                        out = json.dumps({"error": f"bad arguments: {e}"})
                    except Exception as e:
                        out = json.dumps({"error": str(e)})
                results.append({
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "content": out if isinstance(out, str) else json.dumps(out),
                })
            msgs.append({"role": "user", "content": results})
            reply = text
            continue

        return text or reply or "(done)", actions

    return reply or "(done)", actions


def _extract_json(text: str) -> str:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        return fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        return text[start : end + 1]
    return text


def parse_structured(
    *,
    system: str,
    user: str,
    schema: type[T],
    model: Optional[str] = None,
    cfg: Optional[Settings] = None,
    max_tokens: int = 2000,
) -> T:
    """Return a pydantic model from the LLM. Anthropic uses native structured
    output; Ollama gets a JSON-only prompt and we validate the reply."""
    cfg = cfg or settings()
    api = client(cfg)
    model = model or cfg.pick_model

    if cfg.provider == "anthropic":
        resp = api.messages.parse(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema,
        )
        if resp.parsed_output is None:
            raise ValueError(f"no parse (stop_reason={resp.stop_reason})")
        return resp.parsed_output

    schema_json = json.dumps(schema.model_json_schema())
    resp = api.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=(
            f"{system}\n\nReply with ONLY valid JSON (no markdown) matching this schema:\n"
            f"{schema_json}"
        ),
        messages=[{"role": "user", "content": user}],
    )
    text = " ".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
    return schema.model_validate_json(_extract_json(text))
