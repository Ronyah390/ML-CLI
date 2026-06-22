"""
Generic OpenAI-compatible API agent + provider registry.

Every supported platform (OpenRouter, AgentRouter, TokenRouter, …) speaks the
OpenAI `/chat/completions` schema, so a single agent class handles all of them.
Adding a new platform later is one entry in PROVIDERS + a key in .env — no new
class, no orchestrator changes.
"""

import os
import re
import logging
import json
import httpx
from agents.base_agent import BaseAgent
from optimizer.token_manager import TokenManager
from agents.api.tools import TOOLS, execute_tool

logger = logging.getLogger("mlcli.api_agent")


# ── Provider registry ───────────────────────────────────────────────────────────
# To add a platform: add a row here and set <NAME>_API_KEY in .env.
# Optional per-platform env:
#   <NAME>_API_KEY   – auth key (required to activate)
#   <NAME>_MODEL     – default model for the base agent
#   <NAME>_MODELS    – comma-separated models → spawns independent brains
#                      (e.g. OPENROUTER_MODELS=modelA,modelB → openrouter + openrouter2)
PROVIDERS = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "deepseek/deepseek-chat",
        "emoji": "🌐",
        "blurb": "broad model marketplace — coding, writing, reasoning specialists",
    },
    "agentrouter": {
        "base_url": "https://agentrouter.org/v1",
        "default_model": "meta-llama/llama-3-70b-instruct",
        "emoji": "⚙️",
        "blurb": "multi-step agentic workflows and planning",
    },
    "tokenrouter": {
        "base_url": "https://api.tokenrouter.com/v1",
        "default_model": "auto",
        "emoji": "⚡",
        "blurb": "fast, cost-efficient answers and concise summaries",
    },
    "custom": {
        "base_url": "http://localhost:11434/v1",
        "default_model": "llama3",
        "emoji": "💻",
        "blurb": "user-defined custom API endpoint",
    },
}


def key_env(provider: str) -> str:
    return f"{provider.upper()}_API_KEY"


def model_env(provider: str) -> str:
    return f"{provider.upper()}_MODEL"


def models_env(provider: str) -> str:
    return f"{provider.upper()}_MODELS"


def provider_has_key(provider: str) -> bool:
    return bool(os.getenv(key_env(provider), "").strip())


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _strip_reasoning(text: str) -> str:
    """Remove <think>…</think> blocks emitted by reasoning models (e.g. MiniMax-M3)."""
    cleaned = _THINK_RE.sub("", text)
    # Drop a dangling, unclosed <think> tail (model cut off mid-reasoning).
    if "<think>" in cleaned.lower() and "</think>" not in cleaned.lower():
        cleaned = re.split(r"<think>", cleaned, flags=re.IGNORECASE)[0]
    return cleaned.strip()


class APIAgent(BaseAgent):
    """One independent brain backed by an OpenAI-compatible endpoint."""

    def __init__(self, name: str, provider: str, token_manager: TokenManager = None,
                 default_model: str = None):
        cfg = PROVIDERS[provider]
        self.name = name              # slot name, e.g. "openrouter" or "openrouter2"
        self.provider = provider      # base provider, e.g. "openrouter"
        self.token_manager = token_manager or TokenManager()
        self.base_url = (
            os.getenv(f"{provider.upper()}_BASE_URL", "")
            or cfg["base_url"]
        ).strip().strip("'\"")
        self.api_key = os.getenv(key_env(provider), "").strip().strip("'\"")
        self.default_model = (
            default_model
            or os.getenv(model_env(provider), "")
            or cfg["default_model"]
        ).strip().strip("'\"")

    @property
    def emoji(self) -> str:
        return PROVIDERS[self.provider]["emoji"]

    @property
    def blurb(self) -> str:
        return PROVIDERS[self.provider]["blurb"]

    async def _create_completion(self, model: str, messages: list, enable_tools: bool, **kwargs) -> dict:
        """POST to the OpenAI-compatible /chat/completions endpoint (pure httpx).

        Returns the parsed JSON dict. Raises with the response body included so
        the caller can detect 'tools not supported' and fall back to text-only.
        """
        url = self.base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": messages,
            "temperature": kwargs.get("temperature", 0.7),
        }
        if enable_tools:
            payload["tools"] = TOOLS
            payload["tool_choice"] = "auto"

        async with httpx.AsyncClient(timeout=kwargs.get("timeout", 90)) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")
            return resp.json()

    async def call(self, prompt: str, **kwargs) -> dict:
        if not self.api_key:
            return {
                "agent": self.name,
                "output": f"Error: {key_env(self.provider)} not set",
                "cost": 0.0, "success": False,
            }

        model = kwargs.get("model", self.default_model)
        enable_tools = kwargs.pop("enable_tools", False)
        status_callback = kwargs.pop("status_callback", None)

        messages = [{"role": "user", "content": prompt}]

        try:
            try:
                data = await self._create_completion(model, messages, enable_tools, **kwargs)
            except Exception as e:
                err_str = str(e).lower()
                if enable_tools and ("tools" in err_str or "tool_choice" in err_str or "not support" in err_str or "invalid" in err_str):
                    logger.warning(f"{self.name} ({model}) does not support tool calling. Falling back to text-only.")
                    enable_tools = False
                    data = await self._create_completion(model, messages, enable_tools=False, **kwargs)
                else:
                    raise e

            while True:
                message = data["choices"][0]["message"]
                tool_calls = message.get("tool_calls")
                if not tool_calls:
                    break

                messages.append(message)

                for tool_call in tool_calls:
                    fn = tool_call.get("function", {})
                    tool_name = fn.get("name")
                    tool_args = {}
                    raw_args = fn.get("arguments")
                    if raw_args:
                        try:
                            tool_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        except Exception as json_err:
                            logger.error(f"Failed to parse tool arguments: {json_err}")

                    if status_callback:
                        status_callback("tool_start", {
                            "agent": self.name,
                            "tool": tool_name,
                            "arguments": tool_args
                        })

                    result = await execute_tool(tool_name, tool_args)

                    if status_callback:
                        status_callback("tool_done", {
                            "agent": self.name,
                            "tool": tool_name,
                            "arguments": tool_args,
                            "result": result
                        })

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.get("id"),
                        "name": tool_name,
                        "content": str(result),
                    })

                data = await self._create_completion(model, messages, enable_tools, **kwargs)

            choices = data.get("choices")
            content = choices[0]["message"].get("content") if choices else None
            if not content or not content.strip():
                return {
                    "agent": self.name,
                    "output": "Error: empty response from model",
                    "cost": 0.0, "success": False,
                }
            output = _strip_reasoning(content)
            if not output:
                return {
                    "agent": self.name,
                    "output": "Error: model returned only reasoning, no answer",
                    "cost": 0.0, "success": False,
                }
            usage = self.token_manager.record_usage(self.name, prompt, output, model)
            return {"agent": self.name, "output": output, "cost": usage["cost"], "success": True}
        except Exception as e:
            logger.error(f"{self.name} ({model}) error: {e}")
            return {"agent": self.name, "output": f"Error: {e}", "cost": 0.0, "success": False}
