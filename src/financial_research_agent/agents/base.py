"""Base agent with Ollama HTTP client and tool dispatch loop."""

from __future__ import annotations

import json
from typing import Any

import httpx
from loguru import logger

from ..network_guard import NetworkGuard
from ..tools.registry import ToolRegistry


class OllamaGenerationClient:
    """Direct HTTP client for Ollama's /api/chat endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float = 0.1,
        timeout: int = 120,
    ) -> None:
        NetworkGuard.validate_url(base_url)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = timeout

    # Cap output tokens: tool calls and short answers fit in 150 tokens; prevents
    # runaway generation that causes 50s+ responses on CPU-only inference.
    _NUM_PREDICT = 150

    def generate(
        self,
        messages: list[dict[str, str]],
        context_window: int = 2048,
    ) -> str:
        """Send a chat request and return the assistant content string."""
        response = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": self.temperature,
                    "num_ctx": context_window,
                    "num_predict": self._NUM_PREDICT,
                },
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        data: dict[str, Any] = response.json()
        content = data.get("message", {}).get("content", "")
        return str(content)

    def generate_json(
        self,
        messages: list[dict[str, str]],
        context_window: int = 2048,
    ) -> str:
        """Send a chat request with JSON mode enabled."""
        response = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "stream": False,
                "format": "json",
                "options": {
                    "temperature": self.temperature,
                    "num_ctx": context_window,
                    "num_predict": self._NUM_PREDICT,
                },
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        data: dict[str, Any] = response.json()
        content = data.get("message", {}).get("content", "")
        return str(content)


class BaseAgent:
    """Agent base class: bounded tool-call loop against Ollama."""

    def __init__(
        self,
        gen_client: OllamaGenerationClient,
        tool_registry: ToolRegistry | None = None,
        max_tool_calls: int = 3,
        context_window: int = 2048,
    ) -> None:
        self.gen_client = gen_client
        self.tool_registry = tool_registry
        self.max_tool_calls = max_tool_calls
        self.context_window = context_window

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _tool_system_suffix(self) -> str:
        if not self.tool_registry:
            return ""
        schemas = self.tool_registry.get_schemas()
        return (
            "\n\nYou have access to the following tools:\n"
            + json.dumps(schemas, indent=2)
            + '\n\nTo call a tool respond ONLY with valid JSON:\n{"tool": "<name>", "arguments": {...}}\n'
            "When you have enough information, respond with your final answer as plain text."
        )

    @staticmethod
    def _parse_tool_call(text: str) -> dict[str, Any] | None:
        """Return parsed tool call dict or None if the text is not a tool call.

        Handles small models that emit preamble text before the JSON object.
        """
        text = text.strip()
        # Fast path: entire text is the JSON object
        try:
            data = json.loads(text)
            if isinstance(data, dict) and "tool" in data and "arguments" in data:
                return data  # type: ignore[return-value]
        except json.JSONDecodeError:
            pass
        # Slow path: extract the first JSON object anywhere in the text
        brace_start = text.find("{")
        while brace_start != -1:
            depth = 0
            for i in range(brace_start, len(text)):
                ch = text[i]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = text[brace_start : i + 1]
                        try:
                            data = json.loads(candidate)
                            if isinstance(data, dict) and "tool" in data and "arguments" in data:
                                return data  # type: ignore[return-value]
                        except json.JSONDecodeError:
                            pass
                        break
            brace_start = text.find("{", brace_start + 1)
        return None

    # ------------------------------------------------------------------
    # Core loop
    # ------------------------------------------------------------------

    def run_with_tools(
        self,
        system_prompt: str,
        user_message: str,
    ) -> tuple[str, int, list[dict[str, Any]]]:
        """Run the agent loop.

        Returns
        -------
        (final_response_text, llm_call_count, accumulated_tool_results)
        """
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt + self._tool_system_suffix()},
            {"role": "user", "content": user_message},
        ]

        n_calls = 0
        all_tool_results: list[dict[str, Any]] = []

        for _ in range(self.max_tool_calls):
            response = self.gen_client.generate(messages, self.context_window)
            n_calls += 1

            tool_call = self._parse_tool_call(response)
            if tool_call is None or self.tool_registry is None:
                return response, n_calls, all_tool_results

            tool_name: str = str(tool_call.get("tool", ""))
            tool_args: dict[str, Any] = dict(tool_call.get("arguments", {}))

            if not self.tool_registry.has_tool(tool_name):
                available = [s["name"] for s in self.tool_registry.get_schemas()]
                messages.append({"role": "assistant", "content": response})
                messages.append(
                    {
                        "role": "user",
                        "content": f"Tool {tool_name!r} not found. Available: {available}",
                    }
                )
                continue

            try:
                tool_result = self.tool_registry.dispatch(tool_name, tool_args)
                result_str = json.dumps(tool_result)
                all_tool_results.append(
                    {"tool": tool_name, "arguments": tool_args, "result": tool_result}
                )
            except Exception as exc:
                logger.warning(f"Tool {tool_name!r} raised: {exc}")
                result_str = f"Error executing tool: {exc}"

            messages.append({"role": "assistant", "content": response})
            messages.append({"role": "user", "content": f"Tool result:\n{result_str}"})

        # Skip the final synthesis call when tools already returned results —
        # callers (retrieval/extraction/calculation) parse tool_results directly
        # and never use the response text after a successful dispatch.
        if all_tool_results:
            return "", n_calls, all_tool_results

        # No tools were dispatched: one final call to get a plain-text answer.
        response = self.gen_client.generate(messages, self.context_window)
        n_calls += 1
        return response, n_calls, all_tool_results
