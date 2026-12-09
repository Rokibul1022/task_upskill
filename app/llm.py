"""LLM clients with one shared interface.

Both GroqLLM and MockLLM implement:

    chat(messages, tools, tool_choice="auto") -> {
        "content": str | None,
        "tool_calls": [{"id": str, "name": str, "arguments": str}, ...]
    }

so the agent loop never needs to know which one it is talking to.
"""
from __future__ import annotations

import json
import os
import re

DEFAULT_MODEL = "llama-3.3-70b-versatile"


class GroqLLM:
    name = "groq"

    def __init__(self) -> None:
        from groq import Groq  # imported lazily so mock mode works without the SDK

        self.client = Groq(api_key=os.getenv(""))
        self.model = os.getenv("llama-3.3-70b-versatile", DEFAULT_MODEL)

    def chat(self, messages: list[dict], tools: list[dict], tool_choice: str = "auto") -> dict:
        # Exceptions are NOT caught here; the agent records them in the trace.
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            temperature=0,
        )
        msg = response.choices[0].message
        tool_calls = [
            {
                "id": tc.id,
                "name": tc.function.name,
                "arguments": tc.function.arguments or "{}",
            }
            for tc in (msg.tool_calls or [])
        ]
        return {"content": msg.content, "tool_calls": tool_calls}


class MockLLM:
    """Deterministic, rule-based stand-in for offline testing (no API key needed)."""

    name = "mock"

    ADD_WORDS = ("remind", "add", "save", "note", "remember")
    LIST_WORDS = ("list", "show", "my tasks", "what are my")

    def __init__(self) -> None:
        self._counter = 0

    def _next_id(self) -> str:
        self._counter += 1
        return f"mock_{self._counter}"

    @staticmethod
    def _extract_title(text: str) -> str:
        """Pull the task text out of e.g. 'Remind me to review the PR at 4 PM and list my tasks'."""
        patterns = [
            r"remind me to\s+",
            r"remind me\s+",
            r"remember to\s+",
            r"add (?:a )?(?:task|note)(?: to| for| that)?:?\s*",
            r"save (?:a )?(?:task|note)?(?: to| for| that)?:?\s*",
            r"note(?: that| down)?:?\s+",
            r"add\s+",
        ]
        title = ""
        for p in patterns:
            m = re.search(p, text, flags=re.IGNORECASE)
            if m:
                title = text[m.end():]
                break
        # Cut off a trailing "and list my tasks" style request
        title = re.split(r"\s+(?:and|then)\s+(?:list|show)\b", title, flags=re.IGNORECASE)[0]
        title = title.strip(" .!?,")
        return title[:1].upper() + title[1:] if title else ""

    def chat(self, messages: list[dict], tools: list[dict], tool_choice: str = "auto") -> dict:
        # Find tool results produced after the latest user message
        last_user_idx = max(i for i, m in enumerate(messages) if m["role"] == "user")
        tool_results = [m["content"] for m in messages[last_user_idx + 1:] if m["role"] == "tool"]

        # After tools have run (or when forced to answer) -> final text answer
        if tool_results or tool_choice == "none":
            if not tool_results:
                return {"content": "(mock) I could not finish within the step limit.", "tool_calls": []}
            return {"content": "(mock) " + "\n".join(tool_results), "tool_calls": []}

        user_text = messages[last_user_idx]["content"]
        lower = user_text.lower()
        wants_add = any(w in lower for w in self.ADD_WORDS)
        wants_list = any(w in lower for w in self.LIST_WORDS)

        calls = []
        if wants_add:
            calls.append(
                {
                    "id": self._next_id(),
                    "name": "add_task",
                    "arguments": json.dumps({"title": self._extract_title(user_text)}),
                }
            )
        if wants_list:
            calls.append({"id": self._next_id(), "name": "list_tasks", "arguments": "{}"})

        if calls:
            return {"content": None, "tool_calls": calls}
        return {
            "content": f"(mock) I can save tasks and list them. You said: {user_text}",
            "tool_calls": [],
        }


def get_llm():
    """Mock if USE_MOCK=true or no API key; otherwise Groq."""
    use_mock = os.getenv("USE_MOCK", "false").strip().lower() in ("1", "true", "yes")
    if use_mock or not os.getenv(""):
        return MockLLM()
    return GroqLLM()
