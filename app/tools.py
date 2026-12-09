"""Tools the agent can use + JSON storage + safe dispatcher.

The LLM only ever sees TOOL_SCHEMAS. It can *request* a tool by name;
`dispatch()` is the only place where Python actually runs a tool.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "tasks.json"
MAX_TITLE_LEN = 200


# ---------------------------------------------------------------- storage
def _load() -> list[dict]:
    """Read tasks from disk. Missing or corrupt file -> empty list (never crash)."""
    try:
        data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        tasks = data.get("tasks", []) if isinstance(data, dict) else []
        return tasks if isinstance(tasks, list) else []
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return []


def _save(tasks: list[dict]) -> None:
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    DATA_FILE.write_text(json.dumps({"tasks": tasks}, indent=2), encoding="utf-8")


def get_all_tasks() -> list[dict]:
    """Raw task records (used by the GET /tasks endpoint)."""
    return _load()


# ------------------------------------------------------------------ tools
def add_task(title: str) -> str:
    """Add a short task/note and confirm it was saved."""
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Task title cannot be empty.")
    title = title.strip()
    if len(title) > MAX_TITLE_LEN:
        raise ValueError(f"Task title too long (max {MAX_TITLE_LEN} chars).")

    tasks = _load()
    new_id = max((t.get("id", 0) for t in tasks), default=0) + 1
    tasks.append(
        {
            "id": new_id,
            "title": title,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    _save(tasks)
    return f"Task saved: #{new_id} '{title}'"


def list_tasks() -> str:
    """Return the current list of tasks/notes (or a message if empty)."""
    tasks = _load()
    if not tasks:
        return "No tasks saved yet."
    return "\n".join(f"{i}. {t.get('title', '')}" for i, t in enumerate(tasks, start=1))


# ------------------------------------------------------- schemas for LLM
TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "add_task",
            "description": (
                "Save a short task, reminder, or note for the user. "
                "Include any time/date the user mentioned inside the title."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Short task text, e.g. 'Review the PR at 4 PM'",
                    }
                },
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_tasks",
            "description": (
                "Return all saved tasks/notes. Use when the user asks to see, "
                "list, or check their tasks."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

TOOLS = {"add_task": add_task, "list_tasks": list_tasks}


# -------------------------------------------------------------- dispatch
def dispatch(name: str, raw_args: str | dict | None) -> tuple[bool, str, dict]:
    """Run a registered tool safely.

    Returns (ok, result_text, parsed_args). NEVER raises: every problem is
    turned into an "Error: ..." string that goes back to the LLM.
    """
    # 1. Parse arguments (LLMs send them as a JSON string)
    args: Any
    if raw_args is None or raw_args == "":
        args = {}
    elif isinstance(raw_args, dict):
        args = raw_args
    else:
        try:
            args = json.loads(raw_args)
        except (json.JSONDecodeError, TypeError):
            return False, "Error: invalid JSON arguments", {}
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return False, "Error: arguments must be a JSON object", {}

    # 2. Only registered tools may run
    func = TOOLS.get(name)
    if func is None:
        return False, f"Error: unknown tool '{name}'", args

    # 3. Execute with clean error handling
    try:
        return True, func(**args), args
    except TypeError:
        return False, f"Error: invalid arguments for {name}", args
    except ValueError as e:
        return False, f"Error: {e}", args
    except Exception as e:  # last-resort guard so the loop never crashes
        return False, f"Error: tool failed: {e}", args
