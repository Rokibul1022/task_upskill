"""FastAPI layer: HTTP only. All agent logic lives in app/agent.py."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.agent import run_agent
from app.tools import get_all_tasks

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="Task & Notes Agent", version="1.0.0")


class ChatRequest(BaseModel):
    # No min_length on purpose: empty input is handled by the agent with a clean 200 response.
    message: str = ""


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    try:
        return run_agent(req.message)
    except Exception as e:  # last-resort guard: same response shape, server stays up
        return {
            "final_answer": "Sorry, something went wrong.",
            "trace": [{"iteration": 0, "type": "error", "error": str(e)}],
            "iterations": 0,
            "tool_calls_count": 0,
            "stop_reason": "error",
            "llm": "none",
        }


@app.get("/tasks")
def tasks() -> dict:
    return {"tasks": get_all_tasks()}
