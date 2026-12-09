
"""
Bounded Task & Notes Agent.

One iteration = one LLM API call.
Maximum iterations = MAX_STEPS (default: 4).

The LLM decides whether to call a tool.
Python validates and executes the requested tool.
Tool results are returned to the LLM until a final answer is generated.
"""

from __future__ import annotations

import json
import os
import logging

from app.llm import get_llm
from app.tools import TOOL_SCHEMAS, dispatch


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MAX_STEPS = max(1, int(os.getenv("MAX_STEPS", "4")))

logger = logging.getLogger(__name__)


# --------------------------------------------------
# System Instructions
# --------------------------------------------------

SYSTEM_PROMPT = """
You are a helpful Task & Notes Assistant.

AVAILABLE TOOLS:

1. add_task(title)
   - Saves a task, reminder, or note.
   - Requires a non-empty string title.
   - Preserve dates and times inside the task title.

2. list_tasks()
   - Retrieves all saved tasks and notes.
   - Takes no arguments.

TOOL USAGE RULES:

- If the user asks to add, save, remember, or note something,
  use add_task.

- If the user asks to see, list, or check saved tasks,
  use list_tasks.

- If the user requests both adding and listing,
  call add_task first, then list_tasks.

- Never call add_task with an empty or whitespace-only title.

- If the user wants to add a task but provides no task content,
  ask the user what they want to save.

- For general knowledge questions, greetings, and conversations,
  respond directly without calling tools.

- After receiving tool results, provide a clear final response.

- If a tool returns an error, explain the error honestly.
  Never claim an unsuccessful operation was completed.

- You only save reminders.
  Never claim to send notifications or scheduled alerts.

Keep responses short, accurate, and helpful.
"""


# --------------------------------------------------
# Standard Result
# --------------------------------------------------

def _result(
    answer: str,
    trace: list[dict],
    iterations: int,
    stop_reason: str,
    llm_name: str,
) -> dict:

    return {
        "final_answer": answer,
        "trace": trace,
        "iterations": iterations,
        "tool_calls_count": sum(
            1 for item in trace
            if item["type"] == "tool_call"
        ),
        "stop_reason": stop_reason,
        "llm": llm_name,
    }


# --------------------------------------------------
# Tool Argument Validation
# --------------------------------------------------

def validate_tool_arguments(
    tool_name: str,
    arguments: dict,
) -> tuple[bool, str]:

    if not isinstance(arguments, dict):
        return False, "Invalid tool arguments."

    if tool_name == "add_task":

        title = arguments.get("title")

        if not isinstance(title, str):
            return False, "Task title must be a string."

        if not title.strip():
            return False, "Task title cannot be empty."

    elif tool_name == "list_tasks":

        if arguments:
            return False, "list_tasks does not accept arguments."

    else:
        return False, f"Unknown tool: {tool_name}"

    return True, ""


# --------------------------------------------------
# Main Agent Loop
# --------------------------------------------------

def run_agent(message: str | None) -> dict:

    trace: list[dict] = []

    # 1. Validate user input

    if not isinstance(message, str) or not message.strip():

        return _result(
            answer="Please enter a valid request.",
            trace=trace,
            iterations=0,
            stop_reason="empty_input",
            llm_name="none",
        )

    # 2. Initialize LLM

    try:
        llm = get_llm()

    except Exception as e:

        logger.exception("LLM initialization failed")

        trace.append({
            "iteration": 0,
            "type": "error",
            "error": str(e),
        })

        return _result(
            answer="Sorry, the language model is unavailable.",
            trace=trace,
            iterations=0,
            stop_reason="error",
            llm_name="none",
        )

    # 3. Initialize conversation

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": message.strip(),
        },
    ]

    # 4. Bounded agent loop

    for step in range(1, MAX_STEPS + 1):

        is_last_step = step == MAX_STEPS

        try:

            # On the final iteration, force a text response.
            reply = llm.chat(
                messages,
                TOOL_SCHEMAS,
                tool_choice="none" if is_last_step else "auto",
            )

        except Exception as e:

            logger.exception("LLM request failed")

            trace.append({
                "iteration": step,
                "type": "error",
                "error": str(e),
            })

            return _result(
                answer="Sorry, the LLM request failed. Please try again.",
                trace=trace,
                iterations=step,
                stop_reason="error",
                llm_name=llm.name,
            )

        # 5. Validate LLM response structure

        if not isinstance(reply, dict):

            trace.append({
                "iteration": step,
                "type": "error",
                "error": "Invalid LLM response format.",
            })

            return _result(
                answer="Sorry, I received an invalid response.",
                trace=trace,
                iterations=step,
                stop_reason="error",
                llm_name=llm.name,
            )

        tool_calls = reply.get("tool_calls") or []

        # 6. No tool call = final response

        if not tool_calls:

            answer = (
                reply.get("content") or ""
            ).strip()

            if not answer:
                answer = "I couldn't generate a response. Please try again."

            trace.append({
                "iteration": step,
                "type": "final_answer",
                "content": answer,
            })

            return _result(
                answer=answer,
                trace=trace,
                iterations=step,
                stop_reason="final_answer",
                llm_name=llm.name,
            )

        # 7. Process tool calls

        assistant_tool_calls = []

        for tc in tool_calls:

            assistant_tool_calls.append({
                "id": tc["id"],
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": (
                        tc.get("arguments") or "{}"
                    ),
                },
            })

        # Append assistant message before tool results.

        messages.append({
            "role": "assistant",
            "content": reply.get("content"),
            "tool_calls": assistant_tool_calls,
        })

        # 8. Execute each requested tool

        for tc in tool_calls:

            tool_name = tc.get("name", "")
            raw_arguments = tc.get("arguments") or "{}"

            try:

                # Parse JSON arguments

                if isinstance(raw_arguments, str):
                    arguments = json.loads(raw_arguments)
                elif isinstance(raw_arguments, dict):
                    arguments = raw_arguments
                else:
                    raise ValueError("Invalid tool argument format.")

                # Validate before dispatch

                valid, error_message = validate_tool_arguments(
                    tool_name,
                    arguments,
                )

                if not valid:

                    ok = False
                    output = error_message

                else:

                    # Execute registered Python tool

                    ok, output, arguments = dispatch(
                        tool_name,
                        raw_arguments if isinstance(raw_arguments, str)
                        else json.dumps(raw_arguments),
                    )

                # Normalize tool output

                if not isinstance(output, str):
                    output = json.dumps(output, default=str)

            except (json.JSONDecodeError, ValueError, TypeError) as e:

                ok = False
                output = f"Invalid tool arguments: {str(e)}"
                arguments = {}

            except Exception as e:

                logger.exception("Tool execution failed: %s", tool_name)

                ok = False
                output = "Tool execution failed."
                arguments = {}

            # 9. Record execution trace

            trace.append({
                "iteration": step,
                "type": "tool_call",
                "tool": tool_name,
                "args": arguments,
                "result": output,
                "ok": ok,
            })

            # 10. Send tool result back to LLM

            messages.append({
                "role": "tool",
                "tool_call_id": tc.get("id", ""),
                "content": output,
            })

    # 11. Safety fallback

    return _result(
        answer="I reached the maximum step limit before finishing. Please try again.",
        trace=trace,
        iterations=MAX_STEPS,
        stop_reason="max_steps",
        llm_name=llm.name,
    )
