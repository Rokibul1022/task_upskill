# Task & Notes Agent (Groq + FastAPI)

A small agent that takes a natural-language request, lets an LLM (Groq) decide whether to call a tool or answer directly, runs the tools in Python, sends the results back to the LLM, and returns a **final answer + execution trace**. The loop is capped at **4 LLM calls**.

Tools: `add_task(title)` and `list_tasks()`, stored in a local JSON file (`data/tasks.json`).

---

## Setup & running instrcutions-

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env              # then put your GROQ_API_KEY in .env
```

**Terminal:**
```bash
python cli.py "Remind me to review the PR at 4 PM and list my current tasks"
```

**Web app:**
```bash
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000 for the UI, or http://127.0.0.1:8000/docs for Swagger.

**Offline / no API key:** set `USE_MOCK=true` in `.env` (the mock is also used automatically if `GROQ_API_KEY` is missing). The mock is a deterministic, rule-based fake LLM with the same interface, so the full loop, tools and trace can be tested without network access.

### Endpoints
| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Web UI |
| POST | `/chat` | `{"message": "..."}` → final answer + trace |
| GET | `/tasks` | Raw saved tasks |

---

## Workflow

```
User ──► FastAPI POST /chat ──► run_agent(message)
                                   │
                                   ▼
             ┌──── Groq LLM (system prompt + tool schemas, temperature 0)
             │            │
             │   tool_calls?  ── no ──► final answer ──► JSON {final_answer, trace, ...}
             │            │ yes
             │            ▼
             │   dispatch(name, args)  → only registered Python tools run
             │            │              (args validated, errors returned as text)
             │            ▼
             └─── tool results appended as "tool" messages (next iteration)

             Max 4 iterations; the 4th call uses tool_choice="none" to force a text answer.
```

### Methods & design decisions
- **Custom loop, no framework.** `app/agent.py` is a plain `for` loop over `MAX_STEPS = 4`. One iteration = one LLM call, so the model can call several tools and still produce a final answer within the cap.
- **The LLM decides, Python executes.** The model only sees JSON tool schemas. When it returns a tool call, `dispatch()` in `app/tools.py` maps the name to a registered function. Unknown tools are rejected.
- **Parallel tool calls.** Groq can return several tool calls in one response (e.g. `add_task` + `list_tasks`). They are executed in the returned order. The assistant message with `tool_calls` is appended first, then one `tool` message per call with the matching `tool_call_id`.
- **Guaranteed ending.** On the last allowed iteration the agent calls the LLM with `tool_choice="none"`, so it always ends with a text answer and can never loop forever.
- **Safe tool execution.** Arguments are parsed with `json.loads` in a try/except. Wrong/missing arguments, empty or too-long titles, and unknown tools become `"Error: ..."` strings sent back to the LLM, which explains them to the user. They never crash the loop.
- **Predictable output.** Every response has the same shape: `final_answer`, `trace`, `iterations`, `tool_calls_count`, `stop_reason` (`final_answer | max_steps | empty_input | error`) and `llm` (`groq | mock | none`).
- **Empty input** is handled before any LLM call (`stop_reason: "empty_input"`).
- **LLM/API errors** (bad key, network, malformed tool generation) are caught and recorded in the trace with `stop_reason: "error"`.
- **Low temperature** (`0`) for predictable tool selection.
- **Storage:** local JSON. A missing or corrupt file is treated as an empty list.
- **Layers:** `main.py` = HTTP only, `agent.py` = loop + trace, `llm.py` = Groq/Mock clients with one shared `chat()` interface, `tools.py` = tools + storage + dispatcher.

---

## Sample input / output

> Outputs below were produced with `USE_MOCK=true`. With Groq the `final_answer` is written in natural language by the model; the trace structure is identical.

**1. Add + list (two tools in one LLM response)**
```bash
python cli.py "Remind me to review the PR at 4 PM and list my current tasks"
```
```json
{
  "final_answer": "(mock) Task saved: #1 'Review the PR at 4 PM'\n1. Review the PR at 4 PM",
  "trace": [
    {"iteration": 1, "type": "tool_call", "tool": "add_task",
     "args": {"title": "Review the PR at 4 PM"}, "result": "Task saved: #1 'Review the PR at 4 PM'", "ok": true},
    {"iteration": 1, "type": "tool_call", "tool": "list_tasks",
     "args": {}, "result": "1. Review the PR at 4 PM", "ok": true},
    {"iteration": 2, "type": "final_answer",
     "content": "(mock) Task saved: #1 'Review the PR at 4 PM'\n1. Review the PR at 4 PM"}
  ],
  "iterations": 2,
  "tool_calls_count": 2,
  "stop_reason": "final_answer",
  "llm": "mock"
}
```

**2. General question (no tool needed)**
```bash
python cli.py "What is the capital of France?"
```
```json
{
  "final_answer": "(mock) I can save tasks and list them. You said: What is the capital of France?",
  "trace": [{"iteration": 1, "type": "final_answer", "content": "..."}],
  "iterations": 1, "tool_calls_count": 0, "stop_reason": "final_answer", "llm": "mock"
}
```

**3. Empty input**
```bash
python cli.py "   "
```
```json
{
  "final_answer": "Please type a request, e.g. 'Remind me to call Sam at 5 PM'.",
  "trace": [], "iterations": 0, "tool_calls_count": 0, "stop_reason": "empty_input", "llm": "none"
}
```

**4. Invalid / empty task title**
```bash
python cli.py "Add a task"
```
```json
{
  "final_answer": "(mock) Error: Task title cannot be empty.",
  "trace": [
    {"iteration": 1, "type": "tool_call", "tool": "add_task", "args": {"title": ""},
     "result": "Error: Task title cannot be empty.", "ok": false},
    {"iteration": 2, "type": "final_answer", "content": "(mock) Error: Task title cannot be empty."}
  ],
  "iterations": 2, "tool_calls_count": 1, "stop_reason": "final_answer", "llm": "mock"
}
```

**5. LLM/API failure (invalid key or no network)**
```json
{
  "final_answer": "Sorry, the language model request failed. Please try again.",
  "trace": [{"iteration": 1, "type": "error", "error": "LLM call failed: ..."}],
  "iterations": 1, "tool_calls_count": 0, "stop_reason": "error", "llm": "groq"
}
```

---

## Project structure
```
task-agent/
├── app/
│   ├── __init__.py   # loads .env
│   ├── main.py       # FastAPI: GET /, POST /chat, GET /tasks
│   ├── agent.py      # run_agent(): bounded loop + trace
│   ├── llm.py        # GroqLLM, MockLLM, get_llm()
│   └── tools.py      # storage, add_task, list_tasks, TOOL_SCHEMAS, dispatch()
├── static/index.html # single-page UI
├── data/tasks.json   # created automatically
├── cli.py
├── .env.example
├── requirements.txt
└── README.md
```

## Limitations
- Reminders are **saved**, not scheduled. No notification is sent at the given time.
- Single-user JSON storage (no locking); fine for this demo.
