# Personal Ops & Knowledge Assistant

A learning project that builds a small AI agent **from scratch**, using only the OpenAI SDK, Pydantic and FastAPI. No agent frameworks.

The goal is to understand the core building blocks of agentic AI (tool calling, agent loops, memory, routing, reflection, safety) before moving to frameworks like LangChain or LangGraph, so that what those frameworks do under the hood is no longer a black box.

The assistant itself is a simple "personal ops" helper: it manages a task list and a set of personal notes, and refuses requests outside that scope.

> This project is for learning only. All data (tasks, notes, sessions) is kept in memory and is lost when the program stops.

## Lessons

Each file in `src/` adds one concept on top of the previous one. Read and run them in order.

| # | File | Concept | What you learn |
|---|------|---------|----------------|
| 01 | `01_first_api_call.py` | First API call | Create a client from env vars, send one prompt with Chat Completions, read the reply, latency and token usage. |
| 02 | `02_structured_output.py` | Structured output | Use a system prompt with scope rules and parse the reply into a typed Pydantic model (`intent`, `action`, `confidence`, `missing_info`) to answer, clarify or refuse. |
| 03 | `03_tool_calling.py` | Tool calling | Describe `list_tasks` (read) and `add_task` (write) as function tools, run the tool the model asks for, and send the result back. |
| 04 | `04_agent_loop.py` | Agent loop | Let the model call tools over several steps until it gives a final answer, with a step limit and a y/n approval before write tools. |
| 05 | `05_context_rag_memory.py` | Context, RAG & memory | Add `search_notes` / `add_note` so answers come only from retrieved notes, and keep conversation history across turns. |
| 06 | `06_reasoning_routing_reflection.py` | Routing & reflection | Route each request to direct chat or the tool agent, and run a reflection check that verifies (and can revise) the final reply. |
| 07 | `07_checks_safety_testing.py` | Safety & testing | Block prompt-injection / secret-extraction phrases, treat notes and tool output as data (not instructions), and run smoke tests that check routing. |
| — | `main.py` | FastAPI service | Everything above combined into an HTTP API with per-session state and an async approval flow for write tools. |

## Requirements

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- An OpenAI API key

## Setup

```bash
# install dependencies into .venv
uv sync

# create your local env file and add your key
cp .env.example .env
```

Then edit `.env`:

```env
OPENAI_API_KEY=sk-...
OPENAI_MODEL=
```

`.env` is in `.gitignore`, so your key is never committed. Note: the lessons currently use `gpt-4o-mini` directly in the code; `OPENAI_MODEL` is reserved for making the model configurable.

## Running the lessons

Each lesson is a standalone script with built-in example prompts:

```bash
uv run python src/01_first_api_call.py
uv run python src/02_structured_output.py
uv run python src/03_tool_calling.py
uv run python src/04_agent_loop.py               # asks y/n before write tools
uv run python src/05_context_rag_memory.py       # asks y/n before write tools
uv run python src/06_reasoning_routing_reflection.py
uv run python src/07_checks_safety_testing.py    # runs smoke tests, prints PASS/FAIL
```

## Running the API

```bash
uv run uvicorn main:app --app-dir src --reload
```

Interactive docs are then available at http://127.0.0.1:8000/docs.

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check. |
| `POST` | `/chat` | Send a message. Body: `{"session_id": "default", "message": "...", "allow_writes": true}` |
| `POST` | `/approvals/{approval_id}` | Approve or reject a pending write tool. Body: `{"approved": true}` |
| `GET` | `/sessions/{session_id}/state` | View a session's tasks, notes and request traces. |

### Example flow

```bash
# 1. ask the assistant to add a task
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "message": "Add a task to buy groceries on Friday."}'
```

Because `add_task` changes data, the API pauses and returns:

```json
{
  "status": "approval_required",
  "approval_id": "<uuid>",
  "tool_name": "add_task",
  "args": {"title": "Buy groceries", "due": "Friday"}
}
```

```bash
# 2. approve it (or send false to reject)
curl -X POST http://127.0.0.1:8000/approvals/<uuid> \
  -H "Content-Type: application/json" \
  -d '{"approved": true}'

# 3. inspect what the session now holds
curl http://127.0.0.1:8000/sessions/demo/state
```

Each `/chat` response includes a `trace` with the route taken, tools used, steps, stop reason, whether reflection ran, and latency.

## How a request flows (`main.py`)

```
user message
   │
   ├─ safety check ──(blocked phrase)──► refuse
   │
   ├─ router (LLM) ──► direct_chat ──► single reply
   │
   └─► agent_tools loop (max 5 steps / 30 s)
          ├─ read tool  (list_tasks, search_notes) ─► run immediately
          ├─ write tool (add_task, add_note)       ─► pause for approval
          └─ final reply ─► reflection check ─► response + trace
```

## Project structure

```
personal_ops_assistant/
├── src/
│   ├── 01_first_api_call.py
│   ├── 02_structured_output.py
│   ├── 03_tool_calling.py
│   ├── 04_agent_loop.py
│   ├── 05_context_rag_memory.py
│   ├── 06_reasoning_routing_reflection.py
│   ├── 07_checks_safety_testing.py
│   └── main.py
├── .env.example
├── pyproject.toml
└── uv.lock
```

## Limitations

- All storage is in memory; restarting clears tasks, notes, sessions and pending approvals.
- The safety check is a simple phrase blocklist, meant to show the idea, not to be a real defense.
- The model name is hardcoded to `gpt-4o-mini`.

## Next steps

Rebuild the same assistant with LangChain / LangGraph and compare how each concept above maps to framework features (tools, agents, memory, graphs, checkpoints, human-in-the-loop).
