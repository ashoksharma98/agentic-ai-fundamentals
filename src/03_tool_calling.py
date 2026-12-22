import os
import sys
import time
import json
from typing import Literal
from dotenv import load_dotenv
from openai import OpenAI, APIError
from pydantic import BaseModel, Field

def create_client() -> OpenAI:
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    return OpenAI(api_key=api_key)


SYSTEM_PROMPT = """
    You are a Personal Ops & Knowledge Assistant.
    Help the user manage personal tasks and answer questions using your tools.

    Rules:
    1. Use tools when you need real task data or need to save a new task. Do not make up task lists.
    2. Read tools (like list_tasks) only fetch data. Write tools (like add_task) change stored data.
    3. If something important is missing for a write action (such as no task title), ask a clear question instead of guessing.
    4. Keep your final reply short, clear, and helpful.
""".strip()


class TaskItem(BaseModel):
    id: int
    title: str
    due: str | None = None
    done: bool = False


class OpsStore:
    """Simple in-memory task list for our assistant."""

    def __init__(self) -> None:
        self.tasks: list[TaskItem] = [
            TaskItem(id=1, title="Review weekly task backlog", due="Sunday", done=False),
            TaskItem(id=2, title="Clean up project notes folder", due=None, done=True),
        ]
        self._next_id = 3

    def list_tasks(self, status: Literal["all", "open", "done"] = "all") -> list[dict]:
        if status == "open":
            items = [t for t in self.tasks if not t.done]
        elif status == "done":
            items = [t for t in self.tasks if t.done]
        else:
            items = self.tasks
        return [t.model_dump() for t in items]

    def add_task(self, title: str, due: str | None = None) -> dict:
        clean_title = title.strip()
        if not clean_title:
            return {"error": "Task title cannot be empty."}
        task = TaskItem(id=self._next_id, title=clean_title, due=due, done=False)
        self._next_id += 1
        self.tasks.append(task)
        return {"created": task.model_dump()}


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_tasks",
            "description": "Read saved tasks. Use this to check existing or open tasks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["all", "open", "done"],
                        "description": "Filter tasks by status. Default is 'all'.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_task",
            "description": "Save a new task to the task list. Only call when a clear task title is given.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Short description of the task.",
                    },
                    "due": {
                        "type": "string",
                        "description": "Optional due day or date, such as 'Tomorrow' or 'Friday'.",
                    },
                },
                "required": ["title"],
            },
        },
    },
]

READ_ONLY_TOOLS = {"list_tasks"}
WRITE_TOOLS = {"add_task"}

def run_tool(store: OpsStore, name: str, raw_args: str) -> str:
    try:
        args = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError as exc:
        return json.dumps({"error": f"Bad tool arguments: {exc}"})

    try:
        if name in READ_ONLY_TOOLS:
            if name == "list_tasks":
                status = args.get("status", "all")
                if status not in ("all", "open", "done"):
                    return json.dumps({"error": f"Invalid status: {status}"})
                result = {"tasks": store.list_tasks(status=status)}
            else:
                result = {"error": f"Unknown read tool: {name}"}
        elif name in WRITE_TOOLS:
            if name == "add_task":
                title = args.get("title", "")
                if not isinstance(title, str):
                    return json.dumps({"error": "Title must be text."})
                
                due = args.get("due")
                if due is not None and not isinstance(due, str):
                    return json.dumps({"error": "Due must be text or null."})
                result = store.add_task(title=title, due=due)
            else:
                result = {"error": f"Unknown write tool: {name}"}
        else:
            result = {"error": f"Unknown tool: {name}"}
    except Exception as exc:
        result = {"error": f"Tool failed: {type(exc).__name__}: {exc}"}

    return json.dumps(result)


def handle_one_turn(
    client: OpenAI,
    store: OpsStore,
    user_prompt: str,
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
    max_completion_tokens: int = 512,
) -> dict:
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    start = time.perf_counter()
    first = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        tools=TOOLS,
        temperature=temperature,
        max_completion_tokens=max_completion_tokens
    )

    msg = first.choices[0].message
    finish_reason = first.choices[0].finish_reason
    tools_used: list[str] = []

    if msg.tool_calls:
        messages.append(msg.model_dump())

        for call in msg.tool_calls:
            fn_name = call.function.name
            fn_args = call.function.arguments
            tools_used.append(fn_name)
            print(f"  [Tool Call] {fn_name}({fn_args})")

            tool_output = run_tool(store=store, name=fn_name, raw_args=fn_args)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": tool_output,
            })

        second = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
        )
        final_msg = second.choices[0].message
        finish_reason = second.choices[0].finish_reason
        final_text = final_msg.content or ""
    else:
        final_text = msg.content or ""

    elapsed_ms = (time.perf_counter() - start) * 1000
    return {
        "text": final_text,
        "tools_used": tools_used,
        "finish_reason": finish_reason,
        "latency_ms": round(elapsed_ms, 1),
    }


def main() -> int:
    test_prompts = [
        "What open tasks do I have right now?",
        "Add a task to buy groceries on Friday.",
        "Show all my tasks now.",
    ]

    try:
        client = create_client()
    except RuntimeError as exc:
        print(f"[Config Error] {exc}", file=sys.stderr)
        return 1

    for idx, prompt in enumerate(test_prompts, start=1):
        print(f"\n==================== Turn {idx} ====================")
        print(f"User: {prompt}")

        store = OpsStore()

        try:
            out = handle_one_turn(client=client, store=store, user_prompt=prompt)
        except APIError as exc:
            print(
                f"[OpenAI API Error] status={exc.status_code} message={exc.message}",
                file=sys.stderr,
            )
            continue


        print(f"Tools used: {out['tools_used']} | Finish: {out['finish_reason']} | {out['latency_ms']} ms")
        print(f"Assistant: {out['text']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
