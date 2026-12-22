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
    Help the user manage personal tasks using your tools.

    Rules:
    1. Use tools when you need real task data or need to save a new task. Never guess task lists.
    2. You can call tools across multiple steps if needed (for example, check existing tasks first, then add a task).
    3. If something important is missing for adding a task (like a clear title), ask a short question instead of guessing.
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


def ask_user_approval(fn_name: str, args: dict) -> bool:
    title = args.get("title", "")
    due = args.get("due")
    due_text = f" (due: {due})" if due else ""

    print(f"\n  [Approval Needed] Tool '{fn_name}' wants to add task: '{title}'{due_text}")

    while True:
        answer = input("  Allow this change? (y/n): ").strip().lower()
        
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False

        print("  Please type 'y' or 'n'.")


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

                approved = ask_user_approval(fn_name=name, args={"title": title, "due": due})
                if not approved:
                    result = {"cancelled": True, "reason": "User declined saving the task."}
                else:
                    result = store.add_task(title=title, due=due)
            else:
                result = {"error": f"Unknown write tool: {name}"}
        else:
            result = {"error": f"Unknown tool: {name}"}
    except Exception as exc:
        result = {"error": f"Tool failed: {type(exc).__name__}: {exc}"}

    return json.dumps(result)


def run_agent_turn(
    client: OpenAI,
    store: OpsStore,
    user_prompt: str,
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
    max_completion_tokens: int = 512,
    max_steps: int = 5,
    max_seconds: float = 30.0,
) -> dict:
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    start = time.perf_counter()
    steps_used = 0
    tools_used: list[str] = []
    final_text = ""
    finish_reason = "unknown"
    stopped_reason = "completed"

    while steps_used < max_steps:
        elapsed = time.perf_counter() - start
        if elapsed > max_seconds:
            stopped_reason = "timeout"
            final_text = "I stopped because this request took too long."
            break

        steps_used += 1

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOLS,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
        )

        choice = response.choices[0]
        msg = choice.message
        finish_reason = choice.finish_reason or "unknown"

        if msg.tool_calls:
            messages.append(msg.model_dump())
            for call in msg.tool_calls:
                fn_name = call.function.name
                fn_args = call.function.arguments
                tools_used.append(fn_name)

                print(f"  [Step {steps_used} Tool] {fn_name}({fn_args})")

                tool_output = run_tool(store=store, name=fn_name, raw_args=fn_args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": tool_output,
                })
            continue

        final_text = msg.content or ""
        stopped_reason = "completed"
        break

    else:
        stopped_reason = "max_steps"
        final_text = "I stopped after reaching the maximum number of steps."

    total_ms = round((time.perf_counter() - start) * 1000, 1)
    return {
        "text": final_text,
        "tools_used": tools_used,
        "steps_used": steps_used,
        "stopped_reason": stopped_reason,
        "finish_reason": finish_reason,
        "latency_ms": total_ms,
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

    store = OpsStore()

    for idx, prompt in enumerate(test_prompts, start=1):
        print(f"\n==================== Turn {idx} ====================")
        print(f"User: {prompt}")

        try:
            out = run_agent_turn(client=client, store=store, user_prompt=prompt)
        except APIError as exc:
            print(
                f"[OpenAI API Error] status={exc.status_code} message={exc.message}",
                file=sys.stderr,
            )
            continue


        print(
            f"Steps: {out['steps_used']} | Stop: {out['stopped_reason']} | "
            f"Tools: {out['tools_used']} | {out['latency_ms']} ms"
        )
        print(f"Assistant: {out['text']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
