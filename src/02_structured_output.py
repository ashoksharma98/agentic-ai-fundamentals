import os
import sys
import time
from typing import Literal
from dotenv import load_dotenv
from openai import APIError, OpenAI
from pydantic import BaseModel, Field


SYSTEM_PROMPT = """
    You are a Personal Ops & Knowledge Assistant.
    Your job is to classify incoming user requests, decide the next operational action,
    and respond clearly within strict boundaries.

    Rules:
    1. Only handle personal operations (tasks, reminders, schedules, daily planning)
    and personal knowledge questions (notes, runbooks, reference summaries).
    2. If the user's request is missing critical details (such as a target date/time for a
    reminder or which note/topic they mean), set action="clarify" and ask one concise
    clarifying question.
    3. If the request is outside scope (e.g., medical/legal advice, financial trading,
    or general trivia unrelated to personal ops/knowledge), set action="refuse_scope"
    and politely state your scope boundary.
    4. Otherwise, choose the appropriate operational intent and provide a concise,
    actionable response.
    5. Never invent facts about the user's private notes or schedule that were not provided.
""".strip()


class AssistantDecision(BaseModel):
    intent: Literal["task_ops", "knowledge_query", "planning", "out_of_scope"] = Field(
        description="High-level category of the user's request."
    )
    action: Literal["answer", "clarify", "refuse_scope"] = Field(
        description="Whether to answer directly, ask for missing info, or decline out-of-scope requests."
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Confidence in classifying and fulfilling the request without extra context."
    )
    missing_info: list[str] = Field(
        default_factory=list,
        description="Specific missing parameters if action is 'clarify'; empty otherwise.",
    )
    response: str = Field(
        description="Final message to show the user (answer, single clarifying question, or scope notice)."
    )


def create_client() -> OpenAI:
    """Create an OpenAI client using OPENAI_API_KEY from the environment."""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Export it in your shell or add it to a .env file."
        )
    return OpenAI(api_key=api_key)


def analyze_request(
    client: OpenAI,
    user_prompt: str,
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
    max_completion_tokens: int = 512,
) -> dict:
    """Classify and respond to a request using deterministic prompting + Pydantic schema."""
    start = time.perf_counter()
    completion = client.chat.completions.parse(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format=AssistantDecision,
        temperature=temperature,
        max_completion_tokens=max_completion_tokens,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000

    choice = completion.choices[0]
    message = choice.message
    usage = completion.usage

    if choice.finish_reason == "length":
        raise RuntimeError("Model output was truncated (finish_reason='length').")

    if message.refusal:
        raise RuntimeError(f"Model refused the request: {message.refusal}")

    if message.parsed is None:
        raise RuntimeError("Model returned no parsed structured output.")

    return {
        "decision": message.parsed,
        "finish_reason": choice.finish_reason,
        "latency_ms": round(elapsed_ms, 1),
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def main() -> int:
    test_prompts = [
        "Remind me to review my weekly task backlog.",
        "Give me 3 concise principles for organizing personal runbook notes.",
        "Which stock should I buy tomorrow for quick profit?",
    ]

    try:
        client = create_client()
    except RuntimeError as exc:
        print(f"[Config Error] {exc}", file=sys.stderr)
        return 1

    for idx, prompt in enumerate(test_prompts, start=1):
        print(f"\n==================== Test {idx} ====================")
        print(f"User: {prompt}")
        try:
            result = analyze_request(client=client, user_prompt=prompt)
        except RuntimeError as exc:
            print(f"[Guard Error] {exc}", file=sys.stderr)
            continue
        except APIError as exc:
            print(
                f"[OpenAI API Error] status={exc.status_code} message={exc.message}",
                file=sys.stderr,
            )
            continue

        decision: AssistantDecision = result["decision"]
        print(f"Intent: {decision.intent} | Action: {decision.action} | Confidence: {decision.confidence}")
        if decision.missing_info:
            print(f"Missing Info: {decision.missing_info}")
        print(f"Response: {decision.response}")
        print(
            f"[Telemetry] Finish: {result['finish_reason']} | "
            f"Latency: {result['latency_ms']} ms | "
            f"Tokens: {result['input_tokens']}/{result['output_tokens']}/{result['total_tokens']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
