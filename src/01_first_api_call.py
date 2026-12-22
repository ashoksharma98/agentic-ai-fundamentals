import os
import sys
import time
from dotenv import load_dotenv
from openai import APIError, OpenAI


def create_client() -> OpenAI:
    """Create an OpenAI client using OPENAI_API_KEY from the environment."""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Export it in your shell or add it to a .env file."
        )
    return OpenAI(api_key=api_key)


def ask_once(
    client: OpenAI,
    prompt: str,
    model: str = "gpt-4o-mini",
    temperature: float = 0.2,
    max_tokens: int = 512,
) -> dict:
    """Send a single raw prompt via OpenAI Chat Completions and return text + telemetry."""
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000

    choice = response.choices[0]
    text = choice.message.content or ""
    usage = response.usage

    return {
        "text": text,
        "finish_reason": choice.finish_reason,
        "latency_ms": round(elapsed_ms, 1),
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def main() -> int:
    prompt = (
        "Give me 3 concise operational principles for maintaining a reliable "
        "personal knowledge and task system."
    )

    try:
        client = create_client()
        result = ask_once(client=client, prompt=prompt)
    except RuntimeError as exc:
        print(f"[Config Error] {exc}", file=sys.stderr)
        return 1
    except APIError as exc:
        print(
            f"[OpenAI API Error] status={exc.status_code} message={exc.message}",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:
        print(f"[Unexpected Error] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print("--- Assistant Response ---")
    print(result["text"])
    print("\n--- Call Telemetry ---")
    print(
        f"Finish: {result['finish_reason']} | "
        f"Latency: {result['latency_ms']} ms | "
        f"Tokens (in/out/total): "
        f"{result['input_tokens']}/{result['output_tokens']}/{result['total_tokens']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
