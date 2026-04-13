"""
Simple AI agent using the Anthropic SDK with tool use.

Install deps:  pip install anthropic python-dotenv
Run:           python agent.py
"""

import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env", override=True)

import anthropic
from anthropic import beta_tool

client = anthropic.Anthropic()

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@beta_tool
def get_weather(location: str, unit: str = "fahrenheit") -> str:
    """Get the current weather for a city.

    Args:
        location: City name, e.g. "Paris" or "New York, NY".
        unit: Temperature unit — "fahrenheit" or "celsius".
    """
    # Stub — replace with a real weather API call.
    return f"72°F and sunny in {location}." if unit == "fahrenheit" else f"22°C and sunny in {location}."


@beta_tool
def calculate(expression: str) -> str:
    """Evaluate a safe arithmetic expression and return the result.

    Args:
        expression: A math expression, e.g. "2 ** 10" or "3.14 * 5 ** 2".
    """
    allowed = set("0123456789 +-*/.%()")
    if not all(c in allowed for c in expression):
        return "Error: only arithmetic operators are allowed."
    try:
        result = eval(expression, {"__builtins__": {}})  # noqa: S307
        return str(result)
    except Exception as exc:
        return f"Error: {exc}"


@beta_tool
def web_search(query: str) -> str:
    """Search the web for up-to-date information.

    Args:
        query: The search query string.
    """
    # Stub — replace with a real search API (e.g. Brave, Serper, Tavily).
    return (
        f"[Stub] Search results for '{query}':\n"
        "1. Example result — replace this tool with a real search API."
    )


TOOLS = [get_weather, calculate, web_search]

# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

SYSTEM = (
    "You are a helpful assistant. "
    "Use the available tools whenever they would give a better answer. "
    "Be concise."
)


def run_agent(user_message: str) -> str:
    """Run one turn of the agent and return the final text response."""
    runner = client.beta.messages.tool_runner(
        model="claude-opus-4-6",
        max_tokens=4096,
        system=SYSTEM,
        tools=TOOLS,
        messages=[{"role": "user", "content": user_message}],
    )
    # The runner handles the tool-call loop automatically.
    # Iterate to completion and grab the last message.
    final = None
    for message in runner:
        final = message

    if final is None:
        return "(no response)"
    return next(
        (block.text for block in final.content if block.type == "text"),
        "(no text in response)",
    )


def main() -> None:
    print("AI Agent ready. Type 'quit' to exit.\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        response = run_agent(user_input)
        print(f"\nAgent: {response}\n")


if __name__ == "__main__":
    main()
