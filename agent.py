"""The model call and the tool loop, written by hand.

The `openai` package is used only to send the HTTP request. It works with
OpenAI, Ollama (http://localhost:11434/v1), Groq, OpenRouter and any other
OpenAI-compatible server, chosen by the BASE_URL in .env.
"""

from tools import TOOL_SCHEMAS, run_tool

MAX_TOOL_ROUNDS = 5  # stops a model that keeps calling tools forever


def _assistant_message_to_dict(msg) -> dict:
    """Turn the library's response object into a plain dict for our history."""
    out = {"role": "assistant", "content": msg.content or ""}
    if msg.tool_calls:
        out["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                },
            }
            for call in msg.tool_calls
        ]
    return out


def run_agent(client, model: str, messages: list, temperature: float,
              max_tokens: int) -> str:
    """Answer the latest user message, calling tools as needed.

    `messages` is the whole conversation (system, user, assistant, tool).
    It is sent in full on every request. New assistant and tool messages are
    appended to it in place, so the caller's history stays complete.
    Returns the final assistant text.
    """
    for _ in range(MAX_TOOL_ROUNDS):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOL_SCHEMAS,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        msg = response.choices[0].message
        messages.append(_assistant_message_to_dict(msg))

        # No tool requested: this is the final answer.
        if not msg.tool_calls:
            return msg.content or ""

        # Run every requested tool and give each result back to the model.
        for call in msg.tool_calls:
            result = run_tool(call.function.name, call.function.arguments)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "name": call.function.name,
                "content": result,
            })
        # Loop: the model now sees the tool results and continues.

    # Too many rounds: ask once more with tools turned off to force an answer.
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    text = response.choices[0].message.content or ""
    messages.append({"role": "assistant", "content": text})
    return text
