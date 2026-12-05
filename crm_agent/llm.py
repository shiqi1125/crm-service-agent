import json

from openai import OpenAI

from .config import settings

_client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)


def chat(messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0):
    kwargs = {"model": settings.llm_model, "messages": messages, "temperature": temperature}
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    return _client.chat.completions.create(**kwargs).choices[0].message


def chat_json(messages: list[dict], schema_hint: str) -> dict:
    """Ask for a JSON object and parse it, retrying once if the output is malformed."""
    prompt = messages + [{"role": "system", "content": f"Reply with JSON only: {schema_hint}"}]
    for _ in range(2):
        msg = _client.chat.completions.create(
            model=settings.llm_model,
            messages=prompt,
            temperature=0.0,
            response_format={"type": "json_object"},
        ).choices[0].message
        try:
            return json.loads(msg.content)
        except (TypeError, json.JSONDecodeError):
            prompt = prompt + [{"role": "system", "content": "That was not valid JSON. Try again."}]
    raise ValueError("model did not return valid JSON")
