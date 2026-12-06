"""Self-reflection on failed tool calls.

When a tool call comes back with an error (wrong id format, missing
argument, an order in the wrong state), the agent gets a short reflection
step before replying: the model sees the call it made, the error and the
tool's schema, diagnoses what went wrong, and either proposes corrected
arguments or decides the problem needs the customer (for example an order
that cannot be cancelled any more).

Reflection only applies to tool errors. Calls blocked by the policy layer
are never retried, so reflection cannot be used to talk the agent around a
policy.
"""

from __future__ import annotations

import json

from . import llm
from .tracing import span

REFLECT = """A tool call you made failed. Work out why before answering the customer.

Call: {name}({args})
Error: {error}
Tool schema: {schema}

Decide one of:
- "retry": the arguments were wrong (bad id format, wrong field, missing value that is
  already known from the conversation). Give the corrected arguments.
- "ask_user": information is missing that only the customer can give.
- "give_up": the request cannot be done (wrong order state, not allowed); explain it.
Never retry with made-up ids or values that do not appear in the conversation or in
tool results.
Return {{"diagnosis": "...", "decision": "retry|ask_user|give_up", "args": {{...}}}}."""

RETRYABLE_HINTS = ("not found", "invalid", "missing", "required", "expected", "format", "unknown")


def is_retryable(error: str) -> bool:
    """Errors about arguments can be fixed by the agent; state errors cannot."""
    e = error.lower()
    return any(h in e for h in RETRYABLE_HINTS) and "cannot" not in e and "only" not in e


def validate_args(args: object, schema: dict) -> dict | None:
    """Corrected args must be an object with every required parameter and no unknown keys."""
    if not isinstance(args, dict):
        return None
    params = schema.get("properties", {})
    if any(k not in params for k in args):
        return None
    if any(r not in args for r in schema.get("required", []) if r not in ("session_id", "confirmed")):
        return None
    return args


def reflect(call: dict, error: str, schema: dict, history: list[dict]) -> dict:
    """Returns {"decision", "diagnosis", "args"}; args is validated or None."""
    with span("reflect", tool=call["name"]):
        visible = {k: v for k, v in call["args"].items() if k not in ("session_id", "confirmed")}
        prompt = REFLECT.format(name=call["name"], args=json.dumps(visible), error=error[:500],
                                schema=json.dumps(schema))
        try:
            out = llm.chat_json(history[-8:] + [{"role": "system", "content": prompt}],
                                '{"diagnosis": "...", "decision": "retry|ask_user|give_up", "args": {}}')
        except ValueError:
            return {"decision": "give_up", "diagnosis": "reflection failed", "args": None}
        decision = out.get("decision", "give_up")
        args = validate_args(out.get("args"), schema) if decision == "retry" else None
        if decision == "retry" and args is None:
            decision = "give_up"
        if decision == "retry" and args == visible:
            decision = "give_up"   # same call again would fail the same way
        return {"decision": decision, "diagnosis": str(out.get("diagnosis", ""))[:300], "args": args}
