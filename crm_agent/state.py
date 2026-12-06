from typing import Annotated, Literal, TypedDict

from langgraph.graph.message import add_messages

Route = Literal["planner", "retrieval", "action", "respond"]


class ToolCall(TypedDict):
    id: str
    name: str
    args: dict


class PolicyDecision(TypedDict):
    allowed: bool
    reason: str
    needs_confirmation: bool


class AgentState(TypedDict, total=False):
    session_id: str
    messages: Annotated[list, add_messages]
    route: Route
    plan: list[str]
    verified_customer_id: str | None
    pending_call: ToolCall | None
    awaiting_confirmation: bool
    user_confirmed: bool
    last_decision: PolicyDecision | None
    steps: int
    reflections: int
