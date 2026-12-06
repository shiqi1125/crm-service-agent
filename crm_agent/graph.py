import json
import re

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from . import llm, policy, prompts, reflection
from .config import settings
from .state import AgentState
from .tools import READ_ONLY, MCPTools
from .tracing import span

YES = re.compile(r"^\s*(yes|y|yep|sure|confirm|go ahead|ok(ay)?)\b", re.IGNORECASE)
NO = re.compile(r"^\s*(no|n|nope|cancel|stop|don'?t)\b", re.IGNORECASE)


def _to_openai(messages) -> list[dict]:
    out = []
    for m in messages:
        if isinstance(m, HumanMessage):
            out.append({"role": "user", "content": m.content})
        elif isinstance(m, AIMessage):
            msg = {"role": "assistant", "content": m.content or ""}
            if m.tool_calls:
                msg["tool_calls"] = [
                    {"id": tc["id"], "type": "function",
                     "function": {"name": tc["name"], "arguments": json.dumps(tc["args"])}}
                    for tc in m.tool_calls
                ]
            out.append(msg)
        elif isinstance(m, ToolMessage):
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
    return out


def build_graph(tools: MCPTools):
    def lookup(name, args):
        return tools.call(name, args)

    def route(state: AgentState) -> AgentState:
        with span("route"):
            last = state["messages"][-1]
            if state.get("awaiting_confirmation") and isinstance(last, HumanMessage):
                if YES.match(last.content):
                    return {"route": "action", "user_confirmed": True, "awaiting_confirmation": False}
                if NO.match(last.content):
                    return {"route": "respond", "pending_call": None, "awaiting_confirmation": False}
            if state.get("steps", 0) >= settings.max_steps:
                return {"route": "respond"}
            decision = llm.chat_json(
                [{"role": "system", "content": prompts.ROUTER}] + _to_openai(state["messages"][-6:]),
                '{"route": "planner|retrieval|action|respond"}',
            )
            r = decision.get("route", "respond")
            if r == "planner" and state.get("plan"):
                r = "action"
            return {"route": r}

    def planner(state: AgentState) -> AgentState:
        with span("planner"):
            out = llm.chat_json(
                [{"role": "system", "content": prompts.PLANNER}] + _to_openai(state["messages"]),
                '{"steps": ["..."]}',
            )
            return {"plan": out.get("steps", [])[:8], "route": "action"}

    def retrieval(state: AgentState) -> AgentState:
        with span("retrieval"):
            msgs = [{"role": "system", "content": prompts.RETRIEVAL}] + _to_openai(state["messages"])
            specs = tools.specs({"search_kb", "get_policy"})
            for _ in range(3):
                reply = llm.chat(msgs, specs)
                if not reply.tool_calls:
                    return {"messages": [AIMessage(content=reply.content)], "route": "respond"}
                msgs.append(reply.model_dump(exclude_none=True))
                for tc in reply.tool_calls:
                    res = tools.call(tc.function.name, json.loads(tc.function.arguments or "{}"))
                    msgs.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(res, default=str)})
            return {"route": "respond"}

    def action(state: AgentState) -> AgentState:
        with span("action"):
            updates: AgentState = {"steps": state.get("steps", 0) + 1}
            pending = state.get("pending_call")
            if pending is None:
                plan = "\n".join(f"- {s}" for s in state.get("plan", [])) or "- (none)"
                msgs = [{"role": "system", "content": prompts.ACTION.format(plan=plan)}]
                reply = llm.chat(msgs + _to_openai(state["messages"]), tools.specs())
                if not reply.tool_calls:
                    updates["messages"] = [AIMessage(content=reply.content or "")]
                    updates["route"] = "respond"
                    return updates
                tc = reply.tool_calls[0]
                pending = {"id": tc.id, "name": tc.function.name,
                           "args": json.loads(tc.function.arguments or "{}")}
                updates["messages"] = [AIMessage(content=reply.content or "", tool_calls=[pending])]
            if pending["name"] not in READ_ONLY:
                pending["args"]["session_id"] = state["session_id"]

            decision = policy.check(pending, state, lookup)
            updates["last_decision"] = decision
            if not decision["allowed"]:
                updates["messages"] = updates.get("messages", []) + [
                    ToolMessage(tool_call_id=pending["id"], content=json.dumps({"blocked": decision["reason"]}))
                ]
                updates.update(pending_call=None, route="respond")
                return updates
            if decision["needs_confirmation"]:
                updates.update(pending_call=pending, awaiting_confirmation=True, route="respond")
                return updates

            if pending["name"] not in READ_ONLY:
                pending["args"]["confirmed"] = True
            result = tools.call(pending["name"], pending["args"])
            if "error" in result and state.get("reflections", 0) < settings.max_reflections \
                    and reflection.is_retryable(result["error"]):
                return _reflect(state, updates, pending, result)
            if pending["name"] == "verify_identity" and result.get("result", {}).get("verified"):
                updates["verified_customer_id"] = pending["args"]["customer_id"]
            updates["messages"] = updates.get("messages", []) + [
                ToolMessage(tool_call_id=pending["id"], content=json.dumps(result, default=str))
            ]
            next_route = "action" if updates["steps"] < settings.max_steps else "respond"
            updates.update(pending_call=None, user_confirmed=False, route=next_route)
            return updates

    def _reflect(state: AgentState, updates: AgentState, failed: dict, result: dict) -> AgentState:
        """Record the error, let the model diagnose it, and retry once with fixed args."""
        updates["messages"] = updates.get("messages", []) + [
            ToolMessage(tool_call_id=failed["id"], content=json.dumps(result, default=str))
        ]
        history = _to_openai(state["messages"] + updates["messages"])
        out = reflection.reflect(failed, result["error"], tools.schema(failed["name"]), history)
        updates["reflections"] = state.get("reflections", 0) + 1
        if out["decision"] != "retry":
            updates.update(pending_call=None, route="respond")
            return updates
        retry_id = f"{failed['id']}-r{updates['reflections']}"
        retry = {"id": retry_id, "name": failed["name"], "args": out["args"]}
        updates["messages"].append(AIMessage(content=f"(reflection) {out['diagnosis']}", tool_calls=[retry]))
        # the corrected call goes through the policy check again like any other call.
        updates.update(pending_call=retry, route="action")
        return updates

    def respond(state: AgentState) -> AgentState:
        with span("respond"):
            extra = []
            if state.get("awaiting_confirmation") and state.get("pending_call"):
                extra.append({"role": "system",
                              "content": f"Pending action: {policy.describe(state['pending_call'])}."})
            reply = llm.chat([{"role": "system", "content": prompts.RESPOND}]
                             + _to_openai(state["messages"]) + extra)
            return {"messages": [AIMessage(content=reply.content)], "steps": 0, "reflections": 0}

    g = StateGraph(AgentState)
    g.add_node("route", route)
    g.add_node("planner", planner)
    g.add_node("retrieval", retrieval)
    g.add_node("action", action)
    g.add_node("respond", respond)
    g.set_entry_point("route")
    g.add_conditional_edges("route", lambda s: s["route"],
                            {"planner": "planner", "retrieval": "retrieval",
                             "action": "action", "respond": "respond"})
    g.add_edge("planner", "action")
    g.add_edge("retrieval", "respond")
    g.add_conditional_edges("action", lambda s: s["route"],
                            {"action": "action", "respond": "respond"})
    g.add_edge("respond", END)
    return g.compile(checkpointer=MemorySaver())
