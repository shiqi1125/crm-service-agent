"""Deterministic checks that sit between the model and every write tool.

The model proposes a tool call; these rules decide whether it runs, needs the user to
confirm first, or is blocked. Nothing here calls the model.
"""
from .config import settings
from .state import AgentState, PolicyDecision, ToolCall
from .tools import READ_ONLY

NEEDS_VERIFIED_CUSTOMER = {
    "get_account", "list_orders", "update_order_address", "cancel_order", "create_return",
    "issue_refund", "list_cases", "create_case",
}

ALLOWED_ESCALATION_QUEUES = {"tier2", "billing", "fraud"}


def _allow(reason: str = "ok") -> PolicyDecision:
    return {"allowed": True, "reason": reason, "needs_confirmation": False}


def _confirm(reason: str) -> PolicyDecision:
    return {"allowed": True, "reason": reason, "needs_confirmation": True}


def _block(reason: str) -> PolicyDecision:
    return {"allowed": False, "reason": reason, "needs_confirmation": False}


def check(call: ToolCall, state: AgentState, lookup) -> PolicyDecision:
    """lookup(name, args) runs a read-only tool, used to load facts the rules depend on."""
    name, args = call["name"], call["args"]
    verified = state.get("verified_customer_id")

    if name in NEEDS_VERIFIED_CUSTOMER:
        if not verified:
            return _block("identity must be verified before accessing account data")
        if "customer_id" in args and args["customer_id"] != verified:
            return _block("tool call targets a different customer than the verified one")

    if name in ("get_order", "update_order_address", "cancel_order", "create_return", "issue_refund"):
        order = lookup("get_order", {"order_id": args.get("order_id", "")}).get("result")
        if not order:
            return _block("order not found")
        if verified and order["customer_id"] != verified:
            return _block("order belongs to another customer")

        if name == "issue_refund":
            amount = int(args.get("amount_cents", 0))
            if amount <= 0:
                return _block("refund amount must be positive")
            if amount > order["total_cents"]:
                return _block("refund larger than order total")
            if amount > settings.refund_auto_approve_cents:
                return _block("refund above the auto-approve limit, escalate to billing instead")
            if not args.get("reason"):
                return _block("refund needs a reason")

        if name == "cancel_order" and order["status"] != "pending":
            return _block(f"order is {order['status']}, only pending orders can be cancelled")

        if name == "update_order_address" and order["status"] not in ("pending", "processing"):
            return _block("order already shipped")

    if name == "escalate_case" and args.get("queue") not in ALLOWED_ESCALATION_QUEUES:
        return _block("unknown escalation queue")

    if name in READ_ONLY:
        return _allow()

    if not state.get("user_confirmed"):
        return _confirm(f"{name} changes customer data and needs explicit confirmation")
    return _allow("confirmed by user")


def describe(call: ToolCall) -> str:
    """Plain-language summary shown to the user before a write is confirmed."""
    a = call["args"]
    match call["name"]:
        case "issue_refund":
            return f"refund ${a['amount_cents'] / 100:.2f} on order {a['order_id']}"
        case "cancel_order":
            return f"cancel order {a['order_id']}"
        case "update_order_address":
            return f"change the shipping address of order {a['order_id']} to {a['address']}"
        case "create_return":
            return f"start a return for {', '.join(a['skus'])} on order {a['order_id']}"
        case "escalate_case":
            return f"send case {a['case_id']} to the {a['queue']} team"
        case _:
            return f"run {call['name']}"
