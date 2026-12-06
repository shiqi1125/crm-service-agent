"""Rewritten tool descriptions.

The MCP server's docstrings are short. Most early evaluation failures came
from the model misreading them: refund amounts in dollars instead of cents,
order ids without the "o_" prefix, skipping identity verification before a
lookup, or passing a whole sentence as the address. The rewrites below spell
out units, id formats, preconditions and when not to use a tool.

Selected with TOOL_SCHEMA_VARIANT=rewritten (the default); "original" keeps
the server's text so both can be compared in the evaluation harness.
"""

from __future__ import annotations

import copy

REWRITES: dict[str, dict] = {
    "verify_identity": {
        "description": "Check that the person in the chat owns the customer record. Call this before reading or "
                       "changing any account data. Needs all three values exactly as the customer gives them.",
        "params": {"customer_id": "Customer id, format c_1234. Look it up with search_customers by email first "
                                  "if the customer does not know it.",
                   "zip_code": "5-digit ZIP code on file."},
    },
    "search_customers": {
        "description": "Find a customer id from an email address or phone number. Returns a list; ask the "
                       "customer to confirm if more than one record comes back.",
    },
    "get_order": {
        "description": "Get one order with its items, status and shipping address. Requires a verified customer.",
        "params": {"order_id": "Order id, format o_1234. If the customer says '#W1234' or '#1234', use o_1234."},
    },
    "list_orders": {
        "description": "List a verified customer's orders, optionally filtered by status "
                       "(pending, processing, shipped, delivered, cancelled).",
    },
    "update_order_address": {
        "description": "Change the shipping address of a pending or processing order. Fails for shipped or "
                       "delivered orders; tell the customer instead of retrying.",
        "params": {"address": "Full single-line address: street, city, state ZIP. Example: "
                              "'44 W 22nd St, New York, NY 10010'."},
    },
    "cancel_order": {
        "description": "Cancel an order whose status is pending. Shipped orders cannot be cancelled; offer a "
                       "return after delivery instead.",
        "params": {"reason": "Short reason in the customer's words, e.g. 'ordered by mistake'."},
    },
    "create_return": {
        "description": "Open a return for items of a delivered order. Use the item SKUs from get_order.",
        "params": {"skus": "List of SKUs to return, e.g. ['MUG-CER-12']. Only items in that order."},
    },
    "issue_refund": {
        "description": "Refund part or all of an order. Total refunds can never exceed the order total. "
                       "Refunds above the auto-approve limit go to billing review instead.",
        "params": {"amount_cents": "Amount in CENTS as an integer. $12.50 is 1250.",
                   "reason": "Why the refund is given, e.g. 'item arrived damaged'."},
    },
    "create_case": {
        "description": "Open a support case when the issue cannot be solved in this chat.",
    },
    "escalate_case": {
        "description": "Move a case to another queue: billing, tier2 or fraud.",
    },
    "search_kb": {
        "description": "Search help articles for policy and how-to questions. Does not need verification.",
    },
    "get_policy": {
        "description": "Get the full text of a named policy, e.g. 'refunds' or 'address_changes'.",
    },
}


def apply(specs: list[dict], variant: str = "rewritten") -> list[dict]:
    if variant == "original":
        return specs
    out = copy.deepcopy(specs)
    for spec in out:
        fn = spec["function"]
        rw = REWRITES.get(fn["name"])
        if not rw:
            continue
        fn["description"] = rw.get("description", fn["description"])
        props = fn.get("parameters", {}).get("properties", {})
        for name, text in rw.get("params", {}).items():
            if name in props:
                props[name]["description"] = text
    return out
