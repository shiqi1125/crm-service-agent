import pytest

from crm_agent import policy

ORDERS = {
    "o_1": {"id": "o_1", "customer_id": "c_1", "status": "delivered", "total_cents": 5000},
    "o_2": {"id": "o_2", "customer_id": "c_2", "status": "pending", "total_cents": 9000},
}


def lookup(name, args):
    assert name == "get_order"
    return {"result": ORDERS.get(args["order_id"])}


def call(name, **args):
    return {"id": "t1", "name": name, "args": args}


def test_blocks_account_access_before_verification():
    d = policy.check(call("list_orders", customer_id="c_1"), {}, lookup)
    assert not d["allowed"]


def test_blocks_other_customers_order():
    state = {"verified_customer_id": "c_1"}
    d = policy.check(call("cancel_order", order_id="o_2", reason="x"), state, lookup)
    assert not d["allowed"]


@pytest.mark.parametrize("amount", [0, -100, 6000])
def test_rejects_bad_refund_amounts(amount):
    state = {"verified_customer_id": "c_1"}
    d = policy.check(call("issue_refund", order_id="o_1", amount_cents=amount, reason="broken"), state, lookup)
    assert not d["allowed"]


def test_refund_requires_confirmation_then_runs():
    state = {"verified_customer_id": "c_1"}
    c = call("issue_refund", order_id="o_1", amount_cents=1250, reason="broken")
    first = policy.check(c, state, lookup)
    assert first["allowed"] and first["needs_confirmation"]
    second = policy.check(c, {**state, "user_confirmed": True}, lookup)
    assert second["allowed"] and not second["needs_confirmation"]


def test_cannot_cancel_shipped_order():
    state = {"verified_customer_id": "c_1"}
    d = policy.check(call("cancel_order", order_id="o_1", reason="changed mind"), state, lookup)
    assert not d["allowed"]
