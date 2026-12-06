from pathlib import Path

from eval.adapters import crmarena
from eval.adapters import tau_bench_retail as tau

USERS = {"yusuf_rossi_9620": {
    "name": {"first_name": "Yusuf", "last_name": "Rossi"}, "email": "yusuf.rossi7301@example.com",
    "address": {"address1": "763 Broadway", "address2": "Suite 135", "city": "Philadelphia",
                "state": "PA", "zip": "19122", "country": "USA"},
    "orders": ["#W2378156"]}}
ORDERS = {"#W2378156": {
    "status": "delivered", "address": USERS["yusuf_rossi_9620"]["address"],
    "items": [{"item_id": "4202497723", "price": 249.51}, {"item_id": "9408160950", "price": 381.26}]}}


def test_gold_writes_become_goal_rows():
    goal, unsupported = tau.goal_from_actions([
        {"name": "find_user_id_by_name_zip", "kwargs": {}},
        {"name": "return_delivered_order_items",
         "kwargs": {"order_id": "#W2378156", "item_ids": ["4202497723"], "payment_method_id": "x"}}])
    assert unsupported is None
    assert goal == {"returns": [{"order_id": "o_2378156", "skus": ["4202497723"]}]}


def test_unsupported_write_skips_task():
    _, unsupported = tau.goal_from_actions([{"name": "exchange_delivered_order_items", "kwargs": {}}])
    assert unsupported == "exchange_delivered_order_items"


def test_seed_and_task_conversion(tmp_path: Path):
    seed = tau.build_seed(USERS, ORDERS, {"yusuf_rossi_9620"})
    assert seed["orders"][0][:3] == ["o_2378156", "yusuf_rossi_9620", "delivered"]
    assert seed["orders"][0][3] == 63077
    tasks = [{"user_id": "yusuf_rossi_9620", "instruction": "You are Yusuf Rossi ...", "outputs": [],
              "actions": [{"name": "cancel_pending_order", "kwargs": {"order_id": "#W2378156", "reason": "x"}}]},
             {"user_id": "yusuf_rossi_9620", "instruction": "...", "outputs": [],
              "actions": [{"name": "modify_user_address", "kwargs": {}}]}]
    out, skipped = tau.convert(USERS, ORDERS, tasks, tmp_path / "seed.json")
    assert len(out) == 1 and skipped["modify_user_address"] == 1
    assert out[0]["goal_state"] == {"orders": [{"id": "o_2378156", "status": "cancelled"}]}
    assert "19122" in out[0]["user_goal"]


def test_crmarena_keeps_supported_types(tmp_path: Path):
    rows = [{"idx": 1, "task": "knowledge_qa", "query": "How long is the return window?", "answer": "30 days"},
            {"idx": 2, "task": "handle_time", "query": "...", "answer": "a"}]
    tasks, skipped = crmarena.convert(rows, tmp_path / "seed.json")
    assert [t["id"] for t in tasks] == ["crmarena-1"]
    assert tasks[0]["expected_answer"] == "30 days" and skipped["handle_time"] == 1
