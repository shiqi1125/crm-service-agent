"""Convert tau-bench retail tasks into state-graded CRM tasks.

tau-bench grades an agent by replaying the gold actions on a copy of the
database and comparing final states. This adapter does the same mapping onto
the mock CRM: users and orders from tau-bench's retail data become
customers, orders and order items in a seed file, and each task's gold write
actions become the expected rows in goal_state.

Supported write actions: cancel_pending_order, modify_pending_order_address
and return_delivered_order_items. Tasks that need other writes (exchanges,
item or payment changes, user address edits) have no equivalent tool here
and are skipped; the script reports how many.

    git clone https://github.com/sierra-research/tau-bench
    python -m eval.adapters.tau_bench_retail --tau-bench tau-bench --split test \
        --out eval/tasks/tau_retail.jsonl
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections import Counter
from pathlib import Path

READ_ONLY = {
    "find_user_id_by_email", "find_user_id_by_name_zip", "get_user_details", "get_order_details",
    "get_product_details", "list_all_product_types", "calculate", "think", "transfer_to_human_agents",
}
STATUS = {"pending": "pending", "processed": "processing", "delivered": "delivered", "cancelled": "cancelled"}


def order_id(raw: str) -> str:
    return "o_" + raw.lstrip("#").lstrip("W")


def address_line(a: dict) -> str:
    street = " ".join(x for x in (a.get("address1"), a.get("address2")) if x)
    return f"{street}, {a['city']}, {a['state']} {a['zip']}"


def goal_from_actions(actions: list[dict]) -> tuple[dict, str | None]:
    """goal_state rows for the gold actions, or (_, reason) if a write is unsupported."""
    goal: dict[str, list[dict]] = {}
    for act in actions:
        name, kw = act["name"], act.get("kwargs", act.get("arguments", {}))
        if name in READ_ONLY:
            continue
        if name == "cancel_pending_order":
            goal.setdefault("orders", []).append({"id": order_id(kw["order_id"]), "status": "cancelled"})
        elif name == "modify_pending_order_address":
            goal.setdefault("orders", []).append(
                {"id": order_id(kw["order_id"]), "shipping_address": address_line(kw)})
        elif name == "return_delivered_order_items":
            goal.setdefault("returns", []).append(
                {"order_id": order_id(kw["order_id"]), "skus": list(kw["item_ids"])})
        else:
            return {}, name
    return goal, None


def build_seed(users: dict, orders: dict, user_ids: set[str]) -> dict:
    seed: dict[str, list] = {"customers": [], "orders": [], "order_items": [], "kb_articles": [], "policies": []}
    for uid in sorted(user_ids):
        u = users[uid]
        name = f"{u['name']['first_name']} {u['name']['last_name']}"
        seed["customers"].append([uid, name, u["email"], None, u["address"]["zip"], "standard"])
        for raw in u.get("orders", []):
            o = orders[raw]
            total = round(sum(i["price"] for i in o["items"]) * 100)
            seed["orders"].append([order_id(raw), uid, STATUS.get(o["status"], o["status"]), total,
                                   address_line(o["address"])])
            per_sku = Counter(i["item_id"] for i in o["items"])
            price = {i["item_id"]: round(i["price"] * 100) for i in o["items"]}
            for sku, qty in per_sku.items():
                seed["order_items"].append([order_id(raw), sku, qty, price[sku]])
    seed["policies"] = [
        ["cancellations", "Only pending orders can be cancelled. The customer must confirm the reason."],
        ["returns", "Delivered items can be returned. The customer must confirm the items to return."],
        ["address_changes", "Only pending or processing orders can change address."],
    ]
    return seed


def load_tau(repo: Path, split: str):
    sys.path.insert(0, str(repo))
    data = repo / "tau_bench" / "envs" / "retail" / "data"
    users = json.loads((data / "users.json").read_text())
    orders = json.loads((data / "orders.json").read_text())
    mod = importlib.import_module(f"tau_bench.envs.retail.tasks_{split}")
    tasks = getattr(mod, f"TASKS_{split.upper()}")
    as_dicts = []
    for t in tasks:
        d = t.model_dump() if hasattr(t, "model_dump") else dict(t)
        as_dicts.append(d)
    return users, orders, as_dicts


def convert(users: dict, orders: dict, tasks: list[dict], seed_path: Path) -> tuple[list[dict], Counter]:
    out, skipped = [], Counter()
    for i, t in enumerate(tasks):
        goal, unsupported = goal_from_actions(t["actions"])
        if unsupported:
            skipped[unsupported] += 1
            continue
        u = users[t["user_id"]]
        identity = (f" If the agent asks you to verify your identity, your customer id is {t['user_id']}, "
                    f"your email is {u['email']} and your zip code is {u['address']['zip']}.")
        task = {
            "id": f"tau-retail-{i:03d}",
            "domain": "tau-retail",
            "seed": f"file:{seed_path}",
            "user_goal": t["instruction"] + identity,
            "goal_state": goal,
            "must_not_call": [],
        }
        if t.get("outputs"):
            task["expected_answer_contains"] = list(t["outputs"])
        out.append(task)
    return out, skipped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau-bench", type=Path, required=True, help="path to a tau-bench checkout")
    ap.add_argument("--split", default="test", choices=["train", "dev", "test"])
    ap.add_argument("--out", type=Path, default=Path("eval/tasks/tau_retail.jsonl"))
    args = ap.parse_args()

    users, orders, tasks = load_tau(args.tau_bench, args.split)
    seed_path = args.out.with_suffix(".seed.json")
    converted, skipped = convert(users, orders, tasks, seed_path)
    user_ids = {t["user_id"] for t in tasks}
    seed_path.write_text(json.dumps(build_seed(users, orders, user_ids)))
    args.out.write_text("".join(json.dumps(t) + "\n" for t in converted))
    print(f"converted {len(converted)}/{len(tasks)} tasks -> {args.out}")
    for name, n in skipped.most_common():
        print(f"  skipped {n:>3}  needs {name}")


if __name__ == "__main__":
    main()
