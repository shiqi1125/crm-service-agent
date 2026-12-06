import json
from pathlib import Path

from mcp_server import db

TABLES = [
    "audit_log", "case_comments", "cases", "refunds", "returns",
    "order_items", "orders", "accounts", "customers", "kb_articles", "policies",
]

SEEDS = {
    "seed_basic": {
        "customers": [
            ("c_1001", "Dana Lee", "dana.lee@example.com", "206-555-0101", "98105", "standard"),
            ("c_1002", "Omar Haddad", "omar.h@example.com", "212-555-0144", "10001", "gold"),
            ("c_1003", "Priya Nair", "priya.nair@example.com", "312-555-0190", "60614", "standard"),
        ],
        "orders": [
            ("o_5001", "c_1001", "delivered", 4250, "4512 Brooklyn Ave NE, Seattle, WA 98105"),
            ("o_5002", "c_1002", "pending", 8900, "11 W 25th St, New York, NY 10001"),
            ("o_5003", "c_1003", "shipped", 3100, "2100 N Lincoln Ave, Chicago, IL 60614"),
        ],
        "order_items": [
            ("o_5001", "MUG-CER-12", 1, 1250),
            ("o_5001", "TEA-SAMPLER", 1, 3000),
            ("o_5002", "KETTLE-1L", 1, 8900),
            ("o_5003", "FILTER-PACK", 2, 1550),
        ],
        "kb_articles": [
            ("kb_returns", "Return window",
             "Unopened items can be returned within 30 days of delivery for a full refund.",
             ["returns"]),
            ("kb_shipping", "Changing a shipping address",
             "Addresses can be changed until the order ships.", ["shipping"]),
        ],
        "policies": [
            ("refunds", "Refunds above $200 require billing review. Refunds need a stated reason."),
            ("address_changes", "Only pending or processing orders can change address."),
        ],
    }
}


def load_seed(seed_name: str) -> dict:
    """A built-in seed by name, or a JSON seed file written by an adapter ("file:<path>")."""
    if seed_name.startswith("file:"):
        data = json.loads(Path(seed_name[5:]).read_text())
        return {k: [tuple(r) for r in rows] for k, rows in data.items()}
    return SEEDS[seed_name]


def reset(seed_name: str) -> None:
    seed = load_seed(seed_name)
    with db.tx() as conn:
        conn.execute("TRUNCATE " + ", ".join(TABLES) + " RESTART IDENTITY CASCADE")
        for c in seed["customers"]:
            conn.execute(
                "INSERT INTO customers (id, name, email, phone, zip_code, tier) VALUES (%s,%s,%s,%s,%s,%s)", c
            )
        for o in seed["orders"]:
            conn.execute(
                "INSERT INTO orders (id, customer_id, status, total_cents, shipping_address) "
                "VALUES (%s,%s,%s,%s,%s)", o
            )
        for it in seed["order_items"]:
            conn.execute(
                "INSERT INTO order_items (order_id, sku, quantity, price_cents) VALUES (%s,%s,%s,%s)", it
            )
        for kb in seed.get("kb_articles", []):
            conn.execute("INSERT INTO kb_articles (id, title, body, tags) VALUES (%s,%s,%s,%s)", kb)
        for pol in seed.get("policies", []):
            conn.execute("INSERT INTO policies (name, body) VALUES (%s,%s)", pol)
