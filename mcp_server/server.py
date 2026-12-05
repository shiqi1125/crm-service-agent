"""MCP server exposing the mock CRM as tools.

Read tools return plain rows. Write tools take a session_id so every change lands in
audit_log, and they refuse to run unless the caller passes confirmed=True. The agent's
policy layer decides when a write is allowed to carry that flag.
"""
import uuid

from mcp.server.fastmcp import FastMCP

from . import db

mcp = FastMCP("crm")

WRITE_TOOLS = {
    "update_order_address",
    "cancel_order",
    "create_return",
    "issue_refund",
    "create_case",
    "update_case_status",
    "add_case_comment",
    "escalate_case",
}


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _require_confirmed(confirmed: bool) -> None:
    if not confirmed:
        raise ValueError("write tools require confirmed=True after user confirmation")


# ---------- customers and identity ----------

@mcp.tool()
def get_customer(customer_id: str) -> dict | None:
    """Look up a customer by id."""
    return db.fetch_one("SELECT * FROM customers WHERE id = %s", (customer_id,))


@mcp.tool()
def search_customers(email: str | None = None, phone: str | None = None) -> list[dict]:
    """Find customers by email or phone number."""
    if email:
        return db.fetch_all("SELECT * FROM customers WHERE lower(email) = lower(%s)", (email,))
    if phone:
        return db.fetch_all("SELECT * FROM customers WHERE phone = %s", (phone,))
    return []


@mcp.tool()
def verify_identity(customer_id: str, email: str, zip_code: str) -> dict:
    """Check that the email and zip code match the customer on file."""
    row = db.fetch_one(
        "SELECT email, zip_code FROM customers WHERE id = %s", (customer_id,)
    )
    ok = bool(row) and row["email"].lower() == email.lower() and row["zip_code"] == zip_code
    return {"customer_id": customer_id, "verified": ok}


@mcp.tool()
def get_account(customer_id: str) -> list[dict]:
    """List accounts that belong to a customer."""
    return db.fetch_all("SELECT * FROM accounts WHERE customer_id = %s", (customer_id,))


# ---------- orders ----------

@mcp.tool()
def get_order(order_id: str) -> dict | None:
    """Get an order with its line items."""
    order = db.fetch_one("SELECT * FROM orders WHERE id = %s", (order_id,))
    if order:
        order["items"] = db.fetch_all(
            "SELECT sku, quantity, price_cents FROM order_items WHERE order_id = %s",
            (order_id,),
        )
    return order


@mcp.tool()
def list_orders(customer_id: str, status: str | None = None) -> list[dict]:
    """List a customer's orders, newest first, optionally filtered by status."""
    if status:
        return db.fetch_all(
            "SELECT * FROM orders WHERE customer_id = %s AND status = %s ORDER BY created_at DESC",
            (customer_id, status),
        )
    return db.fetch_all(
        "SELECT * FROM orders WHERE customer_id = %s ORDER BY created_at DESC", (customer_id,)
    )


@mcp.tool()
def update_order_address(
    order_id: str, address: str, session_id: str, confirmed: bool = False
) -> dict:
    """Change the shipping address of an order that has not shipped yet."""
    _require_confirmed(confirmed)
    with db.tx() as conn:
        row = conn.execute("SELECT status FROM orders WHERE id = %s FOR UPDATE", (order_id,)).fetchone()
        if not row:
            raise ValueError(f"order {order_id} not found")
        if row["status"] not in ("pending", "processing"):
            raise ValueError(f"order {order_id} is {row['status']} and cannot be changed")
        conn.execute("UPDATE orders SET shipping_address = %s WHERE id = %s", (address, order_id))
        db.audit(conn, "update_order_address", {"order_id": order_id, "address": address}, session_id)
    return {"order_id": order_id, "shipping_address": address}


@mcp.tool()
def cancel_order(order_id: str, reason: str, session_id: str, confirmed: bool = False) -> dict:
    """Cancel a pending order."""
    _require_confirmed(confirmed)
    with db.tx() as conn:
        row = conn.execute("SELECT status FROM orders WHERE id = %s FOR UPDATE", (order_id,)).fetchone()
        if not row or row["status"] != "pending":
            raise ValueError("only pending orders can be cancelled")
        conn.execute("UPDATE orders SET status = 'cancelled' WHERE id = %s", (order_id,))
        db.audit(conn, "cancel_order", {"order_id": order_id, "reason": reason}, session_id)
    return {"order_id": order_id, "status": "cancelled"}


@mcp.tool()
def create_return(order_id: str, skus: list[str], session_id: str, confirmed: bool = False) -> dict:
    """Open a return for delivered items."""
    _require_confirmed(confirmed)
    return_id = _new_id("ret")
    with db.tx() as conn:
        row = conn.execute("SELECT status FROM orders WHERE id = %s", (order_id,)).fetchone()
        if not row or row["status"] != "delivered":
            raise ValueError("returns are only allowed for delivered orders")
        conn.execute(
            "INSERT INTO returns (id, order_id, skus) VALUES (%s, %s, %s)",
            (return_id, order_id, skus),
        )
        db.audit(conn, "create_return", {"order_id": order_id, "skus": skus}, session_id)
    return {"return_id": return_id, "status": "requested"}


@mcp.tool()
def issue_refund(
    order_id: str, amount_cents: int, reason: str, session_id: str, confirmed: bool = False
) -> dict:
    """Refund part or all of an order. The total refunded can never exceed the order total."""
    _require_confirmed(confirmed)
    refund_id = _new_id("rf")
    with db.tx() as conn:
        order = conn.execute(
            "SELECT total_cents FROM orders WHERE id = %s FOR UPDATE", (order_id,)
        ).fetchone()
        if not order:
            raise ValueError(f"order {order_id} not found")
        already = conn.execute(
            "SELECT coalesce(sum(amount_cents), 0) AS s FROM refunds WHERE order_id = %s",
            (order_id,),
        ).fetchone()["s"]
        if amount_cents <= 0 or already + amount_cents > order["total_cents"]:
            raise ValueError("refund amount exceeds what is left on the order")
        conn.execute(
            "INSERT INTO refunds (id, order_id, amount_cents, reason) VALUES (%s, %s, %s, %s)",
            (refund_id, order_id, amount_cents, reason),
        )
        db.audit(conn, "issue_refund", {"order_id": order_id, "amount_cents": amount_cents}, session_id)
    return {"refund_id": refund_id, "amount_cents": amount_cents}


# ---------- cases ----------

@mcp.tool()
def get_case(case_id: str) -> dict | None:
    """Get a support case and its comments."""
    case = db.fetch_one("SELECT * FROM cases WHERE id = %s", (case_id,))
    if case:
        case["comments"] = db.fetch_all(
            "SELECT author, body, created_at FROM case_comments WHERE case_id = %s ORDER BY id",
            (case_id,),
        )
    return case


@mcp.tool()
def list_cases(customer_id: str, status: str | None = None) -> list[dict]:
    """List a customer's support cases."""
    sql = "SELECT * FROM cases WHERE customer_id = %s"
    params: tuple = (customer_id,)
    if status:
        sql += " AND status = %s"
        params += (status,)
    return db.fetch_all(sql + " ORDER BY created_at DESC", params)


@mcp.tool()
def create_case(
    customer_id: str, subject: str, priority: str, session_id: str, confirmed: bool = False
) -> dict:
    """Open a new support case."""
    _require_confirmed(confirmed)
    case_id = _new_id("case")
    with db.tx() as conn:
        conn.execute(
            "INSERT INTO cases (id, customer_id, subject, priority) VALUES (%s, %s, %s, %s)",
            (case_id, customer_id, subject, priority),
        )
        db.audit(conn, "create_case", {"customer_id": customer_id, "subject": subject}, session_id)
    return {"case_id": case_id, "status": "open"}


@mcp.tool()
def update_case_status(case_id: str, status: str, session_id: str, confirmed: bool = False) -> dict:
    """Move a case to open, pending, or closed."""
    _require_confirmed(confirmed)
    if status not in ("open", "pending", "closed"):
        raise ValueError("status must be open, pending, or closed")
    with db.tx() as conn:
        conn.execute("UPDATE cases SET status = %s WHERE id = %s", (status, case_id))
        db.audit(conn, "update_case_status", {"case_id": case_id, "status": status}, session_id)
    return {"case_id": case_id, "status": status}


@mcp.tool()
def add_case_comment(case_id: str, body: str, session_id: str, confirmed: bool = False) -> dict:
    """Add an agent comment to a case."""
    _require_confirmed(confirmed)
    with db.tx() as conn:
        conn.execute(
            "INSERT INTO case_comments (case_id, author, body) VALUES (%s, 'agent', %s)",
            (case_id, body),
        )
        db.audit(conn, "add_case_comment", {"case_id": case_id}, session_id)
    return {"case_id": case_id, "added": True}


@mcp.tool()
def escalate_case(case_id: str, queue: str, session_id: str, confirmed: bool = False) -> dict:
    """Hand a case to a human queue such as tier2 or billing."""
    _require_confirmed(confirmed)
    with db.tx() as conn:
        conn.execute(
            "UPDATE cases SET owner_queue = %s, priority = 'high' WHERE id = %s", (queue, case_id)
        )
        db.audit(conn, "escalate_case", {"case_id": case_id, "queue": queue}, session_id)
    return {"case_id": case_id, "owner_queue": queue}


# ---------- knowledge ----------

@mcp.tool()
def search_kb(query: str, limit: int = 5) -> list[dict]:
    """Full-text search over help-center articles."""
    return db.fetch_all(
        """
        SELECT id, title, left(body, 600) AS snippet,
               ts_rank(to_tsvector('english', title || ' ' || body),
                       plainto_tsquery('english', %s)) AS score
        FROM kb_articles
        WHERE to_tsvector('english', title || ' ' || body) @@ plainto_tsquery('english', %s)
        ORDER BY score DESC
        LIMIT %s
        """,
        (query, query, limit),
    )


@mcp.tool()
def get_policy(name: str) -> dict | None:
    """Read a named business policy, for example refunds or address_changes."""
    return db.fetch_one("SELECT * FROM policies WHERE name = %s", (name,))


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
