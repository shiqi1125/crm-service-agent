import json
import os
from contextlib import contextmanager

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

_pool: ConnectionPool | None = None


def pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            os.environ["DATABASE_URL"],
            min_size=1,
            max_size=10,
            kwargs={"row_factory": dict_row},
        )
    return _pool


@contextmanager
def tx():
    with pool().connection() as conn:
        with conn.transaction():
            yield conn


def fetch_one(sql: str, params: tuple = ()) -> dict | None:
    with pool().connection() as conn:
        return conn.execute(sql, params).fetchone()


def fetch_all(sql: str, params: tuple = ()) -> list[dict]:
    with pool().connection() as conn:
        return conn.execute(sql, params).fetchall()


def audit(conn, tool: str, args: dict, session_id: str | None) -> None:
    conn.execute(
        "INSERT INTO audit_log (tool, args, session_id) VALUES (%s, %s, %s)",
        (tool, json.dumps(args, default=str), session_id),
    )


def snapshot(tables: list[str]) -> dict[str, list[dict]]:
    """Dump the given tables, ordered by primary key, for state comparison."""
    out = {}
    with pool().connection() as conn:
        for t in tables:
            rows = conn.execute(f"SELECT * FROM {t} ORDER BY 1").fetchall()
            out[t] = [{k: v for k, v in r.items() if k != "created_at"} for r in rows]
    return out
