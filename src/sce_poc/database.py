"""Database connection and schema management for the SCE PoC.

Depends only on the publicly installed semantic-context-engine package
and DuckDB.  No editable SCE imports, no PYTHONPATH modifications.
"""

import duckdb


def get_connection():
    """Return a DuckDB in-memory connection with the PoC schema loaded."""
    connection = duckdb.connect(":memory:")
    _load_seed_data(connection)
    return connection


def _load_seed_data(connection: duckdb.DuckDBPyConnection) -> None:
    """Load the canonical seed dataset into the in-memory database."""
    with open("data/seed.sql", "r") as f:
        connection.execute(f.read())
    # Register so downstream PoC code can refer to the relations.
    connection.execute("SELECT * FROM sales LIMIT 0").fetchall()
    connection.execute("SELECT * FROM stores LIMIT 0").fetchall()
    connection.execute("SELECT * FROM monthly_targets LIMIT 0").fetchall()
    connection.execute("SELECT * FROM events LIMIT 0").fetchall()


def get_relation_names() -> list[str]:
    """Return the logical relation names expected by the SCE engine."""
    return ["sales", "stores", "monthly_targets", "events"]

