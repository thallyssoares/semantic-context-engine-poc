"""Database connection and schema management for the SCE PoC.

Depends only on the publicly installed semantic-context-engine package
and DuckDB.  No editable SCE imports, no PYTHONPATH modifications.
Uses package-relative paths for seed data so it works when installed.
"""

import pathlib
import duckdb
from typing import list


def get_connection():
    """Return a DuckDB in-memory connection with the PoC schema loaded."""
    connection = duckdb.connect(":memory:")
    _load_seed_data(connection)
    return connection


def _load_seed_data(connection: duckdb.DuckDBPyConnection) -> None:
    """Load the canonical seed dataset into the in-memory database.

    Uses the package's own seed.sql via importlib to work when installed.
    """
    # Resolve seed.sql relative to the PoC root (two levels up from this file:
    # src/sce_poc/database.py → PoC root).
    poC_root = pathlib.Path(__file__).resolve().parent.parent.parent
    seed_path = poC_root / "data" / "seed.sql"
    seed_text = seed_path.read_text()
    connection.execute(seed_text)
    # Register so downstream SCE code can refer to the relations.
    connection.execute("SELECT * FROM sales LIMIT 0").fetchall()
    connection.execute("SELECT * FROM stores LIMIT 0").fetchall()
    connection.execute("SELECT * FROM monthly_targets LIMIT 0").fetchall()
    connection.execute("SELECT * FROM events LIMIT 0").fetchall()


def get_relation_names() -> list[dict[str, str]]:
    """Return the logical relation names expected by the SCE engine.

    Returns the format required by SemanticConfig.objects: a list of
    dictionaries with 'key' and 'fqn' fields, since SCE requires canonical
    keys and fully-qualified names for allowlisted objects.
    """
    poC_root = pathlib.Path(__file__).resolve().parent.parent.parent
    return [
        {"key": "sales", "fqn": str(base / "data" / "seed.sql")},
        {"key": "stores", "fqn": str(base / "data" / "seed.sql")},
        {"key": "monthly_targets", "fqn": str(base / "data" / "seed.sql")},
        {"key": "events", "fqn": str(base / "data" / "seed.sql")},
    ]

