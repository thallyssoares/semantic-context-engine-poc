"""Synthetic DuckDB fixture used by the independent consumer PoC."""

from __future__ import annotations

from decimal import Decimal
from importlib.resources import files
from pathlib import Path
from typing import Any

import duckdb

OBJECTS = (
    {"key": "sales", "fqn": "sales"},
    {"key": "stores", "fqn": "stores"},
    {"key": "monthly_targets", "fqn": "monthly_targets"},
    {"key": "events", "fqn": "events"},
    {"key": "products", "fqn": "products"},
    {"key": "daily_inventory", "fqn": "daily_inventory"},
)


def fixture_file(name: str) -> Path:
    """Return a fixture path from a checkout or installed package."""
    root_file = Path(__file__).resolve().parents[2] / "data" / name
    if root_file.is_file():
        return root_file
    return Path(str(files("sce_poc").joinpath("data", name)))


def _dataset_file(name: str) -> Path:
    """Use checkout data in development and packaged data after installation."""
    return fixture_file(name)


def get_connection(database: str = ":memory:", schema_fd_path: str | None = None, seed_fd_path: str | None = None) -> duckdb.DuckDBPyConnection:
    if (schema_fd_path is None) != (seed_fd_path is None):
        raise ValueError("Both schema_fd_path and seed_fd_path must be provided together")
    connection = duckdb.connect(database)
    # Use custom schema/seed files if provided, otherwise use default dataset
    schema_path = schema_fd_path or _dataset_file("schema.sql")
    seed_path = seed_fd_path or _dataset_file("seed.sql")
    connection.execute(Path(schema_path).read_text(encoding="utf-8"))
    connection.execute(Path(seed_path).read_text(encoding="utf-8"))
    return connection


def get_relation_names() -> list[dict[str, str]]:
    """Return canonical object keys and real DuckDB relation names."""
    return [dict(item) for item in OBJECTS]


def compute_ground_truth(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Calculate every canonical value with independent SQL statements."""
    row = connection.execute(
        """SELECT COUNT(*) AS sales_rows,
                  COUNT(DISTINCT (day, store_id, product_id)) AS grain_3,
                  COUNT(DISTINCT (day, store_id, product_id, channel)) AS grain_4,
                  SUM(revenue) AS revenue,
                  SUM(orders) AS orders,
                  SUM(revenue) / NULLIF(SUM(orders), 0) AS weighted_average_ticket,
                  AVG(average_ticket) AS naive_average_ticket,
                  COUNT(*) FILTER (WHERE channel='web' AND revenue_gross IS NOT NULL) AS web_gross_present,
                  COUNT(*) FILTER (WHERE channel='web') AS web_rows,
                  COUNT(*) FILTER (WHERE channel='store' AND revenue_gross IS NOT NULL) AS store_gross_present,
                  COUNT(*) FILTER (WHERE channel='store') AS store_rows
           FROM sales"""
    ).fetchone()
    if row is None:
        raise RuntimeError("SQL ground-truth query returned no result row")
    target_row = connection.execute(
        """WITH naive AS (
               SELECT SUM(t.target) AS total
               FROM sales s JOIN monthly_targets t
                 ON t.store_id=s.store_id
                AND t.month=DATE_TRUNC('month', s.day)::DATE
           ), sales_by_month_store AS (
               SELECT DATE_TRUNC('month', day)::DATE AS month, store_id, SUM(revenue) AS revenue
               FROM sales GROUP BY 1, 2
           ), safe AS (
               SELECT SUM(t.target) AS total
               FROM sales_by_month_store s JOIN monthly_targets t
                 ON t.store_id=s.store_id AND t.month=s.month
           )
           SELECT naive.total, safe.total FROM naive CROSS JOIN safe"""
    ).fetchone()
    if target_row is None:
        raise RuntimeError("SQL target comparison returned a NULL result")
    naive_target, preaggregated_target = target_row
    monthly_row = connection.execute(
        "SELECT SUM(target) FROM monthly_targets"
    ).fetchone()
    inventory_row = connection.execute(
        "SELECT COUNT(*) FROM (SELECT day, store_id, product_id FROM daily_inventory GROUP BY ALL)"
    ).fetchone()
    if monthly_row is None or inventory_row is None:
        raise RuntimeError("SQL ground-truth aggregate returned no row")
    monthly_total, inventory_grain = monthly_row[0], inventory_row[0]
    if monthly_total is None or inventory_grain is None:
        raise RuntimeError("SQL ground-truth aggregate returned NULL")
    hierarchy_row = connection.execute(
        "SELECT COUNT(DISTINCT (department, category, subcategory)) FROM products"
    ).fetchone()
    if hierarchy_row is None or hierarchy_row[0] is None:
        raise RuntimeError("SQL hierarchy aggregate returned no result")
    result = {
        "sales_row_count": row[0],
        "distinct_day_store_product_combinations": row[1],
        "distinct_day_store_product_channel_combinations": row[2],
        "revenue": Decimal(row[3]),
        "orders": row[4],
        "correct_average_ticket": Decimal(row[3]) / Decimal(row[4]),
        "incorrect_mean_of_ticket_values": Decimal(row[6]),
        "incorrect_naive_joined_target_total": Decimal(naive_target),
        "correct_preaggregated_joined_target_total": Decimal(preaggregated_target),
        "monthly_target_total": Decimal(monthly_total),
        "gross_revenue_coverage_web": f"{row[7]}/{row[8]}",
        "gross_revenue_coverage_store": f"{row[9]}/{row[10]}",
        "daily_inventory_grain_rows": inventory_grain,
        "product_hierarchy_levels": hierarchy_row[0],
    }
    return result
