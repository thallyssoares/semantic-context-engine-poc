"""Independent SQL evidence for temporal join keys in the FD fixture."""

from sce_poc.database import get_connection
from sce_poc.compile_catalog import compile_catalog


def test_inventory_join_with_and_without_day():
    connection = get_connection(
        schema_fd_path="data/schema_fd.sql", seed_fd_path="data/seed_fd.sql"
    )
    try:
        rows = connection.execute(
            """SELECT COUNT(*) AS joined_rows,
                      COUNT(*) FILTER (WHERE s.day = i.day) AS same_day,
                      COUNT(*) FILTER (WHERE s.day <> i.day) AS cross_day
               FROM sales s JOIN daily_inventory i
                 ON s.store_id = i.store_id AND s.product_id = i.product_id"""
        ).fetchone()
        dated = connection.execute(
            """SELECT COUNT(*) FROM sales s JOIN daily_inventory i
                 ON s.store_id = i.store_id AND s.product_id = i.product_id
                AND s.day = i.day"""
        ).fetchone()
        assert rows == (10, 8, 2)
        assert dated == (8,)
    finally:
        connection.close()


def test_sce_reports_temporal_candidates_on_fd_fixture():
    result = compile_catalog(
        schema_fd_path="data/schema_fd.sql",
        seed_fd_path="data/seed_fd.sql",
        sampling_enabled=True,
        profiling_enabled=True,
        namespace="temporal_fixture_regression",
    )
    try:
        relations = {
            tuple(item["source_keys"]): item
            for item in result["report"]["relations"]["items"]
            if item["source"] == "sales" and item["target"] == "daily_inventory"
        }
        undated = relations[("store_id", "product_id")]
        dated = relations[("store_id", "product_id", "day")]
        assert undated["target_keys"] == ["store_id", "product_id"]
        assert undated["verdict"] == "warning_many_to_many"
        assert undated["metrics"]["joined_rows"] == 10
        assert dated["target_keys"] == ["store_id", "product_id", "day"]
        assert dated["verdict"] == "accepted"
        assert dated["metrics"]["joined_rows"] == 8
    finally:
        result["session"].close()
