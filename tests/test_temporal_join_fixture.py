"""Independent SQL evidence for temporal join keys in the FD fixture."""

from sce_poc.database import fixture_file, get_connection
from sce_poc.compile_catalog import compile_catalog


def test_inventory_join_with_and_without_day():
    connection = get_connection(
        schema_fd_path=str(fixture_file("schema_fd.sql")), seed_fd_path=str(fixture_file("seed_fd.sql"))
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
        directional = connection.execute(
            """SELECT
                 (SELECT COUNT(*) FROM sales),
                 (SELECT COUNT(*) FROM daily_inventory),
                 (SELECT COUNT(*) FROM sales s WHERE EXISTS (
                    SELECT 1 FROM daily_inventory i WHERE i.store_id=s.store_id AND i.product_id=s.product_id)),
                 (SELECT COUNT(*) FROM daily_inventory i WHERE EXISTS (
                    SELECT 1 FROM sales s WHERE s.store_id=i.store_id AND s.product_id=i.product_id)),
                 (SELECT COUNT(DISTINCT (s.store_id,s.product_id)) FROM sales s
                    JOIN daily_inventory i USING (store_id,product_id))
            """
        ).fetchone()
        assert directional == (8, 8, 8, 8, 7)
        truth = __import__("yaml").safe_load(fixture_file("ground_truth_phase3.yaml").read_text())
        assert truth["independent_sql_evidence"]["sales_daily_inventory_without_day"]["joined_rows"] == 10
        assert truth["independent_sql_evidence"]["sales_daily_inventory_without_day"]["source_fanout"] == 1.25
        assert truth["independent_sql_evidence"]["sales_daily_inventory_without_day"]["target_fanout"] == 1.25
        assert dated == (8,)
        dated_directional = connection.execute(
            """SELECT COUNT(*),
                 COUNT(*) FILTER (WHERE EXISTS (SELECT 1 FROM daily_inventory i
                   WHERE i.store_id=s.store_id AND i.product_id=s.product_id AND i.day=s.day)),
                 (SELECT COUNT(*) FROM daily_inventory i WHERE EXISTS (SELECT 1 FROM sales s
                   WHERE s.store_id=i.store_id AND s.product_id=i.product_id AND s.day=i.day))
               FROM sales s"""
        ).fetchone()
        assert dated_directional == (8, 8, 8)
        dated_truth = truth["independent_sql_evidence"]["sales_daily_inventory_with_day"]
        assert (dated_truth["joined_rows"], dated_truth["source_fanout"], dated_truth["target_fanout"]) == (8, 1.0, 1.0)
        monthly_rows = connection.execute("SELECT COUNT(*) FROM monthly_targets").fetchone()
        assert monthly_rows == (truth["independent_sql_evidence"]["monthly_targets"]["rows"],) == (0,)
    finally:
        connection.close()


def test_sce_reports_temporal_candidates_on_fd_fixture():
    result = compile_catalog(
        schema_fd_path=str(fixture_file("schema_fd.sql")),
        seed_fd_path=str(fixture_file("seed_fd.sql")),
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
