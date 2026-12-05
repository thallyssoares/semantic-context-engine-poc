"""Independent positive hierarchy evidence, separate from the NULL fixture."""

import json
from pathlib import Path

from semantic_context_engine.hierarchies import infer_hierarchies

from sce_poc.compile_catalog import CatalogSession


def test_positive_branching_hierarchy(tmp_path):
    # This reference is declared before observing inference results.
    expected = ["department", "category", "subcategory", "product_id"]
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"expected_path": expected}), encoding="utf-8")
    rows = [
        (d, f"{d}-c{c}", f"{d}-c{c}-s{s}", f"{d}-c{c}-s{s}-p{p}")
        for d in ("d1", "d2") for c in (1, 2) for s in (1, 2) for p in (1, 2)
    ]
    schema = tmp_path / "schema.sql"
    schema.write_text("CREATE TABLE products (department VARCHAR, category VARCHAR, subcategory VARCHAR, product_id VARCHAR)", encoding="utf-8")
    seed = tmp_path / "seed.sql"
    values = ",".join("(" + ",".join("'" + v + "'" for v in row) + ")" for row in rows)
    seed.write_text("INSERT INTO products VALUES " + values, encoding="utf-8")
    session = CatalogSession.create(schema_fd_path=str(schema), seed_fd_path=str(seed), namespace="positive_hierarchy", objects=[{"key": "products", "fqn": "products"}])
    try:
        session.sync(relations=False)
        conn = session.connection
        assert conn.execute("SELECT COUNT(*) FROM products").fetchone()[0] == 16
        for parent, child in zip(expected, expected[1:]):
            violations = conn.execute(f"SELECT COUNT(*) FROM (SELECT {child} FROM products GROUP BY {child} HAVING COUNT(DISTINCT {parent}) != 1)").fetchone()[0]
            branches = conn.execute(f"SELECT COUNT(*) FROM (SELECT {parent} FROM products GROUP BY {parent} HAVING COUNT(DISTINCT {child}) > 1)").fetchone()[0]
            assert violations == 0
            assert branches > 0
        structural = session.registry.load_active().objects["products"]
        columns = [{"name": name, "role": "id" if name == "product_id" else "dimension"} for name in expected]
        observed = infer_hierarchies(session.engine.source, structural, columns, 50)
        assert json.loads(truth.read_text(encoding="utf-8"))["expected_path"] in observed["hierarchies"]
    finally:
        session.close()


def test_equivalent_fields_are_suppressed_and_budget_defers(tmp_path):
    schema = tmp_path / "schema.sql"
    schema.write_text("CREATE TABLE products (department VARCHAR, department_alias VARCHAR, category VARCHAR, product_id VARCHAR)", encoding="utf-8")
    rows = [(d, d, f"{d}-c{c}", f"{d}-c{c}-p{p}") for d in ("d1", "d2") for c in (1, 2) for p in (1, 2)]
    values = ",".join("(" + ",".join("'" + v + "'" for v in row) + ")" for row in rows)
    seed = tmp_path / "seed.sql"
    seed.write_text("INSERT INTO products VALUES " + values, encoding="utf-8")
    session = CatalogSession.create(schema_fd_path=str(schema), seed_fd_path=str(seed), namespace="equivalent_hierarchy", objects=[{"key": "products", "fqn": "products"}])
    try:
        session.sync(relations=False)
        conn = session.connection
        for parent, child in (("department", "department_alias"), ("department_alias", "department")):
            assert conn.execute(f"SELECT COUNT(*) FROM (SELECT {child} FROM products GROUP BY {child} HAVING COUNT(DISTINCT {parent}) != 1)").fetchone()[0] == 0
        structural = session.registry.load_active().objects["products"]
        columns = [{"name": name, "role": "id" if name == "product_id" else "dimension"} for name in ("department", "department_alias", "category", "product_id")]
        observed = infer_hierarchies(session.engine.source, structural, columns, 50)
        evidence = {(item["parent"], item["child"]): item["status"] for item in observed["evidence"]}
        assert evidence[("department", "department_alias")] == "equivalent_suppressed"
        assert evidence[("department_alias", "department")] == "equivalent_suppressed"
        limited = infer_hierarchies(session.engine.source, structural, columns, 1)
        assert limited["queries"] == 1
        assert limited["status"] == "partial"
        assert len(limited["pending"]) == 8
        assert all(item["status"] == "pending_budget" for item in limited["pending"])
    finally:
        session.close()


def test_offline_enrichment_emits_expected_hierarchy():
    import duckdb
    from semantic_context_engine.enrichment import DeterministicFakeLLM, enrich_object
    from semantic_context_engine.normalization import normalize_object_metadata
    from semantic_context_engine.sources.duckdb import DuckDBSource

    conn = duckdb.connect(":memory:")
    try:
        conn.execute("CREATE TABLE products (department VARCHAR, category VARCHAR, subcategory VARCHAR, product_id VARCHAR)")
        rows = [(d, f"{d}-c{c}", f"{d}-c{c}-s{s}", f"{d}-c{c}-s{s}-p{p}") for d in ("d1", "d2") for c in (1, 2) for s in (1, 2) for p in (1, 2)]
        conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", rows)
        names = ("department", "category", "subcategory", "product_id")
        columns = [{"name": n, "family": "dimension", "role": "id" if n == "product_id" else "dimension", "description": "", "recompute_from": [], "evidence": "synthetic"} for n in names]
        fake = DeterministicFakeLLM({"families": {"columns": columns}, "synthesis": {"grain": ["product_id"], "time_column": None, "limitations": []}})
        source = DuckDBSource(conn, [{"key": "products", "fqn": "main.products"}])
        structural = normalize_object_metadata(source.describe("products"))
        entity = enrich_object(source, structural, fake, query_budget=0, hierarchy_query_budget=50).to_dict()
        assert list(names) in entity["hierarchies"]
    finally:
        conn.close()


def test_offline_sync_publishes_expected_hierarchy():
    import duckdb
    from semantic_context_engine import MemoryStorage, Registry, SemanticEngine
    from semantic_context_engine.config import SemanticConfig
    from semantic_context_engine.enrichment import DeterministicFakeLLM
    from semantic_context_engine.sources.duckdb import DuckDBSource

    conn = duckdb.connect(":memory:")
    try:
        conn.execute("CREATE TABLE products (department VARCHAR, category VARCHAR, subcategory VARCHAR, product_id VARCHAR)")
        rows = [(d, f"{d}-c{c}", f"{d}-c{c}-s{s}", f"{d}-c{c}-s{s}-p{p}") for d in ("d1", "d2") for c in (1, 2) for s in (1, 2) for p in (1, 2)]
        conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", rows)
        names = ("department", "category", "subcategory", "product_id")
        columns = [{"name": n, "family": "dimension", "role": "id" if n == "product_id" else "dimension", "description": "", "recompute_from": [], "evidence": "synthetic"} for n in names]
        fake = DeterministicFakeLLM({"families": {"columns": columns}, "synthesis": {"grain": ["product_id"], "time_column": None, "limitations": []}})
        objects = [{"key": "products", "fqn": "main.products"}]
        config = SemanticConfig({"namespace": "offline_hierarchy_publish", "source": {"type": "duckdb"}, "objects": objects, "storage": {"uri": "memory://"}, "enrichment": {"query_budget_per_object": 0, "hierarchy_query_budget_per_object": 50}})
        registry = Registry(MemoryStorage(), config.namespace)
        engine = SemanticEngine(config, registry=registry, source=DuckDBSource(conn, objects), llm=fake)
        report = engine.sync(publish=True, enrich=True)
        assert report["status"] == "published"
        assert list(names) in registry.load_semantic()["entities"]["products"]["hierarchies"]
    finally:
        conn.close()
