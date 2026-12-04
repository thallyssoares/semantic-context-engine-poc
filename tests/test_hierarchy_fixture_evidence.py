"""Offline hierarchy discovery observations for the FD fixture."""

from semantic_context_engine.hierarchies import infer_hierarchies

from sce_poc.compile_catalog import compile_catalog


def test_hierarchy_discovery_and_budget_on_fd_fixture():
    result = compile_catalog(
        schema_fd_path="data/schema_fd.sql", seed_fd_path="data/seed_fd.sql",
        namespace="hierarchy_fixture_evidence",
    )
    session = result["session"]
    try:
        structural = session.registry.load_active().objects["products"]
        columns = [
            {"name": name, "role": "id" if name == "product_id" else "dimension"}
            for name in ("product_id", "department", "category", "subcategory", "brand")
        ]
        observed = infer_hierarchies(session.engine.source, structural, columns, 50)
        evidence = {(item["parent"], item["child"]): item for item in observed["evidence"]}
        assert evidence[("department", "category")]["status"] == "verified"
        assert evidence[("category", "subcategory")]["status"] == "failed"
        assert evidence[("category", "subcategory")]["violating_child_groups"] == 1
        assert ["department", "category", "subcategory"] not in observed["hierarchies"]
        assert observed["queries"] == 16
        limited = infer_hierarchies(session.engine.source, structural, columns, 1)
        assert limited["queries"] == 1
        assert limited["status"] == "partial"
        assert len(limited["pending"]) == 15
    finally:
        session.close()
