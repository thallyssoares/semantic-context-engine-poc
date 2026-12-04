"""Offline hierarchy discovery observations for the FD fixture."""

from semantic_context_engine.hierarchies import infer_hierarchies

from sce_poc.compile_catalog import compile_catalog
from sce_poc.database import fixture_file
import yaml


def test_hierarchy_discovery_and_budget_on_fd_fixture():
    result = compile_catalog(
        schema_fd_path=str(fixture_file("schema_fd.sql")), seed_fd_path=str(fixture_file("seed_fd.sql")),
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
        truth = yaml.safe_load(fixture_file("ground_truth_phase3.yaml").read_text())
        expected_failure = truth["expected_failed_hierarchy_edges"][0]
        assert expected_failure["violating_child_groups"] == evidence[("category", "subcategory")]["violating_child_groups"] == 1
        assert truth["expected_hierarchies"]["products"] == [["department", "category"]]
        limited = infer_hierarchies(session.engine.source, structural, columns, 1)
        assert limited["queries"] == 1
        assert limited["status"] == "partial"
        assert len(limited["pending"]) == 15
    finally:
        session.close()
