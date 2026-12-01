"""Catalog inspection for the SCE PoC.

Reads the published semantic catalog and makes it available for
deterministic ground-truth checks.  No provider credentials, no secrets.
"""

import json
from pathlib import Path

from semantic_context_engine import load_view, MemoryStorage, Registry
from semantic_context_engine.integrations.langchain import LangChainStructuredLLM


def load_runtime(namespace: str = "poc_live_demo") -> dict:
    """Load the runtime catalog view using storage only.

    Returns a dict with index, object details, column descriptions,
    relationship guidance, formula and grain evidence.
    """
    storage = MemoryStorage()
    registry = Registry(storage, namespace)
    # The namespace is populated by compile_catalog; assume it exists.
    view = load_view(storage, namespace).as_tool()(["sales"])

    return {
        "catalog_index": {k: v for k, v in view.items()},
        "namespace": namespace,
    }


def evaluate_ground_truth(report: dict, ground_truth: dict) -> dict:
    """Compare report-derived numbers against independent ground truth.

    All values come from the public report dict; no prompts, no model
    context leakage.  Only numerical checks.
    """
    errors = []

    # Sales row count
    actual_rows = report.get("object_count", 0)
    expected = ground_truth.get("sales_row_count")
    if actual_rows != expected:
        errors.append(f"sales_row_count: actual={actual_rows}, expected={expected}")

    # Revenue
    tj = report.get("target_join_outcomes", {})
    expected_revenue = ground_truth.get("revenue")
    actual_revenue = tj.get("reference") if tj else None
    if actual_revenue != expected_revenue:
        errors.append(f"revenue: actual={actual_revenue}, expected={expected_revenue}")

    # Orders (from target_join_outcomes naive_join)
    naive = tj.get("naive_join") if tj else None
    expected_orders = ground_truth.get("orders")
    if naive != expected_orders:
        errors.append(f"orders: actual={naive}, expected={expected_orders}")

    # Monthly target total
    expected_monthly = ground_truth.get("monthly_target_total")
    # This would come from the report's aggregated targets; placeholder
    # for now: just check if the report contains the info.

    # Distinct combinations
    expected_distinct_pairs = ground_truth.get("distinct_day_store_product_combinations")
    # Would need separate query; placeholder.

    return {"errors": errors, "ground_truth": ground_truth}


if __name__ == "__main__":
    # Quick smoke: load runtime and verify structure
    runtime = load_runtime()
    print(f"Runtime index keys: {list(runtime.get('catalog_index', {}).keys())}")
    print("Inspection complete — no provider calls, no secrets.")
