"""Read and inspect published SCE knowledge through the public runtime API."""

from __future__ import annotations

from typing import Any

from semantic_context_engine import load_view

from sce_poc.evaluation import evaluate_catalog, run_full_evaluation


def load_runtime(storage: Any, namespace: str = "poc_demo") -> dict[str, Any]:
    """Use the caller's existing storage after the source connection is closed."""
    tool = load_view(storage, namespace).as_tool()
    index = tool()
    details = []
    keys = [
        item.get("chave")
        for item in (index.get("data", []) if isinstance(index, dict) else [])
    ]
    for offset in range(0, len(keys), 3):
        details.append(tool(objects=keys[offset : offset + 3]))
    return {"catalog_index": index, "object_details": details}


def answer_catalog_questions(runtime: dict[str, Any]) -> dict[str, Any]:
    """Return what the published runtime actually exposes; do not invent answers."""
    index = runtime.get("catalog_index", {})
    data = index.get("data", []) if isinstance(index, dict) else []
    known = {item.get("chave") for item in data if isinstance(item, dict)}
    return {
        "average_ticket": "No formula recommendation inferred from index alone; inspect sales detail.",
        "daily_sales_to_monthly_targets": "Requires relationship guidance from the runtime details.",
        "sales_grain": "Requires published grain evidence in the sales object detail.",
        "regional_dimensions": "Inspect stores and sales details.",
        "event_fanout": "Inspect validated event relationship guidance.",
        "available_objects": sorted(key for key in known if isinstance(key, str)),
        "source": "published SCE runtime catalog",
    }


__all__ = [
    "answer_catalog_questions",
    "evaluate_catalog",
    "load_runtime",
    "run_full_evaluation",
]
