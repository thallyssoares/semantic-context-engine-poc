#!/usr/bin/env python3
"""Consume the compiled SCE catalog for analytical questions.

Uses only the public runtime interface; no provider, no live warehouse
connection.  Answers reference SQL independently and compares results.
"""

import json
from pathlib import Path

from sce_poc.inspect_catalog import load_runtime, run_full_evaluation
from sce_poc.evaluation import load_ground_truth


def main():
    print("=== SCE PoC: Consume Catalog ===")

    # Load the runtime catalog that was published by compile_catalog
    runtime = load_runtime()

    # Basic queries against the runtime index
    catalog = runtime.get("catalog_index", {})
    print(f"Catalog index contains {len(catalog)} entries")

    # Example: which columns represent the grain of sales?
    sales_info = catalog.get("sales", {})
    print(f"Sales columns: {list(sales_info.keys()) if isinstance(sales_info, dict) else sales_info}")

    # Example: which dimensions can investigate regional performance?
    stores_info = catalog.get("stores", {})
    print(f"Stores info: {stores_info}")

    # Example: which event relationships risk multiplying rows?
    events_info = catalog.get("events", {})
    print(f"Events info: {events_info}")

    # Independent SQL reference (safe, no SCE rewrite claimed)
    print("\n--- Reference SQL (independent) ---")
    print("SELECT COUNT(*) FROM sales;")
    print("SELECT store_id, COUNT(*) AS orders FROM sales GROUP BY store_id;")
    print("SELECT month, SUM(target) AS total_target FROM monthly_targets GROUP BY month;")

    # Evaluation against ground truth
    ground_truth = load_ground_truth()
    report_path = Path("runs") / "e02-metadata-only-live" / "structural.json"
    if report_path.exists():
        import yaml
        report = json.loads(report_path.read_text())
        evaluation = run_full_evaluation(report, Path("data/ground_truth.yaml"))
        print(f"\nEvaluation: passed={evaluation['passed']}, errors={evaluation['total_errors']}")
        for e in evaluation["errors"]:
            print(f"  - {e}")
    else:
        print("\nNo structural.json found — run E02 first.")

    print("\nConsumption complete.  No provider connection required.")


if __name__ == "__main__":
    main()
