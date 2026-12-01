#!/usr/bin/env python3
"""Deterministic baseline experiment: compile catalog without an LLM.

No provider, no credentials, no live calls.  Uses only the core
StructuredLLM protocol (.generate) via the installed SCE package.
"""

import sys
from pathlib import Path

# Ensure we use the installed (non-editable) SCE package.
# pyproject.toml pins a fixed GitHub SHA; no -e or PYTHONPATH hacks.

from sce_poc.database import get_connection, get_relation_names
from sce_poc.compile_catalog import compile_catalog


def main():
    print("=== SCE PoC: Deterministic Baseline (E01) ===")
    result = compile_catalog(sampling_enabled=False, llm=None)
    report = result["report"]
    runtime = result["runtime_index"]

    print(f"Publication status: {report.get('status')}")
    print(f"Object count: {report.get('object_count')}")
    print(f"Revenue (reference join): {report.get('target_join_outcomes', {}).get('reference')}")
    print(f"Runtime index keys: {list(runtime.get('catalog_index', {}).keys())}")

    # Save artifacts locally
    runs_dir = Path("runs") / "e01-deterministic-baseline"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / "structural.json").write_text(
        __import__("json").dumps(report, indent=2, default=str)
    )
    (runs_dir / "runtime_index.json").write_text(
        __import__("json").dumps(runtime, indent=2, default=str)
    )

    print(f"Artifacts saved to {runs_dir}/")
    print("No LLM calls made.  Deterministic verification only.")


if __name__ == "__main__":
    main()
