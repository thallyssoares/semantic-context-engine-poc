#!/usr/bin/env python3
"""Deterministic baseline experiment: compile catalog without an LLM.

No provider, no credentials, no live calls.  Uses only the core
StructuredLLM protocol (.generate) via the installed SCE package.
"""

import sys
from pathlib import Path

# Try direct import first (when package is installed)
try:
    from sce_poc.database import get_connection, get_relation_names
    from sce_poc.compile_catalog import compile_catalog
except ModuleNotFoundError:
    # Fallback: add this repo to path for development without install
    _poc_root = str(Path(__file__).resolve().parent)
    if _poc_root not in sys.path:
        sys.path.insert(0, _poc_root)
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
    import json
    (runs_dir / "structural.json").write_text(
        json.dumps(report, indent=2, default=str)
    )
    (runs_dir / "runtime_index.json").write_text(
        json.dumps(runtime, indent=2, default=str)
    )

    print(f"Artifacts saved to {runs_dir}/")
    print("No LLM calls made.  Deterministic verification only.")


if __name__ == "__main__":
    main()
