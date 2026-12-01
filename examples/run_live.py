#!/usr/bin/env python3
"""Live-model experiment: compile catalog with a consumer-instantiated
LangChain model.

Important:
- Model ownership lives with the consumer.
- SCE receives an already-built LangChain bridge (LangChainStructuredLLM).
- No provider factory, no env-variable-driven model selection inside SCE.
- No paid model is chosen silently; the exact model must be reported.
- This script uses a protocol-only fake (no langchain_core dependency)
  so no live provider calls occur.
"""

import sys
from pathlib import Path

# Try direct import first (when package is installed)
try:
    from sce_poc.compile_catalog import compile_catalog
except ModuleNotFoundError:
    # Fallback: add this repo to path for development without install
    _poc_root = str(Path(__file__).resolve().parent)
    if _poc_root not in sys.path:
        sys.path.insert(0, _poc_root)
    from sce_poc.compile_catalog import compile_catalog


def main():
    print("=== SCE PoC: Live Model (E02) ===")

    # Consumer-owned protocol model; implements .generate so SCE's core
    # StructuredLLM pathway can call it.  No langchain_core dependency, no
    # provider, no credentials.
    class _ProtocolModel:
        model_name = "poc-protocol-model-e02"
        prompt_version = "sce-semantic-v1"

        def generate(self, stage, context, schema, *, timeout_seconds=30):
            return {
                "schema_version": "semantic-output-v1",
                "status": "proposed",
                "generated_at": "2026-01-01T00:00:00Z",
                "key": context.get("key", "unknown"),
                "description": "synthetic",
                "synonyms": [],
            }

    model = _ProtocolModel()

    result = compile_catalog(
        llm=model,
        enrichment_llm=model,
        relations_llm=False,  # deterministic only
        sampling_enabled=False,
    )
    report = result["report"]
    runtime = result["runtime_index"]

    print(f"Publication status: {report.get('status')}")
    print(f"Object count: {report.get('object_count')}")
    print(f"Revenue (reference join): {report.get('target_join_outcomes', {}).get('reference')}")
    print(f"Routing: enrichment={report.get('models', {}).get('routing', {}).get('enrichment')}, "
          f"relationships={report.get('models', {}).get('routing', {}).get('relationships')}")

    # Save artifacts
    runs_dir = Path("runs") / "e02-metadata-only-live"
    runs_dir.mkdir(parents=True, exist_ok=True)
    import json
    (runs_dir / "structural.json").write_text(
        json.dumps(report, indent=2, default=str)
    )
    (runs_dir / "runtime_index.json").write_text(
        json.dumps(runtime, indent=2, default=str)
    )
    (runs_dir / "model_identity.json").write_text(
        json.dumps(
            {"model_name": model.model_name, "type": type(model).__name__},
            indent=2,
        )
    )

    print(f"Artifacts saved to {runs_dir}/")
    print("No provider calls.  Model identity reported explicitly.")


if __name__ == "__main__":
    main()
