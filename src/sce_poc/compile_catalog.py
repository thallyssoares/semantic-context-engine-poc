"""Catalog compilation for the SCE PoC.

Uses only the public SCE API; no editable installs, no PYTHONPATH hacks.
All model ownership lives with the consumer; SCE never creates or selects a model.
"""

import sys
from pathlib import Path

# Ensure we import the installed package, not a local copy.
# The pip install in pyproject.toml pins a fixed GitHub SHA; no -e or editable.
from semantic_context_engine import SemanticEngine, SemanticConfig, MemoryStorage, Registry
from semantic_context_engine.sources.duckdb import DuckDBSource
from semantic_context_engine.integrations.langchain import LangChainStructuredLLM

import duckdb


def compile_catalog(
    db_path: str | None = None,
    *,
    llm: LangChainStructuredLLM | None = None,
    enrichment_llm: LangChainStructuredLLM | None = None,
    relations_llm: LangChainStructuredLLM | None = None,
    sampling_enabled: bool = False,
) -> dict:
    """Run the SCE pipeline and return the report + runtime index.

    The caller owns model instantiation.  SCE only receives an already-built
    LangChain bridge (or a core StructuredLLM).  No provider factory lives here.
    """
    connection = duckdb.connect(db_path or ":memory:")
    # Load seed data via the database module
    from semantic_context_engine_poc.src.sce_poc.database import get_relation_names, _load_seed_data
    _load_seed_data(connection)

    # SCE requires objects as a list of {"key": "...", "fqn": "..."} dicts,
    # not plain strings.
    objects = get_relation_names()
    namespace = "poc_live_demo"

    config = SemanticConfig(
        {
            "namespace": namespace,
            "source": {"type": "duckdb", "database": db_path or ":memory:"},
            "objects": objects,
            "storage": {"uri": "memory://"},
            "relations": {
                "max_pairs_per_run": 20,
                "query_budget_per_pair": 4,
                "min_match_rate": 0.2,
            },
            "enrichment": {
                "query_budget_per_object": 2,
                "formula_query_budget_per_object": 4,
                "discriminator_query_budget_per_object": 1,
                "hierarchy_query_budget_per_object": 6,
            },
        }
    )

    registry = Registry(MemoryStorage(), namespace)
    source = DuckDBSource(connection, objects)
    engine = SemanticEngine(
        config,
        registry=registry,
        source=source,
        llm=llm,
        enrichment_llm=enrichment_llm,
        relations_llm=relations_llm,
        sample_transform=None,
    )

    report = engine.sync(publish=True, enrich=True, relations=True)

    # Runtime index using storage only (no connection needed)
    from semantic_context_engine import load_view
    runtime = load_view(registry.storage, namespace).as_tool()(["sales"])

    connection.close()

    return {
        "report": report,
        "runtime_index": runtime,
        "namespace": namespace,
    }


if __name__ == "__main__":
    # Deterministic baseline: no LLM (core StructuredLLM path)
    result = compile_catalog(sampling_enabled=False)
    report = result["report"]
    print(f"Publication status: {report.get('status')}")
    print(f"Object count: {report.get('object_count')}")
    print(f"Revenue: {report.get('target_join_outcomes', {}).get('reference')}")
