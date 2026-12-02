"""Installation and public-API checks for the external consumer package."""

from __future__ import annotations

import json
from importlib import metadata
from pathlib import Path

import semantic_context_engine

import sce_poc


def test_sce_is_external_and_pinned_dependency() -> None:
    package_path = Path(semantic_context_engine.__file__).resolve()
    assert "semantic-context-engine-poc" not in str(package_path)
    assert "site-packages" in str(package_path)
    distribution = metadata.distribution("semantic-context-engine")
    direct_url = distribution.read_text("direct_url.json")
    assert direct_url is not None, (
        "expected VCS provenance for the fixed SCE dependency"
    )
    provenance = json.loads(direct_url)
    assert provenance["vcs_info"]["commit_id"] in {
        "2a2d0131cebaf3efdaa2821eec67a9839cfe4afe",
        "37bc47966ec524c8f81dbe252a9a5f093093637d",
    }


def test_poc_package_is_installed_non_editably() -> None:
    package_path = Path(sce_poc.__file__).resolve()
    assert "site-packages" in str(package_path)
    assert "semantic-context-engine-poc/src" not in str(package_path)
    assert sce_poc.__version__ == "0.1.0"


def test_public_sce_imports_match_pinned_release() -> None:
    from semantic_context_engine import (
        DeterministicFakeLLM,
        LangChainStructuredLLM,
        MemoryStorage,
        Registry,
        SemanticEngine,
        load_view,
    )
    from semantic_context_engine.config import SemanticConfig
    from semantic_context_engine.sources.duckdb import DuckDBSource

    assert all(
        (
            SemanticConfig,
            SemanticEngine,
            MemoryStorage,
            Registry,
            load_view,
            DuckDBSource,
            DeterministicFakeLLM,
            LangChainStructuredLLM,
        )
    )


def test_data_files_are_packaged_and_match_reviewable_source() -> None:
    root = Path(__file__).resolve().parents[1]
    project_data = Path(__file__).resolve().parents[1] / "src" / "sce_poc" / "data"
    for name in ("schema.sql", "seed.sql", "ground_truth.yaml"):
        project_file = root / "data" / name
        installed_file = project_data / name
        assert project_file.read_bytes() == installed_file.read_bytes()
        assert project_file.stat().st_size > 0
    assert (project_data / "config" / "sampling.yaml").is_file()
