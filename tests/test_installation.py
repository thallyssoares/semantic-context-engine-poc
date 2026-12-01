"""Test that the SCE PoC installs correctly and the package file location."""

import sys
from pathlib import Path

import semantic_context_engine


def test_package_file_location():
    """Verify SCE is imported from sys.prefix, not an editable install."""
    file_path = Path(semantic_context_engine.__file__).resolve()
    # Should be inside the site-packages or a fixed GitHub install path,
    # NOT under a temp editable path.
    prefixed = str(file_path).startswith(sys.prefix)
    assert prefixed, f"SCE not inside sys.prefix: {file_path}"
    # Should not be an editable install
    is_editable = ".editable-" in str(file_path) or "easy-install" in str(file_path)
    assert not is_editable, f"SCE appears to be an editable install: {file_path}"


def test_basic_imports():
    """Verify basic SCE types are importable without extra deps."""
    from semantic_context_engine import SemanticConfig, MemoryStorage, Registry
    from semantic_context_engine.sources.duckdb import DuckDBSource
    assert SemanticConfig is not None
    assert MemoryStorage is not None
    assert Registry is not None
    assert DuckDBSource is not None
    # LangChain bridge is optional; verify it when available
    try:
        from semantic_context_engine.integrations.langchain import LangChainStructuredLLM
        assert LangChainStructuredLLM is not None
    except ImportError:
        # langchain_core not installed — not a failure for core SCE
        pass


if __name__ == "__main__":
    test_package_file_location()
    test_basic_imports()
    print("All installation tests passed.")
