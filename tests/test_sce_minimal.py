"""Real SCE Discovery Tests — Phase 3 SCE-A02.

Pytest-collectible integration smoke checks for the installed SCE pipeline and
FD fixture parameter handling. Exact hierarchy, SQL, budget and pin checks live
in dedicated focused tests.
"""

import pytest

from sce_poc.compile_catalog import compile_catalog
from sce_poc.database import fixture_file


# ---- Fixtures ----

@pytest.fixture(scope="session")
def sce_catalog():
    """Compile catalog via real SCE pipeline. Session-scoped to avoid recompute."""
    result = compile_catalog(
        sampling_enabled=True,
        profiling_enabled=True,
        namespace="poc_sce_pytest",
    )
    return result


# ---- Tests ----

class TestSCECatalogInitialization:
    """Test that SCE catalog compiles successfully."""

    def test_catalog_compiles(self, sce_catalog):
        """Test that compile_catalog runs without error."""
        assert sce_catalog is not None
        assert "relations" in sce_catalog["report"]

    def test_report_is_published(self, sce_catalog):
        """The offline compile publishes a usable catalog report."""
        report = sce_catalog["report"]
        assert report["status"] == "published"
        assert isinstance(report["relations"].get("items"), list)


# ---- New FD parameter tests ----

def test_catalog_custom_fd_8_sales():
    """Compile catalog with schema_fd_path/seed_fd_path -> should use 8 sales (Phase 3 fixture)."""
    result = compile_catalog(
        sampling_enabled=True,
        profiling_enabled=True,
        namespace="poc_sce_fd_test",
        schema_fd_path=str(fixture_file("schema_fd.sql")),
        seed_fd_path=str(fixture_file("seed_fd.sql")),
    )
    # The custom fixture has 8 sales rows; verify via left_rows in relations
    left_rows = None
    for item in result["report"]["relations"]["items"]:
        if item["source"] == "sales":
            left_rows = item["metrics"]["left_rows"]
            break
    assert left_rows == 8, f"Expected 8 sales with custom FD fixture, got {left_rows}"
    print(f"Custom FD catalog: {left_rows} sales rows")


def test_catalog_default_4_sales():
    """Compile catalog without FD paths -> should use default 4 sales fixture."""
    result = compile_catalog(
        sampling_enabled=True,
        profiling_enabled=True,
        namespace="poc_sce_default_test",
    )
    # The default fixture has 4 sales rows; verify via left_rows in relations
    left_rows = None
    for item in result["report"]["relations"]["items"]:
        if item["source"] == "sales":
            left_rows = item["metrics"]["left_rows"]
            break
    assert left_rows == 4, f"Expected 4 sales with default fixture, got {left_rows}"
    print(f"Default catalog: {left_rows} sales rows")


@pytest.mark.parametrize("paths", [
    {"schema_fd_path": "data/schema_fd.sql"},
    {"seed_fd_path": "data/seed_fd.sql"},
])
def test_catalog_partial_fd_path_rejected(paths):
    """Providing only one of schema_fd_path/seed_fd_path should raise ValueError."""
    with pytest.raises(ValueError, match="Both schema_fd_path and seed_fd_path"):
        compile_catalog(
            sampling_enabled=True,
            profiling_enabled=True,
            namespace="poc_sce_partial_fd",
            **paths,
        )


# Hierarchy, abstention, and exact budget behaviors are covered by dedicated
# fixture-driven tests. This module intentionally avoids status-only assertions.
