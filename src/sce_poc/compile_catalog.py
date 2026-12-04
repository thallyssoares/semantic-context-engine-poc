"""Compile an independent synthetic catalog through the installed SCE APIs."""

from __future__ import annotations
import inspect
from dataclasses import dataclass

from collections.abc import Callable
from importlib.resources import files
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml
from semantic_context_engine import MemoryStorage, Registry, SemanticEngine, load_view
from semantic_context_engine.config import SemanticConfig
from semantic_context_engine.sources.duckdb import DuckDBSource

from sce_poc.database import OBJECTS, get_connection


def build_config(
    namespace: str,
    *,
    sampling_enabled: bool = False,
    profiling_enabled: bool = False,
    objects: list[dict[str, str]] | None = None,
) -> SemanticConfig:
    """Build bounded policies in the configuration shape accepted by SCE."""
    policy_name = (
        "sampling.yaml"
        if sampling_enabled
        else "profiling.yaml"
        if profiling_enabled
        else "metadata_only.yaml"
    )
    checkout_policy = Path(__file__).resolve().parents[2] / "config" / policy_name
    policy_path = (
        checkout_policy
        if checkout_policy.is_file()
        else Path(str(files("sce_poc").joinpath("data", "config", policy_name)))
    )
    policies = yaml.safe_load(policy_path.read_text(encoding="utf-8")) or {}
    sampling_policy = dict(policies.get("sampling", {}))
    profiling_policy = dict(policies.get("profiling", {}))
    sampling_policy["enabled"] = sampling_enabled
    profiling_policy["enabled"] = profiling_enabled
    return SemanticConfig(
        {
            "namespace": namespace,
            "source": {"type": "duckdb"},
            "objects": objects or [dict(item) for item in OBJECTS],
            "storage": {"uri": "memory://"},
            "relations": {
                "max_pairs_per_run": 32,
                "query_budget_per_pair": 2,
                "min_match_rate": 0.2,
            },
            "enrichment": {
                "query_budget_per_object": 2,
                "formula_query_budget_per_object": 2,
                "hierarchy_query_budget_per_object": 2,
                "discriminator_query_budget_per_object": 1,
                "sampling": sampling_policy,
                "profiling": profiling_policy,
            },
        }
    )


@dataclass
class CatalogSession:
    """Own one consumer connection and one storage namespace across syncs."""

    namespace: str
    connection: Any
    storage: Any
    registry: Registry
    engine: SemanticEngine
    objects: tuple[dict[str, str], ...]

    @classmethod
    def create(
        cls,
        *,
        namespace: str | None = None,
        database: str = ":memory:",
        llm: Any = None,
        enrichment_llm: Any = None,
        relations_llm: Any = None,
        sampling_enabled: bool = False,
        schema_fd_path: str | None = None,
        seed_fd_path: str | None = None,
        profiling_enabled: bool = False,
        objects: list[dict[str, str]] | None = None,
        setup: Callable[[Any], None] | None = None,
    ) -> CatalogSession:
        # Reject incomplete parameter pairs: provide both or neither
        if (schema_fd_path is None) != (seed_fd_path is None):
            raise ValueError(
                "Both schema_fd_path and seed_fd_path must be provided together; "
                "providing only one will mix fixtures unexpectedly."
            )
        selected_namespace = namespace or f"poc_{uuid4().hex[:12]}"
        connection = get_connection(database, schema_fd_path=schema_fd_path, seed_fd_path=seed_fd_path)
        if setup is not None:
            setup(connection)
        selected_objects = objects or [dict(item) for item in OBJECTS]
        storage = MemoryStorage()
        registry = Registry(storage, selected_namespace)
        config = build_config(
            selected_namespace,
            sampling_enabled=sampling_enabled,
            profiling_enabled=profiling_enabled,
            objects=selected_objects,
        )
        source = DuckDBSource(connection, selected_objects)
        engine = SemanticEngine(
            config,
            registry=registry,
            source=source,
            llm=llm,
            enrichment_llm=enrichment_llm,
            relations_llm=relations_llm,
        )
        return cls(
            selected_namespace,
            connection,
            storage,
            registry,
            engine,
            tuple(dict(item) for item in selected_objects),
        )

    def sync(
        self,
        *,
        enrich: bool = False,
        relations: bool = True,
        recompile: bool = False,
        fail_fast: bool = False,
    ) -> dict[str, Any]:
        """Sync once, selecting supported arguments before calling the engine."""
        params = inspect.signature(self.engine.sync).parameters
        supports_fail_fast = "fail_fast" in params or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
        if fail_fast and not supports_fail_fast:
            raise TypeError("The installed SCE engine does not support fail_fast")
        kwargs = dict(publish=True, enrich=enrich, relations=relations, recompile=recompile)
        if supports_fail_fast:
            kwargs["fail_fast"] = fail_fast
        return self.engine.sync(**kwargs)

    def runtime(self, *, close_database: bool = False) -> dict[str, Any]:
        """Read published knowledge using storage only, optionally after DB close."""
        if close_database:
            self.connection.close()
        view = load_view(self.storage, self.namespace)
        tool = view.as_tool()
        index = tool()
        details: list[dict[str, Any]] = []
        keys = [item["key"] for item in self.objects]
        for offset in range(0, len(keys), 3):
            details.append(tool(objects=keys[offset : offset + 3]))
        return {"catalog_index": index, "object_details": details}

    def structural_snapshot(self) -> dict[str, Any] | None:
        snapshot = self.registry.load_active()
        if snapshot is None:
            return None
        return {
            "version": snapshot.version,
            "published_at": snapshot.published_at,
            "discovered_order": list(snapshot.discovered_order),
            "objects": {
                key: {
                    "key": obj.key,
                    "fqn": obj.fqn,
                    "object_type": obj.object_type,
                    "description": obj.description,
                    "hint": obj.hint,
                    "table_comment": obj.table_comment,
                    "columns": {
                        name: {
                            "name": col.name,
                            "data_type": col.data_type,
                            "nullable": col.nullable,
                            "comment": col.comment,
                        }
                        for name, col in obj.columns.items()
                    },
                    "ddl_canonical": obj.ddl_canonical,
                    "ddl_error": obj.ddl_error,
                    "dependencies": sorted(obj.dependencies),
                    "variant_keys": [
                        {
                            field: getattr(item, field)
                            for field in (
                                "column",
                                "discriminator",
                                "key",
                                "value_type",
                                "rows",
                                "present",
                                "status",
                            )
                        }
                        for item in obj.variant_keys
                    ],
                    "declared_constraints": obj.declared_constraints,
                    "fingerprint": obj.fingerprint,
                    "discovered_at": obj.discovered_at,
                }
                for key, obj in snapshot.objects.items()
            },
        }

    def semantic_catalog(self) -> dict[str, Any]:
        active = self.registry.read_active_pointer()
        return self.registry.load_semantic(active["version"]) if active else {}

    def close(self) -> None:
        self.connection.close()


def compile_catalog(
    *,
    llm: Any = None,
    enrichment_llm: Any = None,
    relations_llm: Any = None,
    sampling_enabled: bool = False,
    schema_fd_path: str | None = None,
    seed_fd_path: str | None = None,
    profiling_enabled: bool = False,
    namespace: str | None = None,
) -> dict[str, Any]:
    """Convenience compile; returns session so runtime uses the same storage."""
    session = CatalogSession.create(
        namespace=namespace,
        llm=llm,
        enrichment_llm=enrichment_llm,
        relations_llm=relations_llm,
        sampling_enabled=sampling_enabled,
        profiling_enabled=profiling_enabled,
        schema_fd_path=schema_fd_path,
        seed_fd_path=seed_fd_path,
    )
    report = session.sync(enrich=llm is not None or enrichment_llm is not None)
    return {
        "report": report,
        "runtime_index": session.runtime(),
        "structural": session.structural_snapshot(),
        "semantic": session.semantic_catalog(),
        "namespace": session.namespace,
        "session": session,
    }
