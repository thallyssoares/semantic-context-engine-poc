"""Bounded PoC experiments; live execution only occurs after explicit injection."""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from semantic_context_engine import (
    DeterministicFakeLLM,
    LangChainStructuredLLM,
)
from semantic_context_engine.errors import ProviderPermanentError

from sce_poc.compile_catalog import CatalogSession
from sce_poc.database import OBJECTS, compute_ground_truth
from sce_poc.evaluation import load_ground_truth, run_full_evaluation

# Pinned SCE 0.3.0 currently has at most four generation stages per object
# (taxonomy, families, synthesis, one grain correction), two attempts per
# stage, and one relationship stage. The app-owned budget is a second guard
# against a future SCE change increasing that documented bound silently.
SCE_MAX_ATTEMPTS_PER_STAGE = 2
LIVE_MAX_ADAPTER_INVOCATIONS = (
    len(OBJECTS) * 4 * SCE_MAX_ATTEMPTS_PER_STAGE + 1 * SCE_MAX_ATTEMPTS_PER_STAGE
)


class _RunInvocationBudget:
    def __init__(self, maximum: int) -> None:
        self.maximum = maximum
        self.used = 0

    def charge(self) -> None:
        if self.used >= self.maximum:
            raise ProviderPermanentError(
                "PoC structured-model invocation budget exhausted"
            )
        self.used += 1

    def evidence(self) -> dict[str, Any]:
        return {
            "max_sce_adapter_invocations": self.maximum,
            "used_sce_adapter_invocations": self.used,
            "remaining_sce_adapter_invocations": self.maximum - self.used,
            "object_count": len(OBJECTS),
            "max_sce_attempts_per_stage": SCE_MAX_ATTEMPTS_PER_STAGE,
            "transport_requests": "not bounded or observed by this adapter counter",
        }


class _BudgetedStructuredLLM:
    """Share one app-local adapter-invocation budget across model layers."""

    def __init__(self, adapter: Any, budget: _RunInvocationBudget) -> None:
        self._adapter = adapter
        self._budget = budget

    def __getattr__(self, name: str) -> Any:
        return getattr(self._adapter, name)

    def generate(self, stage, context, schema, *, timeout_seconds):
        self._budget.charge()
        return self._adapter.generate(
            stage, context, schema, timeout_seconds=timeout_seconds
        )


def _json_default(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, default=_json_default) + "\n", encoding="utf-8"
    )


def _safe_model(model: Any) -> Any:
    """Accept a StructuredLLM or wrap an already-instantiated BaseChatModel."""
    if model is None:
        return None
    try:
        from langchain_core.language_models.chat_models import BaseChatModel
    except ImportError:
        base_chat_model_type: type[Any] | None = None
    else:
        base_chat_model_type = BaseChatModel
    if base_chat_model_type is not None and isinstance(model, base_chat_model_type):
        return LangChainStructuredLLM(model)
    if callable(getattr(model, "generate", None)):
        return model
    try:
        return LangChainStructuredLLM(model)
    except ImportError as exc:
        raise RuntimeError(
            "Install the PoC live extra to use an instantiated LangChain model"
        ) from exc


def _is_deterministic_fake(model: Any) -> bool:
    return getattr(model, "provider_name", None) == "fake" or str(
        getattr(model, "model_name", "")
    ).startswith("deterministic-fake")


def _model_evidence(model: Any) -> dict[str, Any] | None:
    if model is None:
        return None
    return {
        "provider": getattr(model, "provider_name", None),
        "model": getattr(model, "model_name", type(model).__name__),
        "prompt_version": getattr(model, "prompt_version", None),
        "bridge_invocations": getattr(model, "request_count", None),
        "stage_calls": getattr(model, "stage_calls", None),
        "retries": getattr(model, "retry_count", None),
        "usage": getattr(model, "usage_totals", None),
        "reported_latency_seconds": getattr(model, "total_duration_seconds", None),
        "transport_requests": "unknown unless the consumer adapter reports them",
        "cost": "not estimated; provider pricing and actual usage may be unavailable",
    }


def _artifact_dir(experiment_id: str, root: Path | None = None) -> Path:
    return (root or Path("runs")) / experiment_id


def _dataset_digest() -> str:
    digest = hashlib.sha256()
    for name in ("schema.sql", "seed.sql"):
        path = Path(__file__).resolve().parents[2] / "data" / name
        if not path.is_file():
            from importlib.resources import files

            path = Path(str(files("sce_poc").joinpath("data", name)))
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _capture(
    session: CatalogSession,
    report: dict[str, Any],
    experiment_id: str,
    *,
    model: Any = None,
    root: Path | None = None,
    profiling: bool = False,
    sampling: bool = False,
    elapsed_seconds: float | None = None,
    overrides_applied: bool = False,
    request_budget: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out = _artifact_dir(experiment_id, root)
    sql_actual = compute_ground_truth(session.connection)
    structural = session.structural_snapshot()
    semantic = session.semantic_catalog()
    # E08: close the DuckDB connection before any runtime call.
    runtime = session.runtime(close_database=True)
    evaluation = run_full_evaluation(
        sql_actual,
        structural,
        semantic,
        load_ground_truth(),
        report=report,
        overrides_applied=overrides_applied,
    )
    try:
        sce_version = version("semantic-context-engine")
    except PackageNotFoundError:
        sce_version = "unknown"
    config = {
        "experiment_id": experiment_id,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "sce_version": sce_version,
        "sce_commit": "52bef8ad2e00f1730b0b6d13c812005252a6dc73",
        "provider_model": model if isinstance(model, dict) else _model_evidence(model),
        "dataset_revision": load_ground_truth().get("dataset_revision"),
        "dataset_sha256": _dataset_digest(),
        "sampling_enabled": sampling,
        "profiling_enabled": profiling,
        "sampling_policy": session.engine.config.sampling,
        "profiling_policy": session.engine.config.profiling,
        "elapsed_seconds": elapsed_seconds,
        "request_budget": request_budget,
        "cost": "unknown/not estimated"
        if model is not None
        else "not applicable (no model)",
    }
    _write(out / "experiment_config.json", config)
    _write(out / "structural.json", structural)
    _write(out / "semantic.json", semantic)
    _write(out / "runtime_index.json", runtime.get("catalog_index"))
    _write(out / "runtime_details.json", runtime.get("object_details"))
    _write(out / "compilation_report.json", report)
    _write(out / "evaluation_results.json", evaluation)
    return {
        "experiment_id": experiment_id,
        "report": report,
        "evaluation": evaluation,
        "runtime": runtime,
        "artifacts": str(out),
        "namespace": session.namespace,
    }


def experiment_e01_deterministic_baseline(root: Path | None = None) -> dict[str, Any]:
    session = CatalogSession.create(namespace="poc_e01")
    started = time.perf_counter()
    try:
        report = session.sync(enrich=False, relations=True)
        return _capture(
            session,
            report,
            "e01-deterministic-baseline",
            root=root,
            elapsed_seconds=time.perf_counter() - started,
        )
    finally:
        session.close()


def run_live_demo(
    llm: Any,
    *,
    enrichment_llm: Any = None,
    relations_llm: Any = None,
    sampling_enabled: bool = False,
    live_authorized: bool = False,
    namespace: str = "poc_byol",
    experiment_id: str = "e02-metadata-only-live",
    comparison_label: str | None = None,
    max_adapter_invocations: int = LIVE_MAX_ADAPTER_INVOCATIONS,
    root: Path | None = None,
) -> dict[str, Any]:
    """Run against caller-owned, pre-instantiated model(s); no factory or env routing."""
    if llm is None and enrichment_llm is None:
        raise ValueError(
            "Pass an already-instantiated StructuredLLM or LangChain BaseChatModel"
        )
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", experiment_id):
        raise ValueError("experiment_id must be a short path-safe identifier")
    if (
        isinstance(max_adapter_invocations, bool)
        or not isinstance(max_adapter_invocations, int)
        or not 1 <= max_adapter_invocations <= LIVE_MAX_ADAPTER_INVOCATIONS
    ):
        raise ValueError(
            "max_adapter_invocations must be an integer from 1 to "
            f"{LIVE_MAX_ADAPTER_INVOCATIONS}"
        )
    selected_llm = _safe_model(llm)
    selected_enrichment = _safe_model(enrichment_llm)
    selected_relations = _safe_model(relations_llm)
    invocation_budget = _RunInvocationBudget(max_adapter_invocations)
    selected_llm = (
        _BudgetedStructuredLLM(selected_llm, invocation_budget)
        if selected_llm is not None
        else None
    )
    selected_enrichment = (
        _BudgetedStructuredLLM(selected_enrichment, invocation_budget)
        if selected_enrichment is not None
        else None
    )
    selected_relations = (
        _BudgetedStructuredLLM(selected_relations, invocation_budget)
        if selected_relations is not None
        else None
    )
    selected_models = [
        model
        for model in (selected_llm, selected_enrichment, selected_relations)
        if model
    ]
    if not live_authorized and any(
        not _is_deterministic_fake(model) for model in selected_models
    ):
        raise PermissionError(
            "live_authorized=True is required for a non-test model after separate maintainer approval"
        )
    session = CatalogSession.create(
        namespace=namespace,
        llm=selected_llm,
        enrichment_llm=selected_enrichment,
        relations_llm=selected_relations,
        sampling_enabled=sampling_enabled,
    )
    started = time.perf_counter()
    try:
        report = session.sync(enrich=True, relations=True)
        # If both layers share one adapter, record it once; otherwise retain
        # separate route identities without claiming provider transport counts.
        model_evidence = {
            "comparison_label": comparison_label,
            "shared": _model_evidence(selected_llm),
            "enrichment": _model_evidence(selected_enrichment),
            "relations": _model_evidence(selected_relations),
        }
        result = _capture(
            session,
            report,
            experiment_id,
            root=root,
            model=model_evidence,
            sampling=sampling_enabled,
            elapsed_seconds=time.perf_counter() - started,
            request_budget=invocation_budget.evidence(),
        )
        result["request_budget"] = invocation_budget.evidence()
        result["live_provider_executed"] = any(
            not _is_deterministic_fake(model) for model in selected_models
        )
        result["model_executed"] = True
        return result
    finally:
        session.close()


def experiment_e02_deterministic_fake(root: Path | None = None) -> dict[str, Any]:
    """Offline BYOL control; this does not count as a real provider experiment."""
    model = DeterministicFakeLLM()
    session = CatalogSession.create(namespace="poc_e02_fake", llm=model)
    started = time.perf_counter()
    try:
        report = session.sync(enrich=True, relations=True)
        result = _capture(
            session,
            report,
            "e02-deterministic-fake-control",
            root=root,
            model=model,
            elapsed_seconds=time.perf_counter() - started,
        )
        result["live_provider_executed"] = False
        result["model_calls"] = list(model.calls)
        return result
    finally:
        session.close()


def experiment_e03_statistical_profiling(root: Path | None = None) -> dict[str, Any]:
    model = DeterministicFakeLLM()
    session = CatalogSession.create(
        namespace="poc_e03", llm=model, profiling_enabled=True
    )
    started = time.perf_counter()
    try:
        report = session.sync(enrich=True, relations=True)
        result = _capture(
            session,
            report,
            "e03-statistical-profiling",
            root=root,
            model=model,
            profiling=True,
            elapsed_seconds=time.perf_counter() - started,
        )
        result["profile_report"] = report.get("enrichment", {}).get("profiling")
        result["semantic_improvement_claim"] = (
            "not established by deterministic fake model"
        )
        return result
    finally:
        session.close()


def experiment_e04_approved_sampling(root: Path | None = None) -> dict[str, Any]:
    """Use only the allowlisted synthetic fixture values and a deterministic fake."""
    model = DeterministicFakeLLM()
    session = CatalogSession.create(
        namespace="poc_e04", llm=model, sampling_enabled=True
    )
    started = time.perf_counter()
    try:
        report = session.sync(enrich=True, relations=True)
        result = _capture(
            session,
            report,
            "e04-approved-sampling",
            root=root,
            model=model,
            sampling=True,
            elapsed_seconds=time.perf_counter() - started,
        )
        enrichment = report.get("enrichment", {})
        result["sampling_report"] = enrichment.get("sampling")
        result["sampling_queries"] = enrichment.get("sampling_queries")
        result["semantic_improvement_claim"] = (
            "not established by deterministic fake model"
        )
        return result
    finally:
        session.close()


def experiment_e05_incremental_compilation(root: Path | None = None) -> dict[str, Any]:
    model = DeterministicFakeLLM()
    session = CatalogSession.create(namespace="poc_e05", llm=model)
    out = _artifact_dir("e05-incremental-compilation", root)
    out.mkdir(parents=True, exist_ok=True)
    try:
        before_calls = len(model.calls)
        first = session.sync(enrich=True, relations=True)
        first_calls = len(model.calls) - before_calls
        first_semantic = session.semantic_catalog()
        first_calls_total = len(model.calls)
        unchanged = session.sync(enrich=True, relations=True)
        unchanged_calls = len(model.calls) - first_calls_total
        unchanged_semantic = session.semantic_catalog()
        session.connection.execute("ALTER TABLE sales ADD COLUMN return_reason VARCHAR")
        changed = session.sync(enrich=True, relations=True)
        changed_semantic = session.semantic_catalog()
        changed_structural = session.structural_snapshot() or {}
        preserved = all(
            first_semantic.get("entities", {}).get(key)
            == changed_semantic.get("entities", {}).get(key)
            for key in (
                "stores",
                "monthly_targets",
                "products",
                "events",
                "daily_inventory",
            )
        )
        evidence = {
            "initial_status": first.get("status"),
            "unchanged_status": unchanged.get("status"),
            "changed_status": changed.get("status"),
            "initial_model_stage_calls": first_calls,
            "unchanged_model_stage_calls": unchanged_calls,
            "unchanged_active_version_equals_initial": (
                first.get("version") == unchanged.get("version")
                if "version" in first and "version" in unchanged
                else unchanged.get("status") == "no_changes"
            ),
            "unchanged_semantic_catalog_identical": first_semantic
            == unchanged_semantic,
            "unaffected_semantic_entities_preserved": preserved,
            "changed_sales_columns": sorted(
                changed_structural.get("objects", {})
                .get("sales", {})
                .get("columns", {})
            ),
            "relationship_query_counts": {
                "initial_aggregate_queries": first.get("relations", {}).get(
                    "aggregate_queries", 0
                ),
                "unchanged_aggregate_queries": unchanged.get("relations", {}).get(
                    "aggregate_queries", 0
                ),
                "changed_aggregate_queries": changed.get("relations", {}).get(
                    "aggregate_queries", 0
                ),
            },
        }
        _write(out / "first_run.json", first)
        _write(out / "unchanged_run.json", unchanged)
        _write(out / "changed_run.json", changed)
        _write(out / "incremental_evidence.json", evidence)
        passed = (
            unchanged.get("status") == "no_changes"
            and unchanged_calls == 0
            and preserved
            and changed.get("status") in {"published", "no_changes"}
        )
        return {"passed": passed, "evidence": evidence, "artifacts": str(out)}
    finally:
        session.close()


def prepare_wide_object(
    column_count: int = 250, root: Path | None = None
) -> dict[str, Any]:
    if column_count < 250:
        raise ValueError("The wide-object fixture requires at least 250 columns")
    model = DeterministicFakeLLM(
        responses={
            "synthesis": {
                "grain": ["field_000"],
                "time_column": None,
                "limitations": ["wide-object completeness control"],
            }
        }
    )

    def create_wide_table(connection: Any) -> None:
        columns = [f'"field_{index:03d}" VARCHAR' for index in range(column_count)]
        connection.execute(f"CREATE TABLE wide_table ({', '.join(columns)})")

    session = CatalogSession.create(
        namespace="poc_e07",
        llm=model,
        objects=[{"key": "wide_table", "fqn": "wide_table"}],
        setup=create_wide_table,
    )
    try:
        report = session.sync(enrich=True, relations=False)
        snapshot = session.structural_snapshot() or {}
        seen = len(snapshot.get("objects", {}).get("wide_table", {}).get("columns", {}))
        semantic = session.semantic_catalog()
        classified = len(
            semantic.get("entities", {}).get("wide_table", {}).get("columns", [])
        )
        result = {
            "expected_columns": column_count,
            "structurally_discovered_columns": seen,
            "classified_columns": classified,
            "missing_columns": max(column_count - classified, 0),
            "report_status": report.get("status"),
            "fake_model_stage_calls": len(model.calls),
            "provider_calls": 0,
            "usage_tokens": None,
            "latency_seconds": None,
            "note": "deterministic fake-model completeness control; not live-model evidence",
        }
        out = _artifact_dir("e07-wide-object", root)
        _write(out / "wide_object_result.json", result)
        _write(out / "structural.json", snapshot)
        _write(out / "semantic.json", semantic)
        _write(out / "compilation_report.json", report)
        result["artifacts"] = str(out)
        return result
    finally:
        session.close()


def compare_models(
    models: list[tuple[str, Any]],
    *,
    live_authorized: bool = False,
    root: Path | None = None,
) -> list[dict[str, Any]]:
    """Opt-in caller-controlled comparisons; each model gets isolated storage."""
    results = []
    for index, (label, model) in enumerate(models):
        slug = "".join(c for c in label.lower() if c.isalnum())[:12] or "model"
        label_digest = hashlib.sha256(f"{index}:{label}".encode()).hexdigest()[:8]
        namespace = f"poc_compare_{slug}_{label_digest}"
        result = run_live_demo(
            model,
            namespace=namespace,
            experiment_id=f"e06-model-comparison-{slug}-{label_digest}",
            comparison_label=label,
            root=root,
            live_authorized=live_authorized,
        )
        result["comparison_label"] = label
        results.append(result)
    return results


def experiment_human_override_precedence(
    root: Path | None = None,
) -> dict[str, Any]:
    """Verify a synthetic human formula override wins in runtime guidance."""
    model = DeterministicFakeLLM()
    session = CatalogSession.create(namespace="poc_override_precedence", llm=model)
    session.registry.save_overrides(
        {
            "schema_version": 1,
            "relationships": [],
            "objects": {
                "sales": {
                    "columns": {
                        "average_ticket": {
                            "role": "non_additive_measure",
                            "formula": {
                                "recompute_from": ["revenue", "orders"],
                                "aggregation": "ratio_of_sums",
                            },
                        }
                    }
                }
            },
            "reviewer": "synthetic-fixture-review",
        }
    )
    started = time.perf_counter()
    try:
        report = session.sync(enrich=True, relations=True)
        result = _capture(
            session,
            report,
            "override-precedence-control",
            root=root,
            model=model,
            elapsed_seconds=time.perf_counter() - started,
            overrides_applied=True,
        )
        checks = result["evaluation"]["catalog_evaluation"]["checks"]
        result["passed"] = (
            report.get("status") == "published"
            and checks["human_override_precedence"]["status"] == "pass"
        )
        return result
    finally:
        session.close()
