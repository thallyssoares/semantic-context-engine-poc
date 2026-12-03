from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

import pytest
from semantic_context_engine import DeterministicFakeLLM
from semantic_context_engine.errors import (
    ProviderPermanentError,
    ProviderTransientError,
)

from sce_poc import evaluation as evaluation_module
from sce_poc.compile_catalog import build_config
from sce_poc.database import OBJECTS, compute_ground_truth, get_connection
from sce_poc.evaluation import (
    evaluate_catalog,
    evaluate_relationships,
    load_ground_truth,
    reevaluate_artifacts,
)
from sce_poc.experiments import (
    E02_FREE_REQUEST_INTERVAL_SECONDS,
    E02_NVIDIA_FULL_FIXTURE_MAX_ADAPTER_INVOCATIONS,
    E02_NVIDIA_MAX_OUTPUT_TOKENS,
    E02_NVIDIA_SINGLE_OBJECT_KEY,
    E02_NVIDIA_SINGLE_OBJECT_MAX_ADAPTER_INVOCATIONS,
    E02_OPENROUTER_MODEL_ID,
    LIVE_MAX_ADAPTER_INVOCATIONS,
    LIVE_MAX_INPUT_PAYLOAD_BYTES,
    LIVE_MAX_MODEL_RUN_SECONDS,
    LIVE_MAX_MODEL_TIMEOUT_SECONDS,
    LIVE_MAX_OUTPUT_PAYLOAD_BYTES,
    _BudgetedStructuredLLM,
    _minimum_interval_for_models,
    _RunInvocationBudget,
    compare_models,
    experiment_e01_deterministic_baseline,
    experiment_e02_deterministic_fake,
    experiment_e03_statistical_profiling,
    experiment_e04_approved_sampling,
    experiment_e05_incremental_compilation,
    experiment_human_override_precedence,
    prepare_wide_object,
    run_e02_nvidia_full_fixture,
    run_e02_nvidia_single_object,
    run_live_demo,
)


def test_synthetic_reference_values_are_reproduced_by_sql() -> None:
    connection = get_connection()
    try:
        actual = compute_ground_truth(connection)
    finally:
        connection.close()
    expected = load_ground_truth()
    assert actual["sales_row_count"] == expected["sales_row_count"] == 4
    assert actual["distinct_day_store_product_combinations"] == 3
    assert actual["distinct_day_store_product_channel_combinations"] == 4
    assert actual["revenue"] == Decimal(400)
    assert actual["orders"] == 12
    assert abs(actual["correct_average_ticket"] - Decimal(400) / Decimal(12)) < Decimal(
        "1e-12"
    )
    assert actual["incorrect_mean_of_ticket_values"] == Decimal(40)
    assert actual["monthly_target_total"] == Decimal(400)
    assert actual["incorrect_naive_joined_target_total"] == Decimal(700)
    assert actual["correct_preaggregated_joined_target_total"] == Decimal(400)
    assert actual["gross_revenue_coverage_web"] == "2/2"
    assert actual["gross_revenue_coverage_store"] == "0/2"
    assert actual["daily_inventory_grain_rows"] == 4


def test_formula_evaluation_distinguishes_uncertainty_from_wrong_semantics() -> None:
    truth = load_ground_truth()
    expected_columns = truth["object_columns"]["sales"]
    structural = {
        "objects": {
            "sales": {
                "columns": {name: {"data_type": "VARCHAR"} for name in expected_columns}
            }
        }
    }
    semantic = {
        "entities": {
            "sales": {
                "grain": truth["expected_grains"]["sales"],
                "time_column": "day",
                "hierarchies": [],
                "columns": [
                    {
                        "name": name,
                        "role": truth["expected_column_roles"]["sales"].get(
                            name, "dimension"
                        ),
                        "recompute_from": ["revenue", "orders"]
                        if name == "average_ticket"
                        else [],
                        "recompute_candidates": [],
                        "formula_choice_status": "unverified",
                    }
                    for name in expected_columns
                ],
            }
        }
    }
    result = evaluate_catalog(
        structural,
        semantic,
        _truth_for_sales_only(truth),
    )
    formula = result["checks"]["formula_operands_and_aggregation_safety"]
    assert formula["status"] == "partial"
    assert formula["confirmed_mismatches"] == {}
    assert formula["uncertainties"]["sales.average_ticket"] == {
        "choice_status": "unverified",
        "aggregation_operator_recorded": False,
    }

    semantic["entities"]["sales"]["columns"][-1]["recompute_from"] = ["revenue"]
    failed = evaluate_catalog(
        structural,
        semantic,
        _truth_for_sales_only(truth),
    )["checks"]["formula_operands_and_aggregation_safety"]
    assert failed["status"] == "fail"
    assert failed["confirmed_mismatches"]["sales.average_ticket"][
        "actual_operands"
    ] == ["revenue"]


def _truth_for_sales_only(truth: dict) -> dict:
    scoped = dict(truth)
    for key in (
        "object_columns",
        "expected_grains",
        "expected_time_columns",
        "expected_column_roles",
        "expected_formulas",
        "expected_hierarchies",
    ):
        scoped[key] = (
            {"sales": truth[key]["sales"]}
            if key in truth and "sales" in truth[key]
            else {}
        )
    return scoped


def test_e01_publishes_and_runtime_works_after_source_close(tmp_path: Path) -> None:
    result = experiment_e01_deterministic_baseline(tmp_path)
    report = result["report"]
    assert report["status"] == "published"
    assert set(report["added"]) == {
        "sales",
        "stores",
        "monthly_targets",
        "events",
        "products",
        "daily_inventory",
    }
    assert report["relations"]["aggregate_queries"] > 0
    assert result["runtime"]["catalog_index"]["status"] == "fresh"
    index = result["runtime"]["catalog_index"]["data"]
    assert {item["chave"] for item in index} == {
        "sales",
        "stores",
        "monthly_targets",
        "events",
        "products",
        "daily_inventory",
    }
    assert len(result["runtime"]["object_details"]) == 2
    experiment_config = json.loads(
        (Path(result["artifacts"]) / "experiment_config.json").read_text()
    )
    assert experiment_config["sce_commit"] in {
        "2a2d0131cebaf3efdaa2821eec67a9839cfe4afe",
        "37bc47966ec524c8f81dbe252a9a5f093093637d",
    }
    assert result["evaluation"]["sql_ground_truth"]["status"] == "pass"
    provenance = result["evaluation"]["evaluation_provenance"]
    evaluator_path = Path(evaluation_module.__file__)
    assert (
        provenance["evaluator_code_sha256"]
        == hashlib.sha256(evaluator_path.read_bytes()).hexdigest()
    )
    assert "compilation_report.json" in provenance["source_artifacts"]
    assert (
        provenance["ground_truth_sha256"]
        == hashlib.sha256(
            Path(provenance["ground_truth_reference"]).read_bytes()
        ).hexdigest()
    )
    relationship_checks = result["evaluation"]["catalog_evaluation"]["checks"]
    assert (
        relationship_checks["relationship_keys_direction_coverage_and_fanout"]["status"]
        == "partial"
    )
    unsafe = relationship_checks["unsafe_aggregation_recommendations"]
    assert unsafe["status"] == "pass"
    assert any(
        candidate["target_fanout"] == 2.0
        for candidate in unsafe["known_unsafe_candidates"]
    )
    confusion = relationship_checks["relationship_discovery_confusion"]
    assert confusion["status"] == "partial"
    assert confusion["true_positives"] == 1
    assert confusion["false_negatives"] == 0
    assert confusion["unresolved_expected_count"] == 4
    assert confusion["true_negatives"] == 1
    assert confusion["false_positives"] == 0
    assert (
        relationship_checks["relationship_keys_direction_coverage_and_fanout"][
            "directional_metric_differences"
        ]
        == []
    )
    assert relationship_checks["relationship_keys_direction_coverage_and_fanout"][
        "unresolved_directional_metric_checks"
    ]
    report_with_unreviewed = deepcopy(report)
    report_with_unreviewed["relations"]["items"].append(
        {
            "source": "events",
            "target": "products",
            "source_keys": ["event_id"],
            "target_keys": ["product_id"],
            "type": "join",
            "verdict": "accepted",
            "metrics": {},
        }
    )
    unreviewed_checks = evaluate_relationships(
        report_with_unreviewed, load_ground_truth()
    )
    assert unreviewed_checks["relationship_discovery_confusion"]["status"] == "partial"
    assert (
        unreviewed_checks["relationship_keys_direction_coverage_and_fanout"]["status"]
        == "partial"
    )
    assert (tmp_path / "e01-deterministic-baseline" / "semantic.json").exists()


def test_fake_model_is_consumer_injected_and_proposals_are_not_verified(
    tmp_path: Path,
) -> None:
    result = experiment_e02_deterministic_fake(tmp_path)
    assert result["live_provider_executed"] is False
    assert result["report"]["status"] == "published"
    assert result["model_calls"]
    assert (
        result["evaluation"]["catalog_evaluation"]["model_proposals_are_verified"]
        is False
    )
    checks = result["evaluation"]["catalog_evaluation"]["checks"]
    assert checks["column_roles"]["status"] == "fail"
    assert (
        checks["column_roles"]["differences"]["sales.average_ticket"]["actual"]
        == "additive_measure"
    )
    assert checks["hierarchy_validity"]["status"] == "fail"
    # The fake's candidates do not carry transformation evidence, so the
    # evaluator must preserve uncertainty instead of claiming full coverage.
    assert checks["relationship_discovery_confusion"]["status"] == "partial"
    assert checks["relationship_discovery_confusion"]["unresolved_expected_count"] > 0
    formula = checks["formula_operands_and_aggregation_safety"]
    assert formula["status"] == "fail"
    assert formula["differences"]["sales.average_ticket"]["actual_operands"] == []


def test_run_live_requires_an_injected_model_and_accepts_layer_models(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="already-instantiated"):
        run_live_demo(None, root=tmp_path)
    enrichment = DeterministicFakeLLM()
    relations = DeterministicFakeLLM()
    result = run_live_demo(
        None,
        enrichment_llm=enrichment,
        relations_llm=relations,
        namespace="poc_test_byol_separate",
        root=tmp_path,
    )
    assert result["report"]["status"] == "published"
    assert enrichment.calls
    assert relations.calls


def test_live_demo_enforces_shared_adapter_invocation_budget(tmp_path: Path) -> None:
    model = DeterministicFakeLLM()
    result = run_live_demo(
        model,
        namespace="poc_test_request_budget",
        max_adapter_invocations=1,
        root=tmp_path,
    )
    assert result["report"]["status"] == "failed"
    assert len(model.calls) == 1
    assert result["request_budget"] == {
        "max_sce_adapter_invocations": 1,
        "used_sce_adapter_invocations": 1,
        "remaining_sce_adapter_invocations": 0,
        "object_count": 6,
        "max_sce_attempts_per_stage": 2,
        "max_input_payload_bytes_per_invocation": LIVE_MAX_INPUT_PAYLOAD_BYTES,
        "max_accepted_output_payload_bytes_per_invocation": LIVE_MAX_OUTPUT_PAYLOAD_BYTES,
        "max_timeout_passed_to_adapter_seconds": LIVE_MAX_MODEL_TIMEOUT_SECONDS,
        "max_model_run_wall_seconds": LIVE_MAX_MODEL_RUN_SECONDS,
        "minimum_seconds_between_adapter_invocations": 0.0,
        "elapsed_model_run_wall_seconds": result["request_budget"][
            "elapsed_model_run_wall_seconds"
        ],
        "used_input_payload_bytes": result["request_budget"][
            "used_input_payload_bytes"
        ],
        "max_observed_input_payload_bytes": result["request_budget"][
            "max_observed_input_payload_bytes"
        ],
        "rejected_oversize_payloads": 0,
        "rejected_oversize_outputs": 0,
        "aborted_after_adapter_error": False,
        "safe_adapter_failures": [],
        "transport_requests": "bounded only if the injected model honors its client limits",
    }
    config = json.loads(
        (tmp_path / "e02-metadata-only-live" / "experiment_config.json").read_text()
    )
    assert config["request_budget"]["max_sce_adapter_invocations"] == 1


def test_e02_nvidia_single_object_runs_scoped_offline_and_records_limits(
    tmp_path: Path,
) -> None:
    model = DeterministicFakeLLM()
    result = run_e02_nvidia_single_object(model, root=tmp_path)

    assert result["report"]["status"] == "published"
    assert result["live_provider_executed"] is False
    assert result["evaluation"]["sql_ground_truth"]["status"] == "pass"
    assert result["request_budget"]["object_count"] == 1
    assert (
        result["request_budget"]["max_sce_adapter_invocations"]
        == E02_NVIDIA_SINGLE_OBJECT_MAX_ADAPTER_INVOCATIONS
    )
    assert result["request_budget"]["used_sce_adapter_invocations"] <= 8
    assert result["runtime"]["catalog_index"]["status"] == "fresh"
    runtime_keys = {
        item["chave"]
        for batch in result["runtime"]["object_details"]
        for item in batch.get("data", {}).get("objetos", [])
    }
    assert runtime_keys == {E02_NVIDIA_SINGLE_OBJECT_KEY}
    assert {item["chave"] for item in result["runtime"]["catalog_index"]["data"]} == {
        E02_NVIDIA_SINGLE_OBJECT_KEY
    }

    config = json.loads(
        (tmp_path / "e02-nvidia-single-object" / "experiment_config.json").read_text()
    )
    assert config["object_scope"] == [E02_NVIDIA_SINGLE_OBJECT_KEY]
    assert config["fail_fast"] is True
    assert config["relations_enabled"] is False
    assert config["sampling_enabled"] is False
    assert config["configured_max_output_tokens"] == E02_NVIDIA_MAX_OUTPUT_TOKENS


def test_e02_nvidia_full_fixture_prepares_all_objects_and_relations_offline(
    tmp_path: Path,
) -> None:
    model = DeterministicFakeLLM()
    result = run_e02_nvidia_full_fixture(model, root=tmp_path)

    expected_keys = {item["key"] for item in OBJECTS}
    assert result["report"]["status"] == "published"
    assert result["live_provider_executed"] is False
    assert result["evaluation"]["sql_ground_truth"]["status"] == "pass"
    assert result["request_budget"]["object_count"] == len(expected_keys) == 6
    assert (
        result["request_budget"]["max_sce_adapter_invocations"]
        == E02_NVIDIA_FULL_FIXTURE_MAX_ADAPTER_INVOCATIONS
    )
    assert result["report"]["relations"]["aggregate_queries"] > 0
    runtime_keys = {
        item["chave"] for item in result["runtime"]["catalog_index"]["data"]
    }
    assert runtime_keys == expected_keys

    config = json.loads(
        (tmp_path / "e02-nvidia-six-object" / "experiment_config.json").read_text()
    )
    assert set(config["object_scope"]) == expected_keys
    assert config["fail_fast"] is True
    assert config["relations_enabled"] is True
    assert config["sampling_enabled"] is False
    assert config["profiling_enabled"] is False
    assert config["configured_max_output_tokens"] == E02_NVIDIA_MAX_OUTPUT_TOKENS
    assert config["request_budget"]["max_sce_adapter_invocations"] == 50


def test_e02_nvidia_full_fixture_allows_isolated_1024_token_comparison(
    tmp_path: Path,
) -> None:
    configs = []
    for label, token_cap in (("baseline-512", 512), ("candidate-1024", 1024)):
        result = run_e02_nvidia_full_fixture(
            DeterministicFakeLLM(),
            root=tmp_path / label,
            max_output_tokens=token_cap,
        )
        assert result["report"]["status"] == "published"
        assert result["live_provider_executed"] is False
        assert result["evaluation"]["sql_ground_truth"]["status"] == "pass"
        configs.append(
            json.loads(
                (
                    tmp_path
                    / label
                    / "e02-nvidia-six-object"
                    / "experiment_config.json"
                ).read_text()
            )
        )

    baseline, candidate = configs
    assert set(candidate["object_scope"]) == {item["key"] for item in OBJECTS}
    assert baseline["configured_max_output_tokens"] == 512
    assert candidate["configured_max_output_tokens"] == 1024
    assert candidate["fail_fast"] is True
    assert candidate["relations_enabled"] is True
    assert candidate["sampling_enabled"] is False
    assert candidate["profiling_enabled"] is False
    assert candidate["request_budget"]["max_sce_adapter_invocations"] == 50

    for config in configs:
        config.pop("recorded_at_utc", None)
        config.pop("elapsed_seconds", None)
        config["request_budget"].pop("elapsed_model_run_wall_seconds", None)
    assert {
        key: value
        for key, value in baseline.items()
        if key != "configured_max_output_tokens"
    } == {
        key: value
        for key, value in candidate.items()
        if key != "configured_max_output_tokens"
    }


def test_e02_nvidia_single_object_stops_after_first_offline_model_error(
    tmp_path: Path,
) -> None:
    class BrokenFake:
        provider_name = "fake"
        model_name = "deterministic-fake-e02-error"
        calls = 0

        def generate(self, stage, context, schema, *, timeout_seconds):
            self.calls += 1
            raise RuntimeError("synthetic sensitive marker must never be serialized")

    model = BrokenFake()
    result = run_e02_nvidia_single_object(model, root=tmp_path)
    assert result["report"]["status"] == "failed"
    assert result["live_provider_executed"] is False
    assert model.calls == 1
    assert result["request_budget"]["used_sce_adapter_invocations"] == 1
    assert result["request_budget"]["aborted_after_adapter_error"] is True
    assert result["request_budget"]["safe_adapter_failures"][0]["stage"] == "taxonomy"
    assert result["request_budget"]["safe_adapter_failures"][0]["category"] == (
        "transport_or_model_error"
    )
    for path in (tmp_path / "e02-nvidia-single-object").glob("*.json"):
        assert "synthetic sensitive marker" not in path.read_text()


def test_model_input_payload_limit_accepts_exact_boundary_and_rejects_over() -> None:
    class Recorder:
        def __init__(self):
            self.calls = 0

        def generate(self, stage, context, schema, *, timeout_seconds):
            self.calls += 1
            return {"ok": True}

    def size_for(text):
        return len(
            json.dumps(
                {"stage": "s", "context": {"x": text}, "schema": {}},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )

    exact_text = "x" * (LIVE_MAX_INPUT_PAYLOAD_BYTES - size_for(""))
    assert size_for(exact_text) == LIVE_MAX_INPUT_PAYLOAD_BYTES
    accepted_adapter = Recorder()
    accepted_budget = _RunInvocationBudget(1)
    accepted = _BudgetedStructuredLLM(accepted_adapter, accepted_budget)
    assert accepted.generate("s", {"x": exact_text}, {}, timeout_seconds=30) == {
        "ok": True
    }
    assert accepted_adapter.calls == 1
    assert (
        accepted_budget.evidence()["used_input_payload_bytes"]
        == LIVE_MAX_INPUT_PAYLOAD_BYTES
    )

    rejected_adapter = Recorder()
    rejected_budget = _RunInvocationBudget(1)
    rejected = _BudgetedStructuredLLM(rejected_adapter, rejected_budget)
    with pytest.raises(ProviderPermanentError, match="65536-byte"):
        rejected.generate("s", {"x": exact_text + "x"}, {}, timeout_seconds=30)
    assert rejected_adapter.calls == 0
    assert rejected_budget.evidence()["used_sce_adapter_invocations"] == 0
    assert rejected_budget.evidence()["rejected_oversize_payloads"] == 1


def test_output_acceptance_limit_and_timeout_are_enforced_locally() -> None:
    class Recorder:
        def __init__(self, response):
            self.calls = 0
            self.timeout = None
            self.response = response

        def generate(self, stage, context, schema, *, timeout_seconds):
            self.calls += 1
            self.timeout = timeout_seconds
            return self.response

    model = Recorder({"ok": True})
    budget = _RunInvocationBudget(2)
    wrapper = _BudgetedStructuredLLM(model, budget)
    assert wrapper.generate("s", {}, {}, timeout_seconds=90) == {"ok": True}
    assert model.timeout == LIVE_MAX_MODEL_TIMEOUT_SECONDS

    oversized_model = Recorder({"text": "x" * LIVE_MAX_OUTPUT_PAYLOAD_BYTES})
    oversized_budget = _RunInvocationBudget(2)
    oversized_wrapper = _BudgetedStructuredLLM(oversized_model, oversized_budget)
    with pytest.raises(ProviderPermanentError, match="16384-byte"):
        oversized_wrapper.generate("s", {}, {}, timeout_seconds=30)
    with pytest.raises(ProviderPermanentError, match="earlier adapter failure"):
        oversized_wrapper.generate("s", {}, {}, timeout_seconds=30)
    assert oversized_model.calls == 1
    assert oversized_budget.evidence()["rejected_oversize_outputs"] == 1

    expired_model = Recorder({"ok": True})
    expired_budget = _RunInvocationBudget(1)
    expired_budget.started_at -= 301
    expired_wrapper = _BudgetedStructuredLLM(expired_model, expired_budget)
    with pytest.raises(ProviderPermanentError, match="wall-time budget"):
        expired_wrapper.generate("s", {}, {}, timeout_seconds=30)
    assert expired_model.calls == 0


def test_e02_free_route_uses_provider_rate_limit_spacing(monkeypatch) -> None:
    now = [100.0]
    delays = []
    monkeypatch.setattr("sce_poc.experiments.time.monotonic", lambda: now[0])

    def sleep(seconds: float) -> None:
        delays.append(seconds)
        now[0] += seconds

    monkeypatch.setattr("sce_poc.experiments.time.sleep", sleep)
    budget = _RunInvocationBudget(
        3,
        minimum_invocation_interval_seconds=E02_FREE_REQUEST_INTERVAL_SECONDS,
    )
    budget.charge("one", {}, {})
    now[0] += 0.5
    budget.charge("two", {}, {})
    assert delays == pytest.approx([2.6])
    assert budget.evidence()["minimum_seconds_between_adapter_invocations"] == 3.1

    free_model = DeterministicFakeLLM()
    free_model.model_name = E02_OPENROUTER_MODEL_ID
    assert _minimum_interval_for_models((free_model, None)) == 3.1
    regular_model = DeterministicFakeLLM()
    assert _minimum_interval_for_models((regular_model, None)) == 0.0


@pytest.mark.parametrize("error_type", [ProviderTransientError, ProviderPermanentError])
def test_live_adapter_failure_stops_future_calls_and_redacts_exception(
    tmp_path: Path, error_type: type[Exception]
) -> None:
    marker = "PRIVATE_PROVIDER_RESPONSE_SENTINEL"

    class FailingModel:
        provider_name = "synthetic-test"
        model_name = "synthetic-failure"

        def __init__(self):
            self.calls = 0

        def generate(self, stage, context, schema, *, timeout_seconds):
            self.calls += 1
            raise error_type(marker)

    model = FailingModel()
    result = run_live_demo(
        model,
        live_authorized=True,
        namespace="poc_test_fail_closed_model",
        root=tmp_path,
    )
    assert model.calls == 1
    assert result["request_budget"]["aborted_after_adapter_error"] is True
    assert result["request_budget"]["used_sce_adapter_invocations"] == 1
    artifact_text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (tmp_path / "e02-metadata-only-live").glob("*.json")
    )
    assert marker not in artifact_text


@pytest.mark.parametrize("value", [True, 0, -1, LIVE_MAX_ADAPTER_INVOCATIONS + 1, 1.5])
def test_live_invocation_budget_rejects_invalid_values(
    tmp_path: Path, value: object
) -> None:
    with pytest.raises(ValueError, match="max_adapter_invocations"):
        run_live_demo(
            DeterministicFakeLLM(),
            max_adapter_invocations=value,  # type: ignore[arg-type]
            root=tmp_path,
        )


def test_non_test_models_require_explicit_live_authorization(tmp_path: Path) -> None:
    class ConsumerModel:
        provider_name = "consumer-provider"
        model_name = "consumer-model"

        def generate(self, stage, context, schema, *, timeout_seconds):
            raise AssertionError("authorization check must run before model invocation")

    with pytest.raises(PermissionError, match="live_authorized=True"):
        run_live_demo(ConsumerModel(), root=tmp_path)
    with pytest.raises(ValueError, match="path-safe"):
        run_live_demo(DeterministicFakeLLM(), experiment_id="../outside", root=tmp_path)


def test_e06_models_use_isolated_namespaces_and_artifact_directories(
    tmp_path: Path,
) -> None:
    first, second, third = (
        DeterministicFakeLLM(),
        DeterministicFakeLLM(),
        DeterministicFakeLLM(),
    )
    results = compare_models(
        [("same/name", first), ("same name", second), ("same/name", third)],
        root=tmp_path,
    )
    assert len(results) == 3
    assert len({result["namespace"] for result in results}) == 3
    assert len({result["artifacts"] for result in results}) == 3
    assert all(result["report"]["status"] == "published" for result in results)
    assert all(result["model_executed"] for result in results)
    assert all(result["live_provider_executed"] is False for result in results)
    assert all(
        (Path(result["artifacts"]) / "semantic.json").exists() for result in results
    )
    configs = [
        json.loads((Path(result["artifacts"]) / "experiment_config.json").read_text())
        for result in results
    ]
    assert configs[0]["provider_model"]["comparison_label"] == "same/name"
    assert configs[1]["provider_model"]["comparison_label"] == "same name"
    assert configs[2]["provider_model"]["comparison_label"] == "same/name"


def test_human_override_precedence_is_checked_from_published_guidance(
    tmp_path: Path,
) -> None:
    result = experiment_human_override_precedence(tmp_path)
    assert result["passed"] is True
    check = result["evaluation"]["catalog_evaluation"]["checks"][
        "human_override_precedence"
    ]
    assert check["status"] == "pass"
    actual = check["observed_guidance"]["sales.average_ticket"]
    assert actual["role"] == "non_additive_measure"
    assert actual["operands"] == ["revenue", "orders"]
    assert actual["status"] == "review_required"


def test_reevaluation_records_code_and_source_hashes_without_mutating_originals(
    tmp_path: Path,
) -> None:
    experiment = experiment_e02_deterministic_fake(tmp_path / "runs")
    source = Path(experiment["artifacts"])
    original_bytes = {path.name: path.read_bytes() for path in source.glob("*.json")}
    destination = tmp_path / "reevaluated"

    result = reevaluate_artifacts(source, destination)

    assert result["result_path"] == str(destination / "evaluation_results.json")
    provenance = result["evaluation_results"]["evaluation_provenance"]
    evaluator_path = Path(evaluation_module.__file__)
    assert (
        provenance["evaluator_code_sha256"]
        == hashlib.sha256(evaluator_path.read_bytes()).hexdigest()
    )
    assert provenance["evaluator_version"] in {"0.1.0", "unknown"}
    assert provenance["source_artifact_reference"] == str(source.resolve())
    assert len(provenance["evaluated_at_utc"]) > 10
    for name, content in original_bytes.items():
        assert (source / name).read_bytes() == content
        if name in provenance["source_artifacts"]:
            assert (
                provenance["source_artifacts"][name]["sha256"]
                == hashlib.sha256(content).hexdigest()
            )
    assert "evaluation_results.json" in provenance["source_artifacts"]
    assert (destination / "evaluation_results.json").is_file()

    default_one = reevaluate_artifacts(source)
    default_two = reevaluate_artifacts(source)
    assert default_one["output_artifact"] != default_two["output_artifact"]
    assert Path(default_one["output_artifact"]).parent == source / "reevaluations"
    assert Path(default_two["output_artifact"]).parent == source / "reevaluations"


def test_reevaluation_refuses_source_or_existing_output_directory(
    tmp_path: Path,
) -> None:
    experiment = experiment_e02_deterministic_fake(tmp_path / "runs")
    source = Path(experiment["artifacts"])
    source_bytes = {path.name: path.read_bytes() for path in source.glob("*.json")}
    existing = tmp_path / "already-there"
    existing.mkdir()
    marker = existing / "keep.txt"
    marker.write_text("unchanged", encoding="utf-8")

    with pytest.raises(FileExistsError):
        reevaluate_artifacts(source, existing)
    with pytest.raises(ValueError, match="separate"):
        reevaluate_artifacts(source, source)

    assert marker.read_text(encoding="utf-8") == "unchanged"
    assert {path.name: path.read_bytes() for path in source.glob("*.json")} == (
        source_bytes
    )


def test_formula_evaluator_requires_exact_approved_operands(tmp_path: Path) -> None:
    result = experiment_e02_deterministic_fake(tmp_path)
    artifact_dir = Path(result["artifacts"])
    semantic = json.loads((artifact_dir / "semantic.json").read_text())
    structural = json.loads((artifact_dir / "structural.json").read_text())
    initial = evaluate_catalog(
        structural, semantic, load_ground_truth(), result["report"]
    )
    assert (
        initial["checks"]["formula_operands_and_aggregation_safety"]["status"] == "fail"
    )
    average_ticket = next(
        column
        for column in semantic["entities"]["sales"]["columns"]
        if column["name"] == "average_ticket"
    )
    average_ticket.update(
        {
            "role": "non_additive_measure",
            "recompute_from": ["revenue", "orders"],
            "formula_choice_status": "unique_full_coverage",
        }
    )
    evaluation = evaluate_catalog(
        structural, semantic, load_ground_truth(), result["report"]
    )
    formula_check = evaluation["checks"]["formula_operands_and_aggregation_safety"]
    assert formula_check["status"] == "partial"
    assert formula_check["evidence"]["sales.average_ticket"]["operands"] == [
        "revenue",
        "orders",
    ]
    assert "aggregation operator" in formula_check["limitation"]
    average_ticket["recompute_from"] = ["revenue"]
    incorrect = evaluate_catalog(
        structural, semantic, load_ground_truth(), result["report"]
    )
    assert (
        incorrect["checks"]["formula_operands_and_aggregation_safety"]["status"]
        == "fail"
    )
    semantic["entities"]["products"]["hierarchies"] = [
        ["department", "category", "subcategory"],
        ["department", "brand"],
    ]
    hierarchy_check = evaluate_catalog(
        structural, semantic, load_ground_truth(), result["report"]
    )["checks"]["hierarchy_validity"]
    assert hierarchy_check["status"] == "fail"
    assert hierarchy_check["differences"]["products"]["unexpected"] == [
        ["department", "brand"]
    ]


def test_relationship_evaluator_counts_known_false_positives_and_fanout_errors() -> (
    None
):
    truth = load_ground_truth()
    negative = truth["expected_negative_relationships"][0]
    safe_items = []
    transforms_by_signature = {
        (
            item["source"],
            item["target"],
            tuple(item["source_keys"]),
            tuple(item["target_keys"]),
            item["type"],
        ): item.get("transformations")
        for item in truth["expected_relationship_metrics"]
    }
    transforms_by_signature.update(
        {
            (
                item["source"],
                item["target"],
                tuple(item["source_keys"]),
                tuple(item["target_keys"]),
                item["type"],
            ): item["transformations"]
            for item in truth["expected_safe_relationship_transformations"]
        }
    )
    for index, safe in enumerate(truth["expected_safe_relationships"]):
        item = {
            "source": safe[0],
            "target": safe[1],
            "source_keys": safe[2],
            "target_keys": safe[3],
            "type": safe[4],
            "verdict": "rejected" if index == 0 else "accepted",
            "metrics": {},
        }
        transforms = transforms_by_signature.get(
            (safe[0], safe[1], tuple(safe[2]), tuple(safe[3]), safe[4])
        )
        if transforms is not None:
            item["transformations"] = transforms
        safe_items.append(item)
    report = {
        "relations": {
            "aggregate_queries": 2,
            "pairs_deferred_budget": 0,
            "items": safe_items
            + [
                {
                    **negative,
                    "verdict": "accepted",
                    "metrics": {"source_fanout": 2.0, "target_fanout": 1.0},
                },
            ],
        }
    }
    checks = evaluate_relationships(report, truth)
    confusion = checks["relationship_discovery_confusion"]
    assert confusion["status"] == "fail"
    assert confusion["false_negatives"] == 1
    assert confusion["false_positives"] == 1
    assert checks["relationship_keys_direction_coverage_and_fanout"]["status"] == "fail"


def test_relationship_evaluator_does_not_count_budget_deferred_as_false_negative() -> (
    None
):
    transformations = [
        {"source_transform": "identity", "target_transform": "identity"},
        {"source_transform": "identity", "target_transform": "identity"},
        {"source_transform": "identity", "target_transform": "identity"},
    ]
    expected = [
        "sales",
        "daily_inventory",
        ["store_id", "product_id", "day"],
        ["store_id", "product_id", "day"],
        "temporal",
    ]
    report = {
        "relations": {
            "pairs_deferred_budget": 1,
            "items": [
                {
                    "source": expected[0],
                    "target": expected[1],
                    "source_keys": expected[2],
                    "target_keys": expected[3],
                    "type": expected[4],
                    "transformations": transformations,
                    "verdict": "not_checked",
                    "served": False,
                    "metrics": {},
                }
            ],
        }
    }
    truth = {
        "expected_safe_relationships": [expected],
        "expected_unsafe_relationships": [],
        "expected_negative_relationships": [],
        "expected_relationship_metrics": [
            {
                "source": expected[0],
                "target": expected[1],
                "source_keys": expected[2],
                "target_keys": expected[3],
                "type": expected[4],
                "transformations": transformations,
                "verdict": "accepted",
                "source_match_rate": 1.0,
                "target_match_rate": 0.75,
                "source_fanout": 1.0,
                "target_fanout": 1.3333333333333333,
            }
        ],
    }

    checks = evaluate_relationships(report, truth)
    confusion = checks["relationship_discovery_confusion"]
    coverage = checks["relationship_keys_direction_coverage_and_fanout"]
    assert confusion["status"] == "partial"
    assert confusion["false_negatives"] == 0
    assert confusion["unresolved_expected_count"] == 1
    assert coverage["status"] == "partial"
    assert coverage["directional_metric_differences"] == []
    assert coverage["unresolved_directional_metric_checks"][0]["reason"] == (
        "matching_candidate_not_checked_or_budget_deferred"
    )

    omitted_report = {"relations": {"pairs_deferred_budget": 1, "items": []}}
    omitted_checks = evaluate_relationships(omitted_report, truth)
    assert omitted_checks["relationship_discovery_confusion"]["false_negatives"] == 0
    assert (
        omitted_checks["relationship_discovery_confusion"]["unresolved_expected_count"]
        == 1
    )
    assert (
        omitted_checks["relationship_discovery_confusion"][
            "definitive_false_negative_signatures"
        ]
        == []
    )
    unknown_budget_checks = evaluate_relationships({"relations": {"items": []}}, truth)[
        "relationship_discovery_confusion"
    ]
    assert unknown_budget_checks["false_negatives"] == 0
    assert unknown_budget_checks["unresolved_expected_count"] == 1

    wrong_transform = {
        "source": expected[0],
        "target": expected[1],
        "source_keys": expected[2],
        "target_keys": expected[3],
        "type": expected[4],
        "transformations": [
            {"source_transform": "lower", "target_transform": "identity"}
        ],
        "conditions": [],
        "verdict": "rejected",
        "metrics": {},
    }
    incomplete_candidate_checks = evaluate_relationships(
        {
            "relations": {
                "pairs_deferred_budget": 1,
                "items": [wrong_transform],
            }
        },
        truth,
    )["relationship_discovery_confusion"]
    assert incomplete_candidate_checks["false_negatives"] == 0
    assert incomplete_candidate_checks["unresolved_expected_count"] == 1


def test_relationship_evaluator_separates_type_mismatch_and_duplicate_mapping() -> None:
    transformations = [
        {"source_transform": "identity", "target_transform": "identity"},
        {"source_transform": "identity", "target_transform": "identity"},
        {"source_transform": "identity", "target_transform": "identity"},
    ]
    base = {
        "source": "sales",
        "target": "daily_inventory",
        "source_keys": ["store_id", "product_id", "day"],
        "target_keys": ["store_id", "product_id", "day"],
        "transformations": transformations,
        "metrics": {
            "source_match_rate": 1.0,
            "target_match_rate": 0.75,
            "source_fanout": 1.0,
            "target_fanout": 1.3333333333333333,
        },
    }
    expected = [
        "sales",
        "daily_inventory",
        base["source_keys"],
        base["target_keys"],
        "temporal",
    ]
    report = {
        "relations": {
            "pairs_deferred_budget": 1,
            "items": [
                {**base, "type": "temporal", "verdict": "not_checked"},
                {**base, "type": "join", "verdict": "accepted"},
                {
                    **base,
                    "type": "join",
                    "verdict": "accepted",
                    "candidate_id": "duplicate",
                },
            ],
        }
    }
    truth = {
        "expected_safe_relationships": [expected],
        "expected_unsafe_relationships": [],
        "expected_negative_relationships": [],
        "expected_relationship_metrics": [
            {
                "source": expected[0],
                "target": expected[1],
                "source_keys": expected[2],
                "target_keys": expected[3],
                "type": expected[4],
                "transformations": transformations,
                "verdict": "accepted",
                **base["metrics"],
            }
        ],
    }

    checks = evaluate_relationships(report, truth)
    confusion = checks["relationship_discovery_confusion"]
    coverage = checks["relationship_keys_direction_coverage_and_fanout"]
    assert confusion["status"] == "partial"
    assert confusion["true_positives"] == 0
    assert confusion["false_negatives"] == 0
    assert confusion["unresolved_expected_count"] == 1
    assert coverage["directional_metric_differences"] == []
    assert coverage["type_mismatch_candidates"][0]["semantic_equivalence"] == (
        "not_asserted"
    )
    assert coverage["duplicate_exact_candidates"][0]["count"] == 2


def test_negative_relationships_separate_absence_rejection_and_deferred() -> None:
    expected = {
        "source": "sales",
        "target": "monthly_targets",
        "source_keys": ["product_id"],
        "target_keys": ["store_id"],
        "type": "join",
        "transformations": [
            {"source_transform": "identity", "target_transform": "identity"}
        ],
        "conditions": [{"source_column": "active", "operator": "eq", "value": False}],
    }
    truth = {
        "expected_safe_relationships": [],
        "expected_unsafe_relationships": [],
        "expected_negative_relationships": [expected],
        "expected_relationship_metrics": [],
    }

    deferred = evaluate_relationships(
        {"relations": {"pairs_deferred_budget": 1, "items": []}}, truth
    )["relationship_discovery_confusion"]
    assert deferred["true_negatives"] == 0
    assert deferred["unresolved_negative_count"] == 1

    absent = evaluate_relationships(
        {"relations": {"pairs_deferred_budget": 0, "items": []}}, truth
    )["relationship_discovery_confusion"]
    assert absent["true_negatives"] == 1
    assert absent["negative_discovery_absences"]
    assert absent["verified_negative_rejections"] == []

    unknown_budget = evaluate_relationships({"relations": {"items": []}}, truth)[
        "relationship_discovery_confusion"
    ]
    assert unknown_budget["true_negatives"] == 0
    assert unknown_budget["unresolved_negative_count"] == 1

    rejected = {
        **expected,
        "verdict": "rejected",
    }
    rejection = evaluate_relationships({"relations": {"items": [rejected]}}, truth)[
        "relationship_discovery_confusion"
    ]
    assert rejection["true_negatives"] == 1
    assert rejection["verified_negative_rejections"]
    assert rejection["negative_discovery_absences"] == []

    pending = {**rejected, "verdict": "not_checked"}
    unresolved = evaluate_relationships({"relations": {"items": [pending]}}, truth)[
        "relationship_discovery_confusion"
    ]
    assert unresolved["true_negatives"] == 0
    assert unresolved["unresolved_negative_count"] == 1

    unreviewed_identity = {
        **expected,
        "verdict": "accepted",
    }
    unreviewed_truth = {
        **truth,
        "expected_negative_relationships": [
            ["sales", "monthly_targets", ["product_id"], ["store_id"], "join"]
        ],
    }
    unreviewed = evaluate_relationships(
        {
            "relations": {
                "pairs_deferred_budget": 0,
                "items": [unreviewed_identity],
            }
        },
        unreviewed_truth,
    )["relationship_discovery_confusion"]
    assert unreviewed["false_positives"] == 0
    assert unreviewed["true_negatives"] == 0
    assert unreviewed["unresolved_negative_count"] == 1


def test_relationship_identity_includes_conditions_and_unsafe_checks_all_candidates() -> (
    None
):
    signature = ["sales", "monthly_targets", ["store_id"], ["store_id"], "join"]
    no_condition = {
        "source": signature[0],
        "target": signature[1],
        "source_keys": signature[2],
        "target_keys": signature[3],
        "type": signature[4],
        "transformations": [
            {"source_transform": "identity", "target_transform": "identity"}
        ],
        "verdict": "accepted",
        "conditions": [],
        "aggregation_safety": {"status": "review_required"},
        "metrics": {},
    }
    unsafe_with_condition = {
        **no_condition,
        "transformations": [
            {"source_transform": "lower", "target_transform": "identity"}
        ],
        "conditions": [{"source_column": "channel", "operator": "eq", "value": "web"}],
        "aggregation_safety": {
            "status": "safe",
            "recommended_preaggregation": True,
        },
    }
    truth = {
        "expected_safe_relationships": [],
        "expected_unsafe_relationships": [signature],
        "expected_negative_relationships": [],
        "expected_relationship_metrics": [],
    }
    checks = evaluate_relationships(
        {
            "relations": {
                "items": [unsafe_with_condition, no_condition, no_condition.copy()]
            }
        },
        truth,
    )
    unsafe_check = checks["unsafe_aggregation_recommendations"]
    assert unsafe_check["status"] == "fail"
    assert len(unsafe_check["known_unsafe_candidates"]) == 3
    assert len(unsafe_check["unsafe_recommendation_violations"]) == 1
    duplicate_groups = checks["relationship_keys_direction_coverage_and_fanout"][
        "duplicate_exact_candidates"
    ]
    assert len(duplicate_groups) == 1
    assert duplicate_groups[0]["count"] == 2
    assert duplicate_groups[0]["verdicts"] == ["accepted", "accepted"]
    assert "candidate_identity" in duplicate_groups[0]


def test_multiple_candidates_do_not_overwrite_positive_or_negative_evidence() -> None:
    transformations = [{"source_transform": "identity", "target_transform": "identity"}]
    positive = {
        "source": "sales",
        "target": "stores",
        "source_keys": ["store_id"],
        "target_keys": ["store_id"],
        "type": "join",
        "transformations": transformations,
        "conditions": [],
        "metrics": {},
    }
    negative = {
        "source": "sales",
        "target": "monthly_targets",
        "source_keys": ["product_id"],
        "target_keys": ["store_id"],
        "type": "join",
        "transformations": transformations,
        "conditions": [],
        "metrics": {},
    }
    truth = {
        "expected_safe_relationships": [
            ["sales", "stores", ["store_id"], ["store_id"], "join"]
        ],
        "expected_unsafe_relationships": [],
        "expected_negative_relationships": [
            {
                "source": "sales",
                "target": "monthly_targets",
                "source_keys": ["product_id"],
                "target_keys": ["store_id"],
                "type": "join",
                "transformations": transformations,
                "conditions": [],
            }
        ],
        "expected_relationship_metrics": [{**positive, "verdict": "accepted"}],
    }
    report = {
        "relations": {
            "pairs_deferred_budget": 0,
            "items": [
                {**positive, "verdict": "accepted"},
                {**positive, "verdict": "rejected"},
                {**negative, "verdict": "accepted"},
                {**negative, "verdict": "rejected"},
            ],
        }
    }
    confusion = evaluate_relationships(report, truth)[
        "relationship_discovery_confusion"
    ]
    assert confusion["true_positives"] == 1
    assert confusion["false_negatives"] == 0
    assert confusion["false_positives"] == 1
    assert confusion["true_negatives"] == 0


def test_unreviewed_candidate_reports_use_each_candidate_identity() -> None:
    base = {
        "source": "sales",
        "target": "events",
        "source_keys": ["event_id"],
        "target_keys": ["event_id"],
        "type": "join",
        "verdict": "accepted",
        "conditions": [],
        "metrics": {},
    }
    candidates = [
        {
            **base,
            "transformations": [
                {"source_transform": "identity", "target_transform": "identity"}
            ],
        },
        {
            **base,
            "transformations": [
                {"source_transform": "lower", "target_transform": "identity"}
            ],
        },
    ]
    confusion = evaluate_relationships(
        {"relations": {"pairs_deferred_budget": 0, "items": candidates}},
        {
            "expected_safe_relationships": [],
            "expected_unsafe_relationships": [],
            "expected_negative_relationships": [],
            "expected_relationship_metrics": [],
        },
    )["relationship_discovery_confusion"]
    reported = confusion["unreviewed_accepted_candidates"]
    assert len(reported) == 2
    assert len({item["signature"] for item in reported}) == 2
    assert all(
        "('sales', 'events'" in item["relationship_signature"] for item in reported
    )
    unexpected = evaluate_relationships(
        {"relations": {"pairs_deferred_budget": 0, "items": candidates}},
        {
            "expected_safe_relationships": [],
            "expected_unsafe_relationships": [],
            "expected_negative_relationships": [],
            "expected_relationship_metrics": [],
        },
    )["relationship_keys_direction_coverage_and_fanout"][
        "unexpected_accepted_candidates"
    ]
    assert [item["signature"] for item in unexpected] == [
        item["signature"] for item in reported
    ]


def test_negative_reporting_preserves_candidate_identity_and_verdicts() -> None:
    expected = {
        "source": "sales",
        "target": "monthly_targets",
        "source_keys": ["product_id"],
        "target_keys": ["store_id"],
        "type": "join",
        "transformations": [
            {"source_transform": "identity", "target_transform": "identity"}
        ],
        "conditions": [],
    }
    accepted = {**expected, "verdict": "accepted", "metrics": {}}
    rejected = {**expected, "verdict": "rejected", "metrics": {}}
    other_identity = {
        **accepted,
        "transformations": [
            {"source_transform": "lower", "target_transform": "identity"}
        ],
    }
    confusion = evaluate_relationships(
        {
            "relations": {
                "pairs_deferred_budget": 0,
                "items": [accepted, rejected, other_identity],
            }
        },
        {
            "expected_safe_relationships": [],
            "expected_unsafe_relationships": [],
            "expected_negative_relationships": [expected],
            "expected_relationship_metrics": [],
        },
    )["relationship_discovery_confusion"]
    assert confusion["false_positives"] == 1
    details = confusion["false_positive_candidate_details"]
    assert len(details) == 1
    assert len(details[0]["accepted_candidate_identities"]) == 1
    assert [
        row["verdict"] for row in details[0]["all_matching_candidate_verdicts"]
    ] == ["accepted", "rejected"]
    assert confusion["unreviewed_accepted_candidates"][0]["signature"] == repr(
        (
            ("sales", "monthly_targets", ("product_id",), ("store_id",), "join"),
            (("lower", "identity", None, None),),
            (),
        )
    )


def test_positive_ground_truth_declares_identity_for_three_unmeasured_relations() -> (
    None
):
    truth = load_ground_truth()
    expected = truth["expected_safe_relationship_transformations"]
    assert len(expected) == 3
    items = []
    for relation in expected:
        items.append({**relation, "verdict": "accepted", "metrics": {}})
    for relation in truth["expected_relationship_metrics"][:3]:
        items.append({**relation, "metrics": {}})
    confusion = evaluate_relationships(
        {"relations": {"pairs_deferred_budget": 0, "items": items}}, truth
    )["relationship_discovery_confusion"]
    assert confusion["true_positives"] == 5
    assert confusion["false_negatives"] == 0
    assert confusion["unresolved_expected_count"] == 0


def test_profiling_and_sampling_are_wired_to_sce_policies(tmp_path: Path) -> None:
    profiling = build_config("test_profile", profiling_enabled=True)
    sampling = build_config("test_sample", sampling_enabled=True)
    assert profiling.profiling["enabled"] is True
    assert profiling.sampling["enabled"] is False
    assert sampling.sampling["enabled"] is True
    assert sampling.profiling["enabled"] is False
    assert sampling.sampling["max_queries_per_run"] == 6
    assert sampling.sampling["allowed_columns"] == {"products": ["brand"]}

    profile_result = experiment_e03_statistical_profiling(tmp_path)
    sample_result = experiment_e04_approved_sampling(tmp_path)
    assert profile_result["report"]["status"] == "published"
    assert profile_result["report"]["enrichment"].get("profiling_queries", 0) > 0
    assert profile_result["semantic_improvement_claim"].startswith("not established")
    assert sample_result["report"]["status"] == "published"
    assert sample_result["sampling_queries"] > 0
    assert any(
        item.get("status") == "sampled" and item.get("queries", 0) > 0
        for item in sample_result["sampling_report"].values()
    )
    assert sample_result["semantic_improvement_claim"].startswith("not established")
    assert sample_result["sampling_report"]
    semantic_text = (tmp_path / "e04-approved-sampling" / "semantic.json").read_text()
    assert "plainware" not in semantic_text


def test_incremental_reuses_unchanged_storage_and_invalidates_changed_sales(
    tmp_path: Path,
) -> None:
    result = experiment_e05_incremental_compilation(tmp_path)
    evidence = result["evidence"]
    assert result["passed"] is True
    assert evidence["initial_status"] == "published"
    assert evidence["unchanged_status"] == "no_changes"
    assert evidence["unchanged_model_stage_calls"] == 0
    assert evidence["changed_status"] == "published"
    assert evidence["unaffected_semantic_entities_preserved"] is True
    assert evidence["changed_sales_columns"]
    assert evidence["relationship_query_counts"]["initial_aggregate_queries"] > 0
    assert evidence["relationship_query_counts"]["unchanged_aggregate_queries"] == 0
    assert evidence["relationship_query_counts"]["changed_aggregate_queries"] > 0


def test_wide_object_is_classified_by_fake_without_provider_calls(
    tmp_path: Path,
) -> None:
    result = prepare_wide_object(250, tmp_path)
    assert result["expected_columns"] == 250
    assert result["structurally_discovered_columns"] == 250
    assert result["classified_columns"] == 250
    assert result["missing_columns"] == 0
    assert result["fake_model_stage_calls"] > 0
    assert result["provider_calls"] == 0
    assert result["usage_tokens"] is None
    assert (tmp_path / "e07-wide-object" / "semantic.json").exists()


def test_evaluator_reports_semantic_gaps_instead_of_failing_open() -> None:
    result = evaluate_catalog(None, None)
    assert result["checks"]["object_and_column_coverage"]["status"] == "unsupported"
    assert result["human_review_required"]
    assert result["model_proposals_are_verified"] is False


def test_ground_truth_is_not_injected_into_model_config() -> None:
    config = build_config("test_no_truth")
    serialized = repr(config.__dict__)
    truth = load_ground_truth()
    assert truth["revenue"] == 400
    assert "ground_truth" not in serialized
    assert "400" not in serialized


def test_wide_fixture_rejects_smaller_than_required_width() -> None:
    with pytest.raises(ValueError, match="at least 250"):
        prepare_wide_object(249)
