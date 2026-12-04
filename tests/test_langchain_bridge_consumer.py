"""A true BaseChatModel test double exercises the optional public bridge locally."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

langchain_core = pytest.importorskip("langchain_core")
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, PrivateAttr

from sce_poc.experiments import (
    E02_NVIDIA_DIAGNOSTIC_SCE_COMMIT,
    E02_NVIDIA_NIM_MODEL_ID,
    E02_OPENROUTER_MODEL_ID,
    _BudgetedStructuredLLM,
    _PocLangChainAdapter,
    _RunInvocationBudget,
    build_e02_nvidia_nim_model,
    build_e02_openrouter_model,
    run_e02_nvidia_single_object,
    run_live_demo,
)

_GRAINS = {
    "sales": ["day", "store_id", "product_id", "channel"],
    "stores": ["store_id"],
    "monthly_targets": ["month", "store_id"],
    "events": ["event_id"],
    "products": ["product_id"],
    "daily_inventory": ["day", "store_id", "product_id"],
}
_TIMES = {
    "sales": "day",
    "monthly_targets": "month",
    "events": "occurred_at",
    "daily_inventory": "day",
}


class FixtureBaseChatModel(BaseChatModel):
    model: str = "deterministic-fake-chat"
    invalid_role: bool = False
    _calls: list[str] = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "local-fixture-no-transport"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise AssertionError("the structured fixture must not call provider transport")

    def with_structured_output(self, schema, *, include_raw=False, **kwargs):
        def invoke(messages):
            context = json.loads(messages[-1].content)
            key = context.get("key", "sales")
            name = schema.__name__
            self._calls.append(f"{key}:{name}")
            if name == "TaxonomyOutput":
                output = {"description": f"Synthetic {key}", "synonyms": []}
            elif name == "FamiliesOutput":
                columns = []
                for column, meta in context["columns"].items():
                    dtype = meta["data_type"].upper()
                    role = (
                        "date"
                        if "DATE" in dtype or "TIME" in dtype
                        else "id"
                        if column.endswith("_id")
                        else "non_additive_measure"
                        if column in {"average_ticket", "on_hand"}
                        else "additive_measure"
                        if any(
                            token in dtype
                            for token in ("INT", "DECIMAL", "NUMERIC", "DOUBLE")
                        )
                        else "dimension"
                    )
                    if self.invalid_role and column == "average_ticket":
                        role = "unsupported_role"
                    columns.append(
                        {
                            "name": column,
                            "family": column.split("_", 1)[0],
                            "role": role,
                            "description": "",
                            "recompute_from": [],
                            "evidence": "synthetic fixture",
                            "recompute_candidates": [],
                        }
                    )
                output = {"columns": columns}
            elif name == "SynthesisOutput":
                output = {
                    "grain": _GRAINS[key],
                    "time_column": _TIMES.get(key),
                    "limitations": [],
                }
            elif name == "GrainCorrectionOutput":
                output = {"grain": _GRAINS[key]}
            elif name == "RelationsOutput":
                output = {"proposals": [], "annotations": []}
            else:
                raise AssertionError(f"unexpected SCE schema {name}")
            parsed = schema.model_validate(output)
            return (
                {"parsed": parsed, "raw": AIMessage(content="local fake output")}
                if include_raw
                else parsed
            )

        return RunnableLambda(invoke)


def test_base_chat_model_bridge_runs_end_to_end_without_transport(tmp_path) -> None:
    model = FixtureBaseChatModel()
    result = run_live_demo(
        model,
        namespace="poc_test_langchain_bridge",
        root=tmp_path,
    )
    assert result["report"]["status"] == "published"
    assert result["live_provider_executed"] is False
    assert result["model_executed"] is True
    assert model._calls
    assert any("FamiliesOutput" in call for call in model._calls)
    assert result["runtime"]["catalog_index"]["status"] == "fresh"
    assert result["evaluation"]["sql_ground_truth"]["status"] == "pass"
    config = json.loads(
        (tmp_path / "e02-metadata-only-live" / "experiment_config.json").read_text()
    )
    route = config["provider_model"]["shared"]
    assert route["model"] == "deterministic-fake-chat"
    assert route["bridge_invocations"] > 0
    assert (
        route["transport_requests"]
        == "unknown unless the consumer adapter reports them"
    )


def test_e02_nvidia_prepared_runner_uses_one_real_basechat_fake_end_to_end(
    tmp_path,
) -> None:
    model = FixtureBaseChatModel()
    result = run_e02_nvidia_single_object(model, root=tmp_path)

    assert result["report"]["status"] == "published"
    assert result["live_provider_executed"] is False
    assert result["request_budget"]["object_count"] == 1
    assert result["request_budget"]["max_sce_adapter_invocations"] == 8
    assert result["runtime"]["catalog_index"]["status"] == "fresh"
    assert [entry["chave"] for entry in result["runtime"]["catalog_index"]["data"]] == [
        "sales"
    ]
    assert (
        result["runtime"]["object_details"][0]["data"]["objetos"][0]["chave"] == "sales"
    )
    assert model._calls
    assert all(call.startswith("sales:") for call in model._calls)
    config = json.loads(
        (tmp_path / "e02-nvidia-single-object" / "experiment_config.json").read_text()
    )
    assert config["sce_commit"] == "7a842bc3961e6d2d660cfad6bbc834f0bcebc481"
    assert config["object_scope"] == ["sales"]
    assert config["fail_fast"] is True
    assert config["relations_enabled"] is False
    assert config["sampling_enabled"] is False
    assert config["configured_max_output_tokens"] == 512


def test_e02_role_enum_candidate_fails_fast_on_unlisted_role(tmp_path) -> None:
    model = FixtureBaseChatModel(invalid_role=True)
    result = run_e02_nvidia_single_object(model, root=tmp_path)

    assert result["report"]["status"] == "failed"
    assert result["live_provider_executed"] is False
    assert model._calls == ["sales:TaxonomyOutput", "sales:FamiliesOutput"]
    assert result["request_budget"]["aborted_after_adapter_error"] is True
    assert result["runtime"]["catalog_index"]["status"] == "unavailable"


def test_e02_nvidia_runner_prepares_exact_model_configuration_without_invoking_it(
    monkeypatch,
) -> None:
    nvidia = pytest.importorskip("langchain_nvidia_ai_endpoints")
    from types import SimpleNamespace

    from sce_poc import experiments

    client = SimpleNamespace(
        mdl_name=E02_NVIDIA_NIM_MODEL_ID,
        base_url="https://integrate.api.nvidia.com/v1",
    )
    with patch.object(
        nvidia.chat_models,
        "_build_clients",
        return_value=(client, client),
    ):
        model = build_e02_nvidia_nim_model("offline-placeholder")
    with patch.object(experiments, "run_live_demo", return_value={}) as run:
        assert run_e02_nvidia_single_object(model, live_authorized=False) == {}

    assert run.call_args.args[0] is model
    kwargs = run.call_args.kwargs
    assert kwargs["sampling_enabled"] is False
    assert kwargs["live_authorized"] is False
    assert kwargs["objects"] == [{"key": "sales", "fqn": "sales"}]
    assert kwargs["fail_fast"] is True
    assert kwargs["relations_enabled"] is False
    assert kwargs["max_adapter_invocations"] == 8
    assert kwargs["configured_max_output_tokens"] == 512
    assert model.max_tokens == 512
    assert type(model)._poc_e02_strict_schema_adapter is True


def test_e02_nvidia_runner_rejects_an_unexpected_model_before_run() -> None:
    class WrongModel:
        model = "some/other-model"

    with pytest.raises(ValueError, match="configured strict-schema NVIDIA model"):
        run_e02_nvidia_single_object(WrongModel())

    class UnboundedNvidiaModel:
        model = E02_NVIDIA_NIM_MODEL_ID
        max_tokens = 4096

    with pytest.raises(ValueError, match="512-token cap"):
        run_e02_nvidia_single_object(UnboundedNvidiaModel())


def test_chat_openrouter_e02_limits_construct_and_bind_offline() -> None:
    openrouter = pytest.importorskip("langchain_openrouter")
    openrouter_sdk = pytest.importorskip("openrouter")

    class SmokeOutput(BaseModel):
        ok: bool

    with openrouter_sdk.OpenRouter(
        api_key="offline-test-placeholder",
        retry_config=None,
        timeout_ms=30_000,
    ) as configured_client:
        assert configured_client.sdk_configuration.retry_config is None
        assert configured_client.sdk_configuration.timeout_ms == 30_000

    sdk_client = Mock(name="mock-openrouter-sdk-client")
    with patch("openrouter.OpenRouter", return_value=sdk_client) as client_factory:
        model = build_e02_openrouter_model("offline-test-placeholder")
    client_factory.assert_called_once()
    assert client_factory.call_args.kwargs == {
        "api_key": "offline-test-placeholder",
        "retry_config": None,
        "timeout_ms": 30_000,
    }
    assert model.client is sdk_client
    assert model.model_name == E02_OPENROUTER_MODEL_ID
    assert model.temperature == 0
    assert model.max_tokens == 512
    assert model.max_retries == 0
    assert model.request_timeout == 30_000
    assert model.openrouter_provider == {
        "allow_fallbacks": False,
        "require_parameters": True,
        "zdr": True,
    }
    request_params = model._default_params
    assert request_params["max_tokens"] == 512
    assert request_params["provider"] == model.openrouter_provider
    with patch.object(
        openrouter.ChatOpenRouter,
        "bind",
        autospec=True,
        return_value=RunnableLambda(lambda value: value),
    ) as bind:
        structured = model.with_structured_output(SmokeOutput, include_raw=True)
    bind.assert_called_once()
    response_format = bind.call_args.kwargs["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    assert callable(structured.invoke)
    assert sdk_client.mock_calls == []


def test_e02_factory_rejects_empty_key_without_environment_lookup() -> None:
    from sce_poc.experiments import build_e02_openrouter_model

    with pytest.raises(ValueError, match="non-empty OpenRouter key"):
        build_e02_openrouter_model("")


def test_nvidia_nim_factory_uses_strict_schema_once_and_no_telemetry() -> None:
    nvidia = pytest.importorskip("langchain_nvidia_ai_endpoints")
    from types import SimpleNamespace

    class SmokeOutput(BaseModel):
        ok: bool

    client = SimpleNamespace(
        mdl_name=E02_NVIDIA_NIM_MODEL_ID,
        base_url="https://integrate.api.nvidia.com/v1",
    )
    with patch.object(
        nvidia.chat_models,
        "_build_clients",
        return_value=(client, client),
    ) as client_factory:
        model = build_e02_nvidia_nim_model("offline-placeholder")

    assert client_factory.call_count == 1
    client_kwargs = client_factory.call_args.kwargs
    assert client_kwargs["api_key"] == "offline-placeholder"
    assert client_kwargs["mdl_name"] == E02_NVIDIA_NIM_MODEL_ID
    assert client_kwargs["timeout"] == 30
    assert client_kwargs["usage_telemetry_enabled"] is False
    assert model.model == E02_NVIDIA_NIM_MODEL_ID
    assert model.temperature == 0
    assert model.max_tokens == 512
    assert type(model)._poc_e02_strict_schema_adapter is True
    assert model.model_kwargs["reasoning_effort"] == "none"
    assert model.usage_telemetry_enabled is False
    assert "offline-placeholder" not in repr(model)

    from langchain_core.runnables import RunnableLambda

    fake_response = AIMessage(content='{"ok": true}')
    with patch.object(
        type(model),
        "bind",
        autospec=True,
        return_value=RunnableLambda(lambda _input: fake_response),
    ) as bind:
        structured = model.with_structured_output(SmokeOutput, include_raw=True)
        result = structured.invoke("offline synthetic input")

    bind.assert_called_once()
    request_format = bind.call_args.kwargs["response_format"]
    assert request_format["type"] == "json_schema"
    assert request_format["json_schema"]["strict"] is True
    assert request_format["json_schema"]["schema"] == SmokeOutput.model_json_schema()
    assert result == {"parsed": {"ok": True}, "raw": None, "parsing_error": None}


def test_nvidia_nim_factory_accepts_explicit_1024_token_cap_offline() -> None:
    nvidia = pytest.importorskip("langchain_nvidia_ai_endpoints")
    from types import SimpleNamespace

    client = SimpleNamespace(
        mdl_name=E02_NVIDIA_NIM_MODEL_ID,
        base_url="https://integrate.api.nvidia.com/v1",
    )
    with patch.object(
        nvidia.chat_models,
        "_build_clients",
        return_value=(client, client),
    ) as client_factory:
        model = build_e02_nvidia_nim_model(
            "offline-placeholder", max_output_tokens=1024
        )

    assert client_factory.call_count == 1
    assert model.model == E02_NVIDIA_NIM_MODEL_ID
    assert model.max_tokens == 1024
    assert model.temperature == 0
    assert type(model)._poc_e02_strict_schema_adapter is True
    assert model.usage_telemetry_enabled is False

    from sce_poc import experiments

    with (
        patch.object(
            experiments,
            "_installed_sce_commit",
            return_value=E02_NVIDIA_DIAGNOSTIC_SCE_COMMIT,
        ),
        patch.object(experiments, "run_live_demo", return_value={}) as run,
    ):
        experiments.run_e02_nvidia_full_fixture(
            model, max_output_tokens=1024, root=Path("isolated-1024")
        )
    kwargs = run.call_args.kwargs
    assert run.call_args.args[0] is model
    assert kwargs["objects"] == list(experiments.OBJECTS)
    assert kwargs["sampling_enabled"] is False
    assert kwargs["fail_fast"] is True
    assert kwargs["relations_enabled"] is True
    assert kwargs["configured_max_output_tokens"] == 1024
    assert kwargs["max_adapter_invocations"] == 50
    assert kwargs["root"] == Path("isolated-1024")

    with pytest.raises(ValueError, match="512-token cap"):
        experiments.run_e02_nvidia_full_fixture(model, max_output_tokens=512)


@pytest.mark.parametrize("invalid_cap", [True, 0, -1, 8193, 1.5, "1024"])
def test_nvidia_nim_factory_rejects_invalid_token_caps_before_import(
    invalid_cap: object,
) -> None:
    with pytest.raises(ValueError, match="max_output_tokens must be an integer"):
        build_e02_nvidia_nim_model(
            "offline-placeholder",
            max_output_tokens=invalid_cap,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("failure_mode", "expected_category", "expected_status"),
    [
        ("http_401", "http_4xx", 401),
        ("http_429", "rate_limited", 429),
        ("http_503", "http_5xx", 503),
        ("timeout", "model_timeout", None),
        ("requests_timeout", "model_timeout", None),
        ("parse", "response_parse_error", None),
        ("schema", "schema_validation_error", None),
        ("generic", "transport_or_model_error", None),
        ("stale_http", "transport_or_model_error", None),
    ],
)
def test_nvidia_nim_diagnostics_classify_without_leaking(
    tmp_path, failure_mode: str, expected_category: str, expected_status: int | None
) -> None:
    nvidia = pytest.importorskip("langchain_nvidia_ai_endpoints")
    from types import SimpleNamespace

    from langchain_core.runnables import RunnableLambda

    client = SimpleNamespace(
        mdl_name=E02_NVIDIA_NIM_MODEL_ID,
        base_url="https://integrate.api.nvidia.com/v1",
        last_response=None,
    )
    with patch.object(
        nvidia.chat_models,
        "_build_clients",
        return_value=(client, client),
    ):
        model = build_e02_nvidia_nim_model("offline-placeholder")
    if failure_mode == "stale_http":
        client.last_response = SimpleNamespace(status_code=503)

    marker = f"SYNTHETIC_NVIDIA_{failure_mode.upper()}_SECRET"

    def invoke(_input):
        if failure_mode.startswith("http_"):
            client.last_response = SimpleNamespace(
                status_code=int(failure_mode.split("_")[1])
            )
            raise RuntimeError(marker)
        if failure_mode == "timeout":
            raise TimeoutError(marker)
        if failure_mode == "requests_timeout":
            from requests.exceptions import ReadTimeout

            raise ReadTimeout(marker)
        if failure_mode == "parse":
            return AIMessage(content=marker)
        if failure_mode == "schema":
            return AIMessage(content="{}")
        raise RuntimeError(marker)

    with patch.object(
        type(model), "bind", autospec=True, return_value=RunnableLambda(invoke)
    ) as bind:
        result = run_live_demo(
            model,
            sampling_enabled=False,
            live_authorized=True,
            namespace="poc_test_nvidia_error",
            experiment_id=f"nvidia-{failure_mode}-redaction",
            root=tmp_path,
        )
    bind.assert_called_once()
    assert result["request_budget"]["used_sce_adapter_invocations"] == 1
    assert result["request_budget"]["aborted_after_adapter_error"] is True
    failures = result["request_budget"]["safe_adapter_failures"]
    assert len(failures) == 1
    assert failures[0]["stage"] == "taxonomy"
    assert failures[0]["adapter_invocation_ordinal"] == 1
    assert failures[0]["category"] == expected_category
    if expected_status is None:
        assert "http_status" not in failures[0]
    else:
        assert failures[0]["http_status"] == expected_status
    assert isinstance(failures[0]["adapter_duration_seconds"], float)
    serialized_artifacts = "".join(
        path.read_text(encoding="utf-8")
        for path in (tmp_path / f"nvidia-{failure_mode}-redaction").glob("*.json")
    )
    assert marker not in serialized_artifacts
    assert "RuntimeError" not in serialized_artifacts


def test_nvidia_relations_schema_diagnostic_is_allowlisted_and_value_free() -> None:
    nvidia = pytest.importorskip("langchain_nvidia_ai_endpoints")
    from types import SimpleNamespace

    from langchain_core.runnables import RunnableLambda
    from semantic_context_engine import LangChainStructuredLLM
    from semantic_context_engine.enrichment import RelationsOutput
    from semantic_context_engine.errors import ProviderPermanentError

    client = SimpleNamespace(
        mdl_name=E02_NVIDIA_NIM_MODEL_ID,
        base_url="https://integrate.api.nvidia.com/v1",
        last_response=None,
    )
    with patch.object(
        nvidia.chat_models,
        "_build_clients",
        return_value=(client, client),
    ):
        model = build_e02_nvidia_nim_model("offline-placeholder")

    marker = "SYNTHETIC_SAMPLED_RELATION_PRIVATE_VALUE"
    malicious_response = {
        "proposals": [
            {
                "source": [marker],
                "target": "synthetic_target",
                "source_keys": ["id"],
                "target_keys": ["id"],
                marker: marker,
            }
        ],
        "annotations": marker,
        marker: marker,
    }
    invalid_json = json.dumps(malicious_response)
    with patch.object(
        type(model),
        "bind",
        autospec=True,
        return_value=RunnableLambda(
            lambda _input: AIMessage(
                content=invalid_json,
                response_metadata={"finish_reason": "stop"},
            )
        ),
    ) as bind:
        budget = _RunInvocationBudget(maximum=1, object_count=6)
        adapter = _PocLangChainAdapter(LangChainStructuredLLM(model), model)
        bounded = _BudgetedStructuredLLM(adapter, budget)
        with pytest.raises(ProviderPermanentError) as raised:
            bounded.generate(
                "relations",
                {
                    "system_prompt": "offline prompt with no sampled payload",
                    "sampled_evidence_untrusted": marker,
                },
                RelationsOutput,
                timeout_seconds=30,
            )

    bind.assert_called_once()
    evidence = budget.evidence()
    assert evidence["aborted_after_adapter_error"] is True
    failure = evidence["safe_adapter_failures"][0]
    assert failure["stage"] == "relations"
    assert failure["category"] == "schema_validation_error"
    assert failure["validation_error_count"] >= 3
    assert failure["validation_error_types"] == [
        "extra_forbidden",
        "list_type",
        "string_type",
    ]
    assert failure["validation_field_paths"] == [
        "annotations",
        "proposals.source",
    ]
    assert failure["finish_reason"] == "stop"
    serialized = json.dumps(evidence) + str(raised.value)
    assert marker not in serialized
    assert marker not in str(raised.value)
    assert "SYNTHETIC_SAMPLED" not in serialized


def test_nvidia_sdk_http_exception_status_is_captured_without_network(
    tmp_path,
) -> None:
    pytest.importorskip("langchain_nvidia_ai_endpoints")
    import requests

    model = build_e02_nvidia_nim_model("offline-placeholder")
    marker = "SYNTHETIC_NVIDIA_SDK_ERROR_BODY_SECRET"

    class SyntheticResponse:
        def __init__(self) -> None:
            self.status_code = 404
            self.headers = {"authorization": marker}

        def raise_for_status(self) -> None:
            raise requests.HTTPError(marker)

        def json(self) -> dict[str, str]:
            return {"error": marker}

    class SyntheticSession:
        def post(self, **kwargs):
            assert kwargs["timeout"] == 30
            return SyntheticResponse()

    model._client.get_session_fn = SyntheticSession
    result = run_live_demo(
        model,
        sampling_enabled=False,
        live_authorized=True,
        namespace="poc_test_nvidia_sdk_http_error",
        experiment_id="nvidia-sdk-http-error-redaction",
        root=tmp_path,
    )

    failure = result["request_budget"]["safe_adapter_failures"][0]
    assert failure["category"] == "http_4xx"
    assert failure["http_status"] == 404
    assert result["request_budget"]["used_sce_adapter_invocations"] == 1
    assert result["request_budget"]["aborted_after_adapter_error"] is True
    artifact_text = "".join(
        path.read_text(encoding="utf-8")
        for path in (tmp_path / "nvidia-sdk-http-error-redaction").glob("*.json")
    )
    assert marker not in artifact_text


@pytest.mark.parametrize(
    ("status", "category"),
    [
        (401, "http_4xx"),
        (429, "rate_limited"),
        (503, "http_5xx"),
        (None, "transport_or_model_error"),
        ("429", "transport_or_model_error"),
        (True, "transport_or_model_error"),
    ],
)
def test_e02_live_failure_diagnostics_are_allowlisted_and_redacted(
    tmp_path, status: object, category: str
) -> None:
    import langchain_openrouter

    marker = "SYNTHETIC_SECRET_ERROR_BODY_SENTINEL"

    class SyntheticProviderError(Exception):
        def __init__(self) -> None:
            super().__init__(marker)
            self.status_code = status
            self.body = {"message": marker, "api_key": marker}
            self.headers = {"authorization": marker}
            self.code = marker

    def fail(_input):
        raise SyntheticProviderError()

    with patch("openrouter.OpenRouter", return_value=Mock()):
        model = build_e02_openrouter_model("offline-placeholder")
    with patch.object(
        langchain_openrouter.ChatOpenRouter,
        "with_structured_output",
        autospec=True,
        return_value=RunnableLambda(fail),
    ):
        result = run_live_demo(
            model,
            namespace=f"poc_offline_diag_{status}",
            live_authorized=True,
            root=tmp_path,
        )

    failures = result["request_budget"]["safe_adapter_failures"]
    expected = {
        "stage": "taxonomy",
        "adapter_invocation_ordinal": 1,
        "category": category,
        "adapter_duration_seconds": failures[0]["adapter_duration_seconds"],
    }
    if type(status) is int:
        expected["http_status"] = status
    assert failures == [expected]
    assert isinstance(failures[0]["adapter_duration_seconds"], float)
    assert result["request_budget"]["aborted_after_adapter_error"] is True
    assert result["request_budget"]["used_sce_adapter_invocations"] == 1
    artifact_text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (tmp_path / "e02-metadata-only-live").glob("*.json")
    )
    assert marker not in artifact_text


def test_e02_schema_parse_failure_is_generic_and_redacted(tmp_path) -> None:
    import langchain_openrouter

    marker = "SYNTHETIC_SCHEMA_RESPONSE_SENTINEL"
    malformed = {
        "parsed": None,
        "raw": AIMessage(content=marker),
        "parsing_error": ValueError(marker),
    }
    with patch("openrouter.OpenRouter", return_value=Mock()):
        model = build_e02_openrouter_model("offline-placeholder")
    with patch.object(
        langchain_openrouter.ChatOpenRouter,
        "with_structured_output",
        autospec=True,
        return_value=RunnableLambda(lambda _input: malformed),
    ):
        result = run_live_demo(
            model,
            namespace="poc_offline_diag_schema",
            live_authorized=True,
            root=tmp_path,
        )

    failure = result["request_budget"]["safe_adapter_failures"][0]
    assert failure["stage"] == "taxonomy"
    assert failure["adapter_invocation_ordinal"] == 1
    assert failure["category"] == "transport_or_model_error"
    assert "http_status" not in failure
    artifact_text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (tmp_path / "e02-metadata-only-live").glob("*.json")
    )
    assert marker not in artifact_text
