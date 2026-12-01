"""A true BaseChatModel test double exercises the optional public bridge locally."""

from __future__ import annotations

import json
from unittest.mock import Mock, patch

import pytest

langchain_core = pytest.importorskip("langchain_core")
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, PrivateAttr

from sce_poc.experiments import (
    E02_NVIDIA_NIM_MODEL_ID,
    E02_OPENROUTER_MODEL_ID,
    build_e02_nvidia_nim_model,
    build_e02_openrouter_model,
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


def test_nvidia_nim_structured_adapter_stops_on_single_safe_error(tmp_path) -> None:
    nvidia = pytest.importorskip("langchain_nvidia_ai_endpoints")
    from types import SimpleNamespace

    from langchain_core.runnables import RunnableLambda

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

    marker = "SYNTHETIC_NVIDIA_ERROR_BODY_SECRET"

    class SyntheticHTTPError(Exception):
        def __init__(self) -> None:
            super().__init__(marker)
            self.body = {"error": marker}
            self.headers = {"authorization": marker}

    def fail(_input):
        raise SyntheticHTTPError()

    with patch.object(
        type(model), "bind", autospec=True, return_value=RunnableLambda(fail)
    ) as bind:
        result = run_live_demo(
            model,
            sampling_enabled=False,
            live_authorized=True,
            namespace="poc_test_nvidia_error",
            experiment_id="nvidia-error-redaction",
            root=tmp_path,
        )
    bind.assert_called_once()
    assert result["request_budget"]["used_sce_adapter_invocations"] == 1
    assert result["request_budget"]["aborted_after_adapter_error"] is True
    failures = result["request_budget"]["safe_adapter_failures"]
    assert len(failures) == 1
    assert failures[0]["stage"] == "taxonomy"
    assert failures[0]["adapter_invocation_ordinal"] == 1
    assert failures[0]["category"] == "transport_or_model_error"
    assert "http_status" not in failures[0]
    assert isinstance(failures[0]["adapter_duration_seconds"], float)
    serialized_artifacts = "".join(
        path.read_text(encoding="utf-8")
        for path in (tmp_path / "nvidia-error-redaction").glob("*.json")
    )
    assert marker not in serialized_artifacts
    assert "SyntheticHTTPError" not in serialized_artifacts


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
