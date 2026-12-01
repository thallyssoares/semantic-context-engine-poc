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

from sce_poc.experiments import run_live_demo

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
        injected_client = openrouter_sdk.OpenRouter(
            api_key="offline-test-placeholder",
            retry_config=None,
            timeout_ms=30_000,
        )
        model = openrouter.ChatOpenRouter(
            model="openai/gpt-4.1-nano",
            api_key="offline-test-placeholder",
            client=injected_client,
            temperature=0,
            max_tokens=512,
            max_retries=0,
            timeout=30_000,
            openrouter_provider={
                "order": ["Azure"],
                "allow_fallbacks": False,
                "require_parameters": True,
                "zdr": True,
            },
        )
    client_factory.assert_called_once()
    assert client_factory.call_args.kwargs == {
        "api_key": "offline-test-placeholder",
        "retry_config": None,
        "timeout_ms": 30_000,
    }
    assert model.client is injected_client
    assert model.model_name == "openai/gpt-4.1-nano"
    assert model.temperature == 0
    assert model.max_tokens == 512
    assert model.max_retries == 0
    assert model.request_timeout == 30_000
    assert model.openrouter_provider == {
        "order": ["Azure"],
        "allow_fallbacks": False,
        "require_parameters": True,
        "zdr": True,
    }
    request_params = model._default_params
    assert request_params["max_tokens"] == 512
    assert request_params["provider"] == model.openrouter_provider
    structured = model.with_structured_output(
        SmokeOutput, method="json_schema", include_raw=True
    )
    assert callable(structured.invoke)
    assert sdk_client.mock_calls == []
