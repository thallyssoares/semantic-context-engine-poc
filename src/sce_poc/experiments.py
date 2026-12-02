"""Bounded PoC experiments; live execution only occurs after explicit injection."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path
from typing import Any, ClassVar

from semantic_context_engine import (
    DeterministicFakeLLM,
    LangChainStructuredLLM,
)
from semantic_context_engine.errors import ProviderPermanentError

from sce_poc.compile_catalog import CatalogSession
from sce_poc.database import OBJECTS, compute_ground_truth
from sce_poc.evaluation import (
    _evaluation_provenance,
    evaluate_catalog,
    load_ground_truth,
    run_full_evaluation,
)

# Pinned SCE 0.3.0 currently has at most four generation stages per object
# (taxonomy, families, synthesis, one grain correction), two attempts per
# stage, and one relationship stage. The app-owned budget is a second guard
# against a future SCE change increasing that documented bound silently.
SCE_MAX_ATTEMPTS_PER_STAGE = 2
LIVE_MAX_INPUT_PAYLOAD_BYTES = 64 * 1024
LIVE_MAX_OUTPUT_PAYLOAD_BYTES = 16 * 1024
LIVE_MAX_MODEL_TIMEOUT_SECONDS = 30.0
LIVE_MAX_MODEL_RUN_SECONDS = 300.0
E02_OPENROUTER_MODEL_ID = "particle-ai/particle-1:free"
E02_NVIDIA_NIM_MODEL_ID = "nvidia/nemotron-3.5-super-vl-120b-a12b"
E02_DIAGNOSTIC_SCE_COMMIT = "2a2d0131cebaf3efdaa2821eec67a9839cfe4afe"
E02_ROLE_ENUM_SCE_COMMIT = "37bc47966ec524c8f81dbe252a9a5f093093637d"
# Backwards-compatible name for the role-enumeration candidate used by earlier
# PoC commits. New experiment records always capture the actual installed SHA.
E02_NVIDIA_DIAGNOSTIC_SCE_COMMIT = E02_ROLE_ENUM_SCE_COMMIT
SUPPORTED_SCE_COMMITS = {
    E02_DIAGNOSTIC_SCE_COMMIT,
    E02_ROLE_ENUM_SCE_COMMIT,
}
E02_NVIDIA_SINGLE_OBJECT_KEY = "sales"
E02_NVIDIA_SINGLE_OBJECT_MAX_ADAPTER_INVOCATIONS = 8
E02_NVIDIA_MAX_OUTPUT_TOKENS = 512
E02_FREE_REQUEST_INTERVAL_SECONDS = 3.1
_SAFE_ERROR_CATEGORIES = {
    "http_4xx",
    "http_5xx",
    "http_other",
    "rate_limited",
    "model_timeout",
    "response_parse_error",
    "schema_validation_error",
    "transport_or_model_error",
}
_SAFE_STAGES = {"taxonomy", "families", "synthesis", "grain_correction", "relations"}
_SAFE_RELATIONS_ERROR_TYPES = {
    "bool_type",
    "dict_type",
    "extra_forbidden",
    "float_type",
    "int_type",
    "literal_error",
    "list_type",
    "missing",
    "model_type",
    "string_type",
    "tuple_type",
    "union_tag_invalid",
    "union_tag_not_found",
}
_SAFE_RELATIONS_ERROR_PATHS = {
    "proposals",
    "proposals.source",
    "proposals.target",
    "proposals.source_keys",
    "proposals.target_keys",
    "proposals.transformations",
    "proposals.transformations.source_transform",
    "proposals.transformations.target_transform",
    "proposals.transformations.source_path",
    "proposals.transformations.target_path",
    "proposals.conditions",
    "proposals.conditions.side",
    "proposals.conditions.column",
    "proposals.conditions.operator",
    "proposals.conditions.value",
    "annotations",
    "annotations.id",
    "annotations.answers",
    "annotations.caution",
}
_SAFE_FINISH_REASONS = {"stop", "length", "max_tokens", "max_output_tokens"}
LIVE_MAX_ADAPTER_INVOCATIONS = (
    len(OBJECTS) * 4 * SCE_MAX_ATTEMPTS_PER_STAGE + 1 * SCE_MAX_ATTEMPTS_PER_STAGE
)
E02_NVIDIA_FULL_FIXTURE_MAX_ADAPTER_INVOCATIONS = LIVE_MAX_ADAPTER_INVOCATIONS


class _PocLangChainAdapter:
    """Keep PoC diagnostics beside, not dynamically on, the SCE adapter."""

    def __init__(self, adapter: LangChainStructuredLLM, source: Any) -> None:
        self._adapter = adapter
        self._poc_safe_diagnostic_source = source

    @property
    def provider_name(self) -> str:
        return self._adapter.provider_name

    @property
    def model_name(self) -> str:
        return self._adapter.model_name

    @property
    def prompt_version(self) -> str:
        return self._adapter.prompt_version

    @property
    def request_count(self) -> int:
        return self._adapter.request_count

    @property
    def stage_calls(self) -> dict[str, int]:
        return self._adapter.stage_calls

    @property
    def retry_count(self) -> int:
        return self._adapter.retry_count

    @property
    def usage_totals(self) -> dict[str, int]:
        return self._adapter.usage_totals

    @property
    def last_usage(self) -> dict[str, int]:
        return self._adapter.last_usage

    @property
    def total_duration_seconds(self) -> float:
        return self._adapter.total_duration_seconds

    def generate(
        self,
        stage: str,
        context: Mapping[str, Any],
        schema: Mapping[str, Any],
        *,
        timeout_seconds: float,
    ) -> Mapping[str, Any]:
        return self._adapter.generate(
            stage, context, schema, timeout_seconds=timeout_seconds
        )


class _RunInvocationBudget:
    def __init__(
        self,
        maximum: int,
        *,
        object_count: int = len(OBJECTS),
        minimum_invocation_interval_seconds: float = 0.0,
    ) -> None:
        self.maximum = maximum
        self.object_count = object_count
        self.minimum_invocation_interval_seconds = max(
            0.0, minimum_invocation_interval_seconds
        )
        self.used = 0
        self.started_at = time.monotonic()
        self.last_invocation_at: float | None = None
        self.input_bytes = 0
        self.max_input_bytes = 0
        self.rejected_oversize = 0
        self.rejected_oversize_output = 0
        self.aborted = False
        self.safe_adapter_failures: list[dict[str, Any]] = []

    def charge(self, stage: str, context: Any, schema: Any) -> int:
        if self.aborted:
            raise ProviderPermanentError(
                "PoC model run stopped after an earlier adapter failure"
            )
        if time.monotonic() - self.started_at >= LIVE_MAX_MODEL_RUN_SECONDS:
            self.abort()
            raise ProviderPermanentError("PoC model run wall-time budget exhausted")
        try:
            schema_factory = getattr(schema, "model_json_schema", None)
            if callable(schema_factory):
                schema = schema_factory()
            payload_bytes = _serialized_json_size(
                {"stage": stage, "context": context, "schema": schema},
                stop_after=LIVE_MAX_INPUT_PAYLOAD_BYTES,
            )
        except Exception:  # noqa: BLE001 - malformed inputs must fail closed without echoing details.
            self.aborted = True
            raise ProviderPermanentError(
                "PoC model input could not be serialized within its safety budget"
            ) from None
        if payload_bytes > LIVE_MAX_INPUT_PAYLOAD_BYTES:
            self.rejected_oversize += 1
            self.aborted = True
            raise ProviderPermanentError(
                "PoC model input exceeds the 65536-byte safety limit"
            )
        if self.used >= self.maximum:
            raise ProviderPermanentError(
                "PoC structured-model invocation budget exhausted"
            )
        if self.last_invocation_at is not None:
            remaining_interval = self.minimum_invocation_interval_seconds - (
                time.monotonic() - self.last_invocation_at
            )
            if remaining_interval > 0:
                time.sleep(remaining_interval)
            if time.monotonic() - self.started_at >= LIVE_MAX_MODEL_RUN_SECONDS:
                self.abort()
                raise ProviderPermanentError("PoC model run wall-time budget exhausted")
        self.used += 1
        self.last_invocation_at = time.monotonic()
        self.input_bytes += payload_bytes
        self.max_input_bytes = max(self.max_input_bytes, payload_bytes)
        return payload_bytes

    def abort(self) -> None:
        self.aborted = True

    def record_safe_failure(
        self,
        stage: str,
        ordinal: int,
        duration_seconds: float,
        diagnostic: Any,
    ) -> None:
        """Record fixed categories and numeric metadata, never exception text."""
        safe_stage = (
            stage if type(stage) is str and stage in _SAFE_STAGES else "unknown_stage"
        )
        category = "transport_or_model_error"
        status = None
        if isinstance(diagnostic, dict):
            candidate_category = diagnostic.get("category")
            if (
                type(candidate_category) is str
                and candidate_category in _SAFE_ERROR_CATEGORIES
            ):
                category = candidate_category
            candidate_status = diagnostic.get("http_status")
            if type(candidate_status) is int and 100 <= candidate_status <= 599:
                status = candidate_status
        failure: dict[str, Any] = {
            "stage": safe_stage,
            "adapter_invocation_ordinal": ordinal,
            "category": category,
            "adapter_duration_seconds": round(max(0.0, duration_seconds), 3),
        }
        if status is not None:
            failure["http_status"] = status
        if category == "schema_validation_error" and isinstance(diagnostic, dict):
            count = diagnostic.get("validation_error_count")
            if type(count) is int and 1 <= count <= 100:
                failure["validation_error_count"] = count
                if diagnostic.get("validation_error_count_capped") is True:
                    failure["validation_error_count_capped"] = True
            error_types = diagnostic.get("validation_error_types")
            if isinstance(error_types, list):
                safe_types = sorted(
                    {
                        value
                        for value in error_types
                        if type(value) is str and value in _SAFE_RELATIONS_ERROR_TYPES
                    }
                )[: len(_SAFE_RELATIONS_ERROR_TYPES)]
                if safe_types:
                    failure["validation_error_types"] = safe_types
            field_paths = diagnostic.get("validation_field_paths")
            if isinstance(field_paths, list):
                safe_paths = sorted(
                    {
                        value
                        for value in field_paths
                        if type(value) is str and value in _SAFE_RELATIONS_ERROR_PATHS
                    }
                )[: len(_SAFE_RELATIONS_ERROR_PATHS)]
                if safe_paths:
                    failure["validation_field_paths"] = safe_paths
            finish_reason = diagnostic.get("finish_reason")
            if type(finish_reason) is str and finish_reason in _SAFE_FINISH_REASONS:
                failure["finish_reason"] = finish_reason
        self.safe_adapter_failures.append(failure)

    def evidence(self) -> dict[str, Any]:
        return {
            "max_sce_adapter_invocations": self.maximum,
            "used_sce_adapter_invocations": self.used,
            "remaining_sce_adapter_invocations": self.maximum - self.used,
            "object_count": self.object_count,
            "max_sce_attempts_per_stage": SCE_MAX_ATTEMPTS_PER_STAGE,
            "max_input_payload_bytes_per_invocation": LIVE_MAX_INPUT_PAYLOAD_BYTES,
            "max_accepted_output_payload_bytes_per_invocation": LIVE_MAX_OUTPUT_PAYLOAD_BYTES,
            "max_timeout_passed_to_adapter_seconds": LIVE_MAX_MODEL_TIMEOUT_SECONDS,
            "max_model_run_wall_seconds": LIVE_MAX_MODEL_RUN_SECONDS,
            "minimum_seconds_between_adapter_invocations": (
                self.minimum_invocation_interval_seconds
            ),
            "elapsed_model_run_wall_seconds": round(
                time.monotonic() - self.started_at, 3
            ),
            "used_input_payload_bytes": self.input_bytes,
            "max_observed_input_payload_bytes": self.max_input_bytes,
            "rejected_oversize_payloads": self.rejected_oversize,
            "rejected_oversize_outputs": self.rejected_oversize_output,
            "aborted_after_adapter_error": self.aborted,
            "safe_adapter_failures": list(self.safe_adapter_failures),
            "transport_requests": "bounded only if the injected model honors its client limits",
        }


class _BudgetedStructuredLLM:
    """Share one app-local adapter-invocation budget across model layers."""

    def __init__(self, adapter: Any, budget: _RunInvocationBudget) -> None:
        self._adapter = adapter
        self._budget = budget

    def __getattr__(self, name: str) -> Any:
        return getattr(self._adapter, name)

    def generate(self, stage, context, schema, *, timeout_seconds):
        self._budget.charge(stage, context, schema)
        try:
            bounded_timeout = min(
                float(timeout_seconds), LIVE_MAX_MODEL_TIMEOUT_SECONDS
            )
        except (TypeError, ValueError):
            self._budget.abort()
            raise ProviderPermanentError("PoC model timeout was invalid") from None
        if bounded_timeout <= 0:
            self._budget.abort()
            raise ProviderPermanentError("PoC model timeout must be positive")
        call_started = time.monotonic()
        try:
            response = self._adapter.generate(
                stage, context, schema, timeout_seconds=bounded_timeout
            )
        except ProviderPermanentError:
            self._budget.abort()
            self._record_safe_failure(stage, call_started)
            raise ProviderPermanentError(
                "PoC model invocation failed; remaining model calls are stopped"
            ) from None
        except Exception:  # noqa: BLE001 - sanitize every adapter failure and fail closed.
            # Fail closed for this run: SCE may continue processing other
            # objects, but this wrapper will not issue any more model calls.
            self._budget.abort()
            self._record_safe_failure(stage, call_started)
            raise ProviderPermanentError(
                "PoC model invocation failed; remaining model calls are stopped"
            ) from None
        try:
            response_bytes = _serialized_json_size(
                response, stop_after=LIVE_MAX_OUTPUT_PAYLOAD_BYTES
            )
        except Exception:  # noqa: BLE001 - do not expose model-return serialization errors.
            self._budget.abort()
            raise ProviderPermanentError(
                "PoC model output could not be serialized within its safety budget"
            ) from None
        if response_bytes > LIVE_MAX_OUTPUT_PAYLOAD_BYTES:
            self._budget.rejected_oversize_output += 1
            self._budget.abort()
            raise ProviderPermanentError(
                "PoC model output exceeds the 16384-byte acceptance limit"
            )
        return response

    def _record_safe_failure(self, stage: str, started_at: float) -> None:
        diagnostic = None
        try:
            source = getattr(self._adapter, "_poc_safe_diagnostic_source", None)
            candidate = getattr(source, "_poc_last_safe_failure", None)
            if isinstance(candidate, dict):
                # Copy only fixed-shape scalar fields; never stringify the
                # exception, response, or any provider-controlled value.
                diagnostic = {
                    key: candidate.get(key)
                    for key in (
                        "category",
                        "http_status",
                        "validation_error_count",
                        "validation_error_count_capped",
                        "validation_error_types",
                        "validation_field_paths",
                        "finish_reason",
                    )
                }
        except Exception:  # noqa: BLE001 - diagnostics must never mask the provider error.
            diagnostic = None
        self._budget.record_safe_failure(
            stage,
            self._budget.used,
            time.monotonic() - started_at,
            diagnostic,
        )


def _json_default(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _serialized_json_size(value: Any, *, stop_after: int | None = None) -> int:
    encoder = json.JSONEncoder(
        ensure_ascii=False,
        sort_keys=True,
        default=_json_default,
        separators=(",", ":"),
    )
    total = 0
    for chunk in encoder.iterencode(value):
        total += len(chunk.encode("utf-8"))
        if stop_after is not None and total > stop_after:
            return total
    return total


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
        return _PocLangChainAdapter(LangChainStructuredLLM(model), model)
    if callable(getattr(model, "generate", None)):
        return model
    try:
        return _PocLangChainAdapter(LangChainStructuredLLM(model), model)
    except ImportError as exc:
        raise RuntimeError(
            "Install the PoC live extra to use an instantiated LangChain model"
        ) from exc


def build_e02_openrouter_model(api_key: str) -> Any:
    """Build the reviewed free E02 client without reading env or making requests."""
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("a non-empty OpenRouter key value is required")
    try:
        from langchain_openrouter import ChatOpenRouter
        from openrouter import OpenRouter
    except ModuleNotFoundError as exc:
        if exc.name not in {"langchain_openrouter", "openrouter"}:
            raise
        raise RuntimeError(
            "Install the PoC live extra to build the E02 OpenRouter model"
        ) from exc
    from langchain_core.runnables import RunnableLambda
    from pydantic import PrivateAttr, SecretStr

    class _StrictE02ChatOpenRouter(ChatOpenRouter):
        """Keep the SCE bridge's default structured call on strict JSON Schema."""

        _poc_last_safe_failure: dict[str, Any] | None = PrivateAttr(default=None)

        def with_structured_output(
            self,
            schema=None,
            *,
            method: str = "json_schema",
            include_raw: bool = False,
            strict: bool | None = True,
            **kwargs: Any,
        ):
            if method != "json_schema" or strict is False:
                raise ValueError("E02 requires strict JSON Schema structured output")
            self._poc_last_safe_failure = None
            runnable = super().with_structured_output(
                schema,
                method="json_schema",
                include_raw=include_raw,
                strict=True,
                **kwargs,
            )

            def invoke_with_safe_diagnostic(input, config=None):
                try:
                    if config is None:
                        return runnable.invoke(input)
                    return runnable.invoke(input, config=config)
                except Exception as exc:
                    try:
                        status = getattr(exc, "status_code", None)
                    except Exception:  # noqa: BLE001 - omit exotic error properties.
                        status = None
                    if type(status) is not int or not 100 <= status <= 599:
                        status = None
                    if status == 429:
                        category = "rate_limited"
                    elif status is not None and 400 <= status <= 499:
                        category = "http_4xx"
                    elif status is not None and 500 <= status <= 599:
                        category = "http_5xx"
                    elif status is not None:
                        category = "http_other"
                    else:
                        category = "transport_or_model_error"
                    self._poc_last_safe_failure = {
                        "category": category,
                        "http_status": status,
                    }
                    raise

            return RunnableLambda(invoke_with_safe_diagnostic)

    transport = OpenRouter(
        api_key=api_key,
        retry_config=None,
        timeout_ms=30_000,
    )
    return _StrictE02ChatOpenRouter(
        model=E02_OPENROUTER_MODEL_ID,
        api_key=SecretStr(api_key),
        client=transport,
        temperature=0,
        max_tokens=512,
        max_retries=0,
        timeout=30_000,
        openrouter_provider={
            "allow_fallbacks": False,
            "require_parameters": True,
            "zdr": True,
        },
    )


def _safe_relations_validation_details(
    error: Any, schema_name: Any, response: Any
) -> dict[str, Any]:
    """Extract only fixed Pydantic metadata for the RelationsOutput schema."""
    if schema_name != "RelationsOutput":
        return {}
    try:
        errors = error.errors(
            include_input=False, include_context=False, include_url=False
        )
    except Exception:  # noqa: BLE001 - malformed diagnostics must be omitted.
        errors = []
    result: dict[str, Any] = {}
    if errors:
        result["validation_error_count"] = min(len(errors), 100)
        if len(errors) > 100:
            result["validation_error_count_capped"] = True
        types: set[str] = set()
        paths: set[str] = set()
        for item in errors[:100]:
            if not isinstance(item, dict):
                continue
            error_type = item.get("type")
            if type(error_type) is str and error_type in _SAFE_RELATIONS_ERROR_TYPES:
                types.add(error_type)
            location = item.get("loc")
            if not isinstance(location, (list, tuple)):
                continue
            # Array offsets are discarded; only an exact fixed schema path survives.
            normalized = tuple(part for part in location if type(part) is not int)
            if not normalized or any(type(part) is not str for part in normalized):
                continue
            path = ".".join(normalized)
            if path in _SAFE_RELATIONS_ERROR_PATHS:
                paths.add(path)
        if types:
            result["validation_error_types"] = sorted(types)
        if paths:
            result["validation_field_paths"] = sorted(paths)
    metadata = getattr(response, "response_metadata", None)
    if isinstance(metadata, Mapping):
        finish_reason = metadata.get("finish_reason") or metadata.get("stop_reason")
        if type(finish_reason) is str and finish_reason in _SAFE_FINISH_REASONS:
            result["finish_reason"] = finish_reason
    return result


def _validate_nvidia_output_token_cap(max_output_tokens: int) -> int:
    if (
        isinstance(max_output_tokens, bool)
        or not isinstance(max_output_tokens, int)
        or not 1 <= max_output_tokens <= 8192
    ):
        raise ValueError("max_output_tokens must be an integer from 1 to 8192")
    return max_output_tokens


def build_e02_nvidia_nim_model(
    api_key: str, *, max_output_tokens: int = E02_NVIDIA_MAX_OUTPUT_TOKENS
) -> Any:
    """Build a bounded, single-inference NVIDIA NIM LangChain model offline.

    This factory never reads environment variables or invokes the provider. The
    caller owns the key and must separately authorize any live run.
    """
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("a non-empty NVIDIA API key value is required")
    output_token_cap = _validate_nvidia_output_token_cap(max_output_tokens)
    try:
        from langchain_nvidia_ai_endpoints import ChatNVIDIA
    except ModuleNotFoundError as exc:
        if exc.name != "langchain_nvidia_ai_endpoints":
            raise
        raise RuntimeError(
            "Install the PoC NVIDIA extra to build the NVIDIA NIM model"
        ) from exc
    from threading import Lock

    from langchain_core.exceptions import OutputParserException
    from langchain_core.output_parsers import JsonOutputParser
    from langchain_core.runnables import RunnableLambda
    from pydantic import PrivateAttr, ValidationError
    from requests.exceptions import Timeout as RequestsTimeout

    class _SingleRequestStrictChatNVIDIA(ChatNVIDIA):
        """Adapt SCE include_raw contract without ChatNVIDIA fallback requests."""

        _poc_e02_strict_schema_adapter: ClassVar[bool] = True
        _poc_last_safe_failure: dict[str, Any] | None = PrivateAttr(default=None)
        _poc_request_lock: Any = PrivateAttr(default_factory=Lock)

        def with_structured_output(
            self,
            schema,
            *,
            include_raw: bool = False,
            **kwargs: Any,
        ):
            if kwargs:
                raise ValueError("NVIDIA E02 accepts only strict JSON-Schema output")
            if type(include_raw) is not bool:
                raise ValueError("include_raw must be a boolean")
            schema_factory = getattr(schema, "model_json_schema", None)
            validator = getattr(schema, "model_validate", None)
            if not callable(schema_factory) or not callable(validator):
                raise TypeError("NVIDIA E02 requires an SCE Pydantic schema")
            schema_value = schema_factory()
            schema_name = getattr(schema, "__name__", "sce_response")
            bound = self.bind(
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "schema": schema_value,
                        "strict": True,
                    },
                }
            )
            parser = JsonOutputParser()

            def invoke_once_under_lock(
                input: Any, config: Any = None
            ) -> dict[str, Any]:
                self._poc_last_safe_failure = None
                client = getattr(self, "_client", None)
                previous_response = getattr(client, "last_response", None)
                message = None
                try:
                    message = (
                        bound.invoke(input)
                        if config is None
                        else bound.invoke(input, config=config)
                    )
                    parsed = parser.invoke(message)
                    validated = validator(parsed)
                    return {
                        "parsed": validated.model_dump(mode="python"),
                        "raw": None,
                        "parsing_error": None,
                    }
                except Exception as exc:
                    status = None
                    try:
                        response = getattr(client, "last_response", None)
                        if response is not previous_response:
                            candidate_status = getattr(response, "status_code", None)
                            if (
                                type(candidate_status) is int
                                and 400 <= candidate_status <= 599
                            ):
                                status = candidate_status
                    except Exception:  # noqa: BLE001 - diagnostics never mask provider errors.
                        status = None
                    if status is None:
                        try:
                            candidate_status = getattr(exc, "status_code", None)
                        except Exception:  # noqa: BLE001 - omit exotic error properties.
                            candidate_status = None
                        if (
                            type(candidate_status) is int
                            and 400 <= candidate_status <= 599
                        ):
                            status = candidate_status
                    if status == 429:
                        category = "rate_limited"
                    elif status is not None and 400 <= status <= 499:
                        category = "http_4xx"
                    elif status is not None and 500 <= status <= 599:
                        category = "http_5xx"
                    elif status is not None:
                        category = "http_other"
                    elif isinstance(exc, (TimeoutError, RequestsTimeout)):
                        category = "model_timeout"
                    elif isinstance(exc, OutputParserException):
                        category = "response_parse_error"
                    elif isinstance(exc, ValidationError):
                        category = "schema_validation_error"
                    else:
                        category = "transport_or_model_error"
                    self._poc_last_safe_failure = {
                        "category": category,
                        "http_status": status,
                    }
                    if category == "schema_validation_error":
                        self._poc_last_safe_failure.update(
                            _safe_relations_validation_details(
                                exc, getattr(schema, "__name__", None), message
                            )
                        )
                    raise

            def invoke_once(input: Any, config: Any = None) -> dict[str, Any]:
                # The SDK's last_response is mutable client state. Serialize the
                # call and status read so another SCE invocation cannot replace
                # the response between the request and its safe classification.
                with self._poc_request_lock:
                    return invoke_once_under_lock(input, config)

            # One bound model invocation, one parser. No alternate format,
            # tool-call retry, or hidden second model invocation is attempted.
            return RunnableLambda(invoke_once)

    nvidia_model_type: Any = _SingleRequestStrictChatNVIDIA
    return nvidia_model_type(
        model=E02_NVIDIA_NIM_MODEL_ID,
        nvidia_api_key=api_key,
        temperature=0,
        max_completion_tokens=output_token_cap,
        model_kwargs={"reasoning_effort": "none"},
        usage_telemetry_enabled=False,
        timeout=30,
    )


def _is_deterministic_fake(model: Any) -> bool:
    model_name = getattr(model, "model_name", None) or getattr(model, "model", "")
    return getattr(model, "provider_name", None) == "fake" or (
        type(model_name) is str and model_name.startswith("deterministic-fake")
    )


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


def _minimum_interval_for_models(models: tuple[Any, ...]) -> float:
    if any(
        model is not None
        and getattr(model, "model_name", None) == E02_OPENROUTER_MODEL_ID
        for model in models
    ):
        return E02_FREE_REQUEST_INTERVAL_SECONDS
    return 0.0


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


def _installed_sce_commit() -> str:
    """Return installed SCE VCS commit metadata, never infer from its version."""
    try:
        direct_url = distribution("semantic-context-engine").read_text(
            "direct_url.json"
        )
        if not direct_url:
            return "unknown"
        metadata = json.loads(direct_url)
    except (PackageNotFoundError, json.JSONDecodeError, OSError):
        return "unknown"
    vcs_info = metadata.get("vcs_info") if isinstance(metadata, dict) else None
    commit = vcs_info.get("commit_id") if isinstance(vcs_info, dict) else None
    return (
        commit
        if type(commit) is str and re.fullmatch(r"[a-f0-9]{40}", commit)
        else "unknown"
    )


def _require_supported_sce_commit() -> str:
    commit = _installed_sce_commit()
    if commit not in SUPPORTED_SCE_COMMITS:
        raise RuntimeError(
            "Install exactly one supported SCE revision with the "
            "[sce-diagnostic] or [sce-role-enum] extra; refusing an unknown pin"
        )
    return commit


def _truth_for_object_scope(
    truth: dict[str, Any], object_keys: list[str]
) -> dict[str, Any]:
    """Limit catalog-quality checks to the objects compiled in this run."""
    scoped = dict(truth)
    selected = set(object_keys)
    for field in (
        "object_columns",
        "expected_grains",
        "expected_time_columns",
        "expected_column_roles",
        "expected_formulas",
        "expected_hierarchies",
        "expected_human_overrides",
    ):
        value = truth.get(field)
        if isinstance(value, dict):
            scoped[field] = {
                key: item for key, item in value.items() if key in selected
            }
    for field in (
        "expected_safe_relationships",
        "expected_unsafe_relationships",
        "expected_negative_relationships",
    ):
        rows = truth.get(field)
        if isinstance(rows, list):
            scoped[field] = [
                row
                for row in rows
                if (
                    isinstance(row, dict)
                    and row.get("source") in selected
                    and row.get("target") in selected
                )
                or (
                    isinstance(row, (list, tuple))
                    and len(row) >= 2
                    and row[0] in selected
                    and row[1] in selected
                )
            ]
    return scoped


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
    object_scope: list[str] | None = None,
    fail_fast: bool = False,
    relations_enabled: bool = True,
    configured_max_output_tokens: int | None = None,
) -> dict[str, Any]:
    sce_commit = _require_supported_sce_commit()
    out = _artifact_dir(experiment_id, root)
    sql_actual = compute_ground_truth(session.connection)
    structural = session.structural_snapshot()
    semantic = session.semantic_catalog()
    # E08: close the DuckDB connection before any runtime call.
    runtime = session.runtime(close_database=True)
    truth = load_ground_truth()
    evaluation_report = report if relations_enabled else None
    evaluation = run_full_evaluation(
        sql_actual,
        structural,
        semantic,
        truth,
        report=evaluation_report,
        overrides_applied=overrides_applied,
    )
    scope_keys = object_scope or [item["key"] for item in OBJECTS]
    if set(scope_keys) != {item["key"] for item in OBJECTS}:
        evaluation["catalog_evaluation"] = evaluate_catalog(
            structural,
            semantic,
            _truth_for_object_scope(truth, scope_keys),
            evaluation_report,
            overrides_applied=overrides_applied,
        )
    try:
        sce_version = version("semantic-context-engine")
    except PackageNotFoundError:
        sce_version = "unknown"
    config = {
        "experiment_id": experiment_id,
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "sce_version": sce_version,
        "sce_commit": sce_commit,
        "object_scope": scope_keys,
        "fail_fast": fail_fast,
        "overrides_applied": overrides_applied,
        "relations_enabled": relations_enabled,
        "configured_max_output_tokens": configured_max_output_tokens,
        "provider_model": model if isinstance(model, dict) else _model_evidence(model),
        "dataset_revision": truth.get("dataset_revision"),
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
    evaluation["evaluation_provenance"] = _evaluation_provenance(
        out,
        (
            "experiment_config.json",
            "structural.json",
            "semantic.json",
            "compilation_report.json",
        ),
    )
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
    objects: list[dict[str, str]] | None = None,
    fail_fast: bool = False,
    relations_enabled: bool = True,
    configured_max_output_tokens: int | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Run against caller-owned, pre-instantiated model(s); no factory or env routing."""
    if llm is None and enrichment_llm is None:
        raise ValueError(
            "Pass an already-instantiated StructuredLLM or LangChain BaseChatModel"
        )
    _require_supported_sce_commit()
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
    if type(fail_fast) is not bool or type(relations_enabled) is not bool:
        raise ValueError("fail_fast and relations_enabled must be booleans")
    if configured_max_output_tokens is not None and (
        isinstance(configured_max_output_tokens, bool)
        or not isinstance(configured_max_output_tokens, int)
        or not 1 <= configured_max_output_tokens <= 8192
    ):
        raise ValueError(
            "configured_max_output_tokens must be an integer from 1 to 8192"
        )
    canonical_objects = {item["key"]: dict(item) for item in OBJECTS}
    selected_objects = (
        [dict(item) for item in OBJECTS]
        if objects is None
        else [dict(item) for item in objects]
    )
    selected_keys: list[str] = []
    for item in selected_objects:
        key = item.get("key")
        if type(key) is not str or canonical_objects.get(key) != item:
            raise ValueError(
                "objects must be a non-empty subset of the canonical synthetic fixture"
            )
        selected_keys.append(key)
    if not selected_objects or len(set(selected_keys)) != len(selected_objects):
        raise ValueError(
            "objects must be a non-empty subset of the canonical synthetic fixture"
        )
    selected_llm = _safe_model(llm)
    selected_enrichment = _safe_model(enrichment_llm)
    selected_relations = _safe_model(relations_llm)
    raw_models = (selected_llm, selected_enrichment, selected_relations)
    invocation_budget = _RunInvocationBudget(
        max_adapter_invocations,
        object_count=len(selected_objects),
        minimum_invocation_interval_seconds=_minimum_interval_for_models(raw_models),
    )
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
        objects=selected_objects,
    )
    started = time.perf_counter()
    try:
        report = session.sync(
            enrich=True,
            relations=relations_enabled,
            fail_fast=fail_fast,
        )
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
            object_scope=[item["key"] for item in selected_objects],
            fail_fast=fail_fast,
            relations_enabled=relations_enabled,
            configured_max_output_tokens=configured_max_output_tokens,
        )
        result["request_budget"] = invocation_budget.evidence()
        result["live_provider_executed"] = any(
            not _is_deterministic_fake(model) for model in selected_models
        )
        result["model_executed"] = True
        return result
    finally:
        session.close()


def run_e02_nvidia_single_object(
    model: Any,
    *,
    live_authorized: bool = False,
    root: Path | None = None,
    max_output_tokens: int = E02_NVIDIA_MAX_OUTPUT_TOKENS,
) -> dict[str, Any]:
    """Prepare E02's one-object NVIDIA diagnostic; never constructs or invokes a provider.

    A live caller must inject the model from ``build_e02_nvidia_nim_model`` and
    separately obtain maintainer authorization. Deterministic fakes are allowed
    for offline verification.
    """
    if model is None:
        raise ValueError(
            "an already-instantiated NVIDIA model or deterministic fake is required"
        )
    output_token_cap = _validate_nvidia_output_token_cap(max_output_tokens)
    if not _is_deterministic_fake(model):
        model_id = getattr(model, "model", None) or getattr(model, "model_name", None)
        if (
            model_id != E02_NVIDIA_NIM_MODEL_ID
            or getattr(model, "max_tokens", None) != output_token_cap
            or getattr(type(model), "_poc_e02_strict_schema_adapter", False) is not True
        ):
            raise ValueError(
                f"E02 requires the configured strict-schema NVIDIA model with a {output_token_cap}-token cap"
            )
        if _installed_sce_commit() not in SUPPORTED_SCE_COMMITS:
            raise RuntimeError(
                "E02 requires an explicitly pinned diagnostic or role-enum SCE commit"
            )
    sales = next(
        item for item in OBJECTS if item["key"] == E02_NVIDIA_SINGLE_OBJECT_KEY
    )
    return run_live_demo(
        model,
        sampling_enabled=False,
        live_authorized=live_authorized,
        namespace="e02_nvidia_single_object",
        experiment_id="e02-nvidia-single-object",
        max_adapter_invocations=E02_NVIDIA_SINGLE_OBJECT_MAX_ADAPTER_INVOCATIONS,
        objects=[dict(sales)],
        fail_fast=True,
        relations_enabled=False,
        configured_max_output_tokens=output_token_cap,
        root=root,
    )


def run_e02_nvidia_full_fixture(
    model: Any,
    *,
    live_authorized: bool = False,
    root: Path | None = None,
    max_output_tokens: int = E02_NVIDIA_MAX_OUTPUT_TOKENS,
) -> dict[str, Any]:
    """Prepare the six-object, metadata-only NVIDIA comparison.

    The caller must inject the already-built, strict-schema NVIDIA model and
    separately authorize live use. Deterministic fakes are allowed offline.
    The invocation ceiling counts SCE adapter calls, not SDK/HTTP requests.
    """
    if model is None:
        raise ValueError(
            "an already-instantiated NVIDIA model or deterministic fake is required"
        )
    output_token_cap = _validate_nvidia_output_token_cap(max_output_tokens)
    if not _is_deterministic_fake(model):
        model_id = getattr(model, "model", None) or getattr(model, "model_name", None)
        if (
            model_id != E02_NVIDIA_NIM_MODEL_ID
            or getattr(model, "max_tokens", None) != output_token_cap
            or getattr(type(model), "_poc_e02_strict_schema_adapter", False) is not True
        ):
            raise ValueError(
                f"E02 requires the configured strict-schema NVIDIA model with a {output_token_cap}-token cap"
            )
        if _installed_sce_commit() not in SUPPORTED_SCE_COMMITS:
            raise RuntimeError(
                "E02 requires an explicitly pinned diagnostic or role-enum SCE commit"
            )
    return run_live_demo(
        model,
        sampling_enabled=False,
        live_authorized=live_authorized,
        namespace="e02_nvidia_full_fixture",
        experiment_id="e02-nvidia-six-object",
        max_adapter_invocations=E02_NVIDIA_FULL_FIXTURE_MAX_ADAPTER_INVOCATIONS,
        objects=[dict(item) for item in OBJECTS],
        fail_fast=True,
        relations_enabled=True,
        configured_max_output_tokens=output_token_cap,
        root=root,
    )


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
