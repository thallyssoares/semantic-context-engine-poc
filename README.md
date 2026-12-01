# Semantic Context Engine consumer PoC

This is a small synthetic retail analytics consumer of Semantic Context Engine (SCE) **0.3.0**, pinned to commit `52bef8ad2e00f1730b0b6d13c812005252a6dc73`. It installs SCE as a normal Git dependency; no SCE source, example, or test code is copied into this repository.

## Install and run without a provider

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install .
sce-poc-e01
sce-poc-e03
sce-poc-e04
sce-poc-e05
sce-poc-e07
python examples/consume_catalog.py
pytest
```

`runs/` stores local JSON evidence and is ignored by Git. E01 computes independent SQL ground truth, publishes a structural catalog, closes DuckDB, then reads the same storage through SCE's runtime view. E03 profiles approved aggregate columns; E04 samples only the synthetic fixture columns listed in `config/sampling.yaml`. Both use SCE's deterministic fake model so they exercise policy and telemetry without claiming live-model quality improvements. E05 syncs the same storage twice, then adds a structural column and checks the resulting update. E07 sends the 250-column synthetic object through the deterministic fake model as a completeness control; it makes no provider request and does not establish live-model completeness.

## BYOL and the live example

The application instantiates its own model and passes that object to `sce_poc.experiments.run_live_demo`. The function accepts either an SCE `StructuredLLM` or an already-instantiated LangChain `BaseChatModel`; the SCE LangChain bridge is constructed only for the latter. Separate `enrichment_llm` and `relations_llm` arguments allow separate consumer-owned instances. The default is no sampling. The executable `examples/run_live.py` intentionally makes no provider request; it exports `main_with_model(model)` for an application to call after choosing and authorizing a model.

Optional live dependencies can be installed with `python -m pip install '.[live]'`. Example application code (provider/model choice and credentials belong to the caller):

```python
from langchain.chat_models import init_chat_model
from sce_poc.experiments import run_live_demo

model = init_chat_model("provider:model-id", temperature=0, max_retries=0)
result = run_live_demo(model, sampling_enabled=False, live_authorized=True)
print(result["report"]["status"])
```

This PoC has **not** selected a provider/model for execution or made a live request. No provider credentials are included. `run_live_demo` rejects non-test models unless the caller explicitly passes `live_authorized=True`; only do so after maintainer approval for the selected provider/model, request limit and budget. A consumer must report provider, exact model, usage and latency available from its adapter. SCE bridge invocation counts do not prove underlying transport requests when a model retries or routes internally.

For a first, metadata-only E02, the proposed reviewable configuration is OpenRouter `openai/gpt-4.1-nano` with ChatOpenRouter, `max_tokens=512`, `max_retries=0`, `timeout=30_000` ms, and provider routing pinned to Azure with fallbacks disabled and `zdr=True`. The current model page lists Azure as the standard endpoint at $0.10/M input and $0.40/M output tokens and advertises structured output; these facts can change. If the Azure endpoint cannot satisfy the ZDR/provider/structured-output filters, the request should fail rather than route elsewhere. This is a proposed config, not an assertion that the provider is ZDR eligible or that a live request succeeded.

```python
import os

from langchain_openrouter import ChatOpenRouter
from openrouter import OpenRouter
from sce_poc.experiments import run_live_demo

api_key = os.environ["OPENROUTER_API_KEY"]
transport = OpenRouter(
    api_key=api_key,
    retry_config=None,
    timeout_ms=30_000,
)
model = ChatOpenRouter(
    model="openai/gpt-4.1-nano",
    api_key=api_key,
    client=transport,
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
result = run_live_demo(model, sampling_enabled=False, live_authorized=True)
```

The E02 wrapper also enforces at most 50 SCE adapter invocations, rejects serialized stage/context/schema input over 65,536 UTF-8 bytes before delegation, accepts at most 16,384 serialized output bytes after each model returns, passes no more than a 30-second timeout to the adapter, and stops further adapter calls after the first adapter error. It checks a 300-second model-run wall budget between calls. The explicit `OpenRouter(retry_config=None)` client is important: in the installed OpenRouter SDK, leaving retry configuration unset selects its SDK 5xx backoff default, and `ChatOpenRouter(max_retries=0)` does not pass an explicit no-retry setting. The proposed injected SDK client disables that retry policy, and the request's provider fallback is disabled. Output-byte rejection is post-response and cannot cap provider-generated tokens. These local guards cannot cancel a stuck in-flight client call or make an arbitrary injected model honor timeout, `max_tokens`, retries, provider routing, logging/privacy settings, or spend controls. The concrete OpenRouter client configuration limits retries/fallbacks as configured, but no library-level spend ceiling exists.

An indicative, deliberately conservative calculation uses all 50 calls, assumes no more than 66,560 billed input tokens per call (65,536 payload bytes plus 1,024 token-equivalent prompt/envelope allowance), and 512 output tokens per call at the listed standard rates: about **$0.35** before discounts or other fees. UTF-8 bytes are not tokens, the extra allowance is an assumption, and the tokenization/charge is not capped by this estimate; it is not a defensible hard maximum. If a live run is later authorized, a dedicated short-lived key with a $1 limit is a reasonable headroom guard, not a guarantee: OpenRouter documents that an in-flight request may finish above a key limit. No live call, secret, or provider response is part of the current validation.

Primary references checked 2026-12-01: [OpenRouter model/pricing page](https://openrouter.ai/openai/gpt-4.1-nano), [ChatOpenRouter reference](https://reference.langchain.com/python/langchain-openrouter/chat_models/ChatOpenRouter), [provider routing controls](https://learn.openrouter.ai/courses/control-routing/provider-selection), and [API-key limit behavior](https://learn.openrouter.ai/courses/first-request/create-an-api-key).

Sampling and profiling remain disabled for the proposed E02 run, so no fixture rows are sampled or sent. The input/output byte counters and adapter errors are recorded as counts and sanitized status only; prompts, raw provider responses, credential values and exception messages are not emitted as diagnostics. The accepted semantic artifact and compilation report can contain normalized model-generated descriptions/proposals, so keep local `runs/` artifacts private and inspect them before sharing. Metadata requests disclose the synthetic fixture's schema and generated semantic proposals to the selected provider. Do not substitute non-synthetic or private metadata without a separate privacy review.

## Dataset and evaluation

`data/schema.sql`, `data/seed.sql`, and `data/ground_truth.yaml` describe only synthetic data. The seed contains the four canonical sales rows and adds products, daily inventory, a two-level product hierarchy, sparse gross revenue, incompatible join candidates, mixed daily/monthly grain, composite keys, and discriminator-specific JSON event payloads. Ground-truth values are calculated with independent DuckDB SQL; they are not included in the config or model context.

The evaluator checks numeric truth, structural object/column coverage, expected roles, grain and temporal columns, exact hierarchy paths, formula operands, expected relationship keys/directions, match rates, and directional fanout. It counts false positives and false negatives only for the explicit synthetic positive/negative relationship fixtures. Accepted candidates outside that reviewed set are labeled unclassified/partial, not automatically false positives. A candidate at a known unsafe aggregation grain must not receive a safe aggregation recommendation. A formula with the correct reviewed operands is still partial because the SCE semantic artifact does not encode the aggregation operator; the ratio-of-sums result itself is independently checked with SQL. Human override precedence is exercised through a synthetic saved override and its published relationship guidance. Missing artifacts are marked unsupported, and successful compilation is never treated as semantic correctness. Descriptions still require human review.

E06's `compare_models` gives each supplied model a distinct storage namespace and artifact directory, even when labels normalize to the same slug. It is an opt-in harness only; this project has not run it against paid providers.

## Runtime and evidence limits

Runtime examples use the public `load_view(storage, namespace).as_tool()` API with the same storage object returned from compilation, after closing the DuckDB connection. Memory storage is process-local; this PoC does not claim persistence across process restarts. The DuckDB adapter does not expose table DDL, which SCE reports as `ddl_unavailable`; metadata and deterministic relationship evidence are evaluated separately. Artifacts record the pinned SCE revision, dataset revision, config, compilation report, structural and semantic catalog, runtime output, deterministic checks, elapsed wall time and adapter telemetry when exposed. Provider replies and credentials are not written to the experiment artifacts.

## Scope

No live provider call, public SCE release, SQL agent, or deployment service is part of the deterministic verification. The local artifacts in `runs/` are excluded from commits by default.
