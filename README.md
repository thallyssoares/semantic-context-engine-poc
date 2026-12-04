# Semantic Context Engine consumer PoC

This is a small synthetic retail analytics consumer of Semantic Context Engine (SCE), pinned to the integrated revision `7a842bc3961e6d2d660cfad6bbc834f0bcebc481`. The `sce-diagnostic` and `sce-role-enum` extras are compatibility aliases to that same current revision; they no longer install the historical revisions named by earlier experiment records. Historical SHA constants remain for reading old artifacts, while runtime live-run guards accept only the exact current VCS-installed SHA and reject unknown or archive-only provenance before adapter use. No provider is called by installation, offline tests, or CI.

## Install and run without a provider

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install '.[sce-diagnostic]'
sce-poc-e01
sce-poc-e03
sce-poc-e04
sce-poc-e05
sce-poc-e07
python examples/consume_catalog.py
pytest
```

The two SCE extras currently resolve to the same integrated SHA, so they are not a historical side-by-side comparison. Each experiment writes the actual installed VCS commit from package `direct_url.json` into `experiment_config.json`; an unknown or non-VCS commit is refused before a run instead of silently selecting another revision. Historical artifacts retain their original revision identifiers.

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

This PoC has **not** made a live request. No provider credentials are included. `run_live_demo` rejects non-test models unless the caller explicitly passes `live_authorized=True`; only do so after maintainer approval for the selected provider/model, request limit and budget. A consumer must report provider, exact model, usage and latency available from its adapter. SCE bridge invocation counts do not prove underlying transport requests when a model retries or routes internally.

For a first metadata-only E02, the reviewed free candidate is OpenRouter `particle-ai/particle-1:free`. Its current model page lists $0 input/output pricing and JSON-Schema `response_format` support; OpenRouter lists Particle AI as the sole provider for this free variant, and the provider directory currently marks it zero-retention. Gemma 4 26B A4B free was not selected: its page documents JSON output without JSON-Schema enforcement, which is not the E02 contract. These are current provider claims, not a live compatibility result. The Particle model page also reports no EU in-region routing and a nonzero structured-output error rate; only synthetic metadata may be sent, and a response can still fail local SCE validation.

The E02 factory pins the free model ID, disables provider fallback and SDK retries, requires provider parameter support, requests ZDR routing, sets `max_tokens=512` and a 30-second transport timeout, and forces strict JSON-Schema mode for the SCE bridge call. A local 3.1-second spacing rule conservatively stays below the free tier's published 20 requests/minute rate; the application also caps the run at 50 adapter invocations, matching the published 50 requests/day ceiling. This spacing applies to one run in this process only. Other processes/account usage, failed attempts, changing limits, upstream availability, and in-flight requests can still affect whether the run completes. A provider rejection fails closed; there is no paid model or Azure fallback.

```python
import os

from sce_poc.experiments import build_e02_openrouter_model, run_live_demo

# Only after separate authorization; this example reads the key but never logs it.
model = build_e02_openrouter_model(os.environ["OPENROUTER_API_KEY"])
result = run_live_demo(model, sampling_enabled=False, live_authorized=True)
```

The E02 wrapper also rejects serialized stage/context/schema input over 65,536 UTF-8 bytes before delegation, accepts at most 16,384 serialized output bytes after a model returns, passes no more than a 30-second timeout to the adapter, stops further adapter calls after the first adapter error, and checks a 300-second model-run wall budget between calls. The explicit `OpenRouter(retry_config=None)` client disables the SDK retry policy; `ChatOpenRouter(max_retries=0)` alone does not. Output-byte rejection is post-response and cannot cap generated tokens. These local guards cannot cancel a stuck in-flight call or make an arbitrary injected model honor timeout, token, retry, routing, logging/privacy, or spend settings. For the configured free candidate, the fixed `:free` model ID, disabled provider fallback, and strict ZDR/parameter routing avoid a paid endpoint; if it is unavailable or rejects strict schema, the request fails rather than falling back. This is not a guarantee against changed provider terms or a misconfigured caller-supplied model.

The configured variant is currently listed at $0 per input/output token, so no token-spend estimate is applicable to that exact route. The free-tier quotas are 20 requests/minute and 50/day; this PoC caps one run at 50 adapter invocations and spaces starts by at least three seconds. Other account traffic may consume the daily allowance, failed attempts count, and provider limits/availability can change. The cap counts SCE adapter invocations; the tested SDK retry setting and disabled provider fallback are required for those to correspond to one transport request each. No live call, secret, or provider response is part of this validation.

Primary references checked 2026-12-01: [Particle-1 free variant, pricing and JSON-Schema support](https://openrouter.ai/particle-ai/particle-1%3Afree), [OpenRouter free-tier limits](https://openrouter.ai/collections/free-models), [OpenRouter provider privacy and ZDR directory](https://openrouter.ai/providers), [Gemma free variant schema limitation](https://openrouter.ai/google/gemma-4-26b-a4b-it%3Afree), and [ChatOpenRouter reference](https://reference.langchain.com/python/langchain-openrouter/chat_models/ChatOpenRouter).

### NVIDIA NIM direct alternative (single-object diagnostic prepared)

The E02 alternative is NVIDIA's hosted free endpoint `nvidia/nemotron-3.5-super-vl-120b-a12b`, reached directly at NVIDIA's NIM API through LangChain `ChatNVIDIA`. On 2026-12-02, NVIDIA's model page listed a free API endpoint and structured output, and its API reference documented `response_format` with JSON Schema. NVIDIA says Developer Program access to NIM API endpoints is free for prototyping; this is not production licensing. The public pages reviewed did not state a fixed per-user request quota or uptime commitment, so the PoC does not claim one. Availability and free-tier terms can change.

Install the opt-in integration with `python -m pip install '.[nvidia]'`. After choosing a model and approving a specific live test, an application supplies the already-held key explicitly; the factory does not read environment variables, make a request, or select a fallback:

For the first controlled diagnostic, the PoC now exposes a one-object, fail-fast runner. It accepts a caller-created model instance, does not read environment variables, and cannot initiate a provider request by itself. Offline verification uses a deterministic fake:

```python
from semantic_context_engine import DeterministicFakeLLM
from sce_poc.experiments import run_e02_nvidia_single_object

result = run_e02_nvidia_single_object(DeterministicFakeLLM())
```

The prepared live invocation (not run by this validation) uses only the `sales` fixture object, disables sampling and relationship discovery, sets SCE `fail_fast=True`, and caps the SCE adapter budget at 8 invocations (one object × four generation stages × two attempts; fail-fast is intended to stop earlier on an error). The model factory fixes `max_completion_tokens=512` and the run records that configured cap. A maintainer must separately authorize a live request and inject the exact NVIDIA NIM model instance from `build_e02_nvidia_nim_model`; use `run_e02_nvidia_single_object(model, live_authorized=True)` only then. It refuses an unexpected model ID or an installed SCE commit other than the exact diagnostic pin. The configured output cap is not evidence that an arbitrary injected model enforces it, and the adapter budget cannot bound internal SDK retries or provider-side work.

For a controlled full-fixture follow-up, `run_e02_nvidia_full_fixture(model)` uses the same pinned NVIDIA model/schema and 512-token factory, but includes all six synthetic objects and enables relationship discovery. It keeps sampling/profiling disabled, sets `fail_fast=True`, and caps the run at 50 SCE adapter invocations (six objects × four generation stages × two attempts, plus two relationship attempts). The cap counts calls at the SCE adapter boundary, not the SDK's HTTP or polling requests. The runner is deny-by-default for real models until a caller separately passes `live_authorized=True`; deterministic fake runs are permitted offline. This full-fixture route has only been checked with deterministic tests; no live NVIDIA run is claimed here.

For a controlled comparison against the saved 512-token run, the same full-fixture runner and model factory accept an explicit `max_output_tokens=1024`. This changes only the configured output cap: keep the same model ID, pinned SCE prompts/schema, six-object fixture, relationship discovery, fail-fast, and disabled sampling/profiling. Use a distinct evidence root, for example `root=Path("runs/e02-nvidia-six-object-1024")`, so the 1024-token artifacts cannot overwrite the 512-token run. A deterministic test verifies the 1024 value in both the factory model and run config; it does not prove a live provider honors the setting. The live path remains unexecuted here.

The saved one-object NVIDIA evaluation showed a real role mismatch for `sales.store_id` and `sales.product_id` (`dimension` versus the fixture's expected `id`). Its `average_ticket` proposal used the expected operands `[revenue, orders]` and the SQL fixture independently validates the ratio-of-sums value, but the semantic artifact marked formula choice `unverified` and did not store an aggregation operator. The evaluator reports that formula as `partial` uncertainty, rather than asserting the formula is wrong; the role differences remain failures. This distinction does not promote an unverified proposal to a verified semantic contract.

Example construction remains explicit and is not executed here:

```python
from sce_poc.experiments import build_e02_nvidia_nim_model, run_e02_nvidia_single_object

model = build_e02_nvidia_nim_model(api_key)
result = run_e02_nvidia_single_object(model, live_authorized=True)
```

The factory sets the model ID, `temperature=0`, `reasoning_effort="none"`, 512 maximum completion tokens, a 30-second NVIDIA client timeout, and disables LangChain NVIDIA's content-free usage telemetry. It adapts the SCE bridge's required `include_raw=True` envelope without retaining raw output. LangChain's standard `ChatNVIDIA.with_structured_output` rejects `include_raw=True` and its current implementation can try multiple structured-output formats; this PoC override instead binds one strict `json_schema` response format and makes one model invocation, with local SCE Pydantic validation still applied. The model endpoint's native schema support is documented, but actual compatibility with SCE schemas has not been live-verified. A rejected schema fails closed.

The model SDK does not retry the inference POST in the reviewed implementation; the PoC's run budget also stops after the first adapter error. NVIDIA's client can poll after HTTP 202, so one adapter invocation may include status-poll GETs. Its 30-second timeout applies to HTTP requests and the polling deadline; an in-flight poll can extend total elapsed time, so this is not a hard whole-call cancellation guarantee. NVIDIA's SDK turns HTTP failures into generic exceptions, but records the response on its private sync client; the PoC serializes calls through this wrapper, compares response identity, and reads only a fresh numeric `status_code`, never the error message, body, or headers. Typed timeout exceptions and local JSON parse/Pydantic validation errors receive separate safe categories. This status capture relies on the SDK's private `last_response` field and falls back to generic classification if that implementation changes. The E02 single-object path caps at 8 SCE adapter invocations, 64 KiB input, 16 KiB returned output, and a 300-second run budget checked between calls. No fixed provider request quota, guaranteed billing ceiling, zero-retention promise, or privacy property beyond the documented setting is asserted. Only the canonical synthetic `sales` fixture object may be sent in this diagnostic; inputs and outputs go to NVIDIA's hosted endpoint, so do not use private schemas or data.

Primary references checked 2026-12-02: [NVIDIA Nemotron 3.5 Super model page and free endpoint status](https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b), [NVIDIA NIM chat-completions API and JSON Schema response format](https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3_5-super-vl-120b-a12b-infer), [NVIDIA Developer Program free prototyping access and production distinction](https://docs.api.nvidia.com/nim/docs/product), [NVIDIA API Catalog quickstart and key setup](https://docs.api.nvidia.com/nim/docs/api-quickstart), and [LangChain ChatNVIDIA reference](https://reference.langchain.com/python/langchain-nvidia-ai-endpoints/chat_models/ChatNVIDIA).

OpenRouter's 404 remains non-diagnostic at the saved report boundary: the report contains only stage `taxonomy`, category `http_4xx`, and status `404`, not the upstream body or code. OpenRouter's official debugging guide says 404 means no available provider meets the routing requirements. Its public model-endpoints API returned `endpoint_count=0` and no providers for `particle-ai/particle-1:free` when checked 2026-12-02; this is evidence of current unavailability, not proof of the route state at the earlier failed run. Since the E02 route intentionally requires ZDR and provider parameter support, an empty eligible endpoint set is consistent with the failure. No provider filters are relaxed and no paid fallback is introduced. References: [OpenRouter 404 guide](https://openrouter.ai/docs/api_reference/errors-and-debugging), [OpenRouter provider routing controls](https://learn.openrouter.ai/courses/control-routing/provider-selection), and [public endpoint-list API](https://openrouter.ai/docs/api/api-reference/endpoints/list-all-endpoints-for-a-model).

Sampling and profiling remain disabled for the proposed E02 run, so no fixture rows are sampled or sent. For the configured E02 model only, a failed invocation records an allowlisted stage, adapter-invocation ordinal and duration, and a safe category: HTTP failures may include an integer status; typed timeouts, response-parse failures and Pydantic schema failures use `model_timeout`, `response_parse_error` and `schema_validation_error`; all other failures use `transport_or_model_error`. A `RelationsOutput` schema failure may additionally record a capped error count, error types and normalized field paths from fixed allowlists, plus a finish reason from a fixed allowlist when present. Array offsets and unknown field names are omitted; values, error messages, raw input and response bodies are never copied. These fields can distinguish proposal-side from annotation-side validation errors without exposing their contents. The NVIDIA wrapper captures status from a newly recorded SDK response, while OpenRouter reads a numeric exception status. The ordinal and duration describe the SCE adapter boundary, not a proven count or timing for underlying transport requests. Provider error codes are omitted because no stable, safe code contract has been verified. Other injected models, or failures sanitized before the E02 wrapper can observe their status, produce only the generic category. The run still stops after the first adapter error; this diagnostic does not enable retries. Prompts, raw provider responses, exception class names/messages, response bodies, headers, credential values and unvalidated provider codes are never copied into diagnostics. The accepted semantic artifact and compilation report can contain normalized model-generated descriptions/proposals, so keep local `runs/` artifacts private and inspect them before sharing. Metadata requests disclose the synthetic fixture's schema and generated semantic proposals to the selected provider. Do not substitute non-synthetic or private metadata without a separate privacy review.

## Dataset and evaluation

`data/schema.sql`, `data/seed.sql`, and `data/ground_truth.yaml` describe only synthetic data. The seed contains the four canonical sales rows and adds products, daily inventory, a two-level product hierarchy, sparse gross revenue, incompatible join candidates, mixed daily/monthly grain, composite keys, and discriminator-specific JSON event payloads. Ground-truth values are calculated with independent DuckDB SQL; they are not included in the config or model context.

The evaluator checks numeric truth, structural object/column coverage, expected roles, grain and temporal columns, exact hierarchy paths, formula operands, expected relationship keys/directions, match rates, and directional fanout. The three key-only positive relationships also carry explicit identity transforms in `expected_safe_relationship_transformations`, separate from metric evidence. Relationship correspondence reports source/target keys, transformations, and conditions separately from relationship type; a `join`/`temporal` type difference is surfaced as unresolved and is never declared equivalent automatically. Duplicate identity includes keys, type, transformations, and conditions, so repeated reports cannot overwrite one another and distinct conditions/transforms are not collapsed. Candidate listings use each candidate's full identity, and known-negative reports retain every exact matching candidate's verdict. Unsafe aggregation checks inspect every candidate sharing an expected unsafe key signature, so a safe-looking duplicate cannot hide a risky recommendation. Negative fixtures distinguish accepted false positives, verified rejection, completed discovery absence, and unresolved evidence. A negative candidate is counted as a true negative only after explicit rejection or a completed pair scan with no deferred budget; missing budget-completion evidence stays unresolved. Positive candidates remain unresolved when not checked, when transformation evidence is absent or not covered by ground truth, or when the pair scan was deferred/incomplete; these are not false negatives. False positives/negatives are limited to explicit synthetic positive/negative fixtures. Accepted candidates outside that reviewed set are unclassified/partial, not automatically false positives. A candidate at a known unsafe aggregation grain must not receive a safe aggregation recommendation. A formula with the correct reviewed operands is still partial because the SCE semantic artifact does not encode the aggregation operator; the ratio-of-sums result itself is independently checked with SQL. Human override precedence is exercised through a synthetic saved override and its published relationship guidance. Missing artifacts are marked unsupported, and successful compilation is never treated as semantic correctness. Descriptions still require human review.

Each new run records evaluator package version, a SHA-256 hash of the evaluator source code, UTC evaluation time, the source artifact directory reference, hashes of the structural/semantic/report/config inputs, and the ground-truth file hash. Git is not needed to identify the evaluator implementation. To apply the currently installed evaluator to a saved run without changing its original files, run `sce-poc-reevaluate runs/<experiment-id>`; it writes a uniquely named subdirectory under that run's `reevaluations/`. An explicit `--output-dir` must name a new directory and cannot be the source directory. The new result records hashes of the original evaluation result and all inputs, so old and recomputed scores can be compared without overwriting either result.

E06's `compare_models` gives each supplied model a distinct storage namespace and artifact directory, even when labels normalize to the same slug. It is an opt-in harness only; this project has not run it against paid providers.

## Runtime and evidence limits

Runtime examples use the public `load_view(storage, namespace).as_tool()` API with the same storage object returned from compilation, after closing the DuckDB connection. Memory storage is process-local; this PoC does not claim persistence across process restarts. The DuckDB adapter does not expose table DDL, which SCE reports as `ddl_unavailable`; metadata and deterministic relationship evidence are evaluated separately. Artifacts record the pinned SCE revision, dataset revision, config, compilation report, structural and semantic catalog, runtime output, deterministic checks, elapsed wall time and adapter telemetry when exposed. Provider replies and credentials are not written to the experiment artifacts.

The Phase 3 fixture independently verifies the `department → category` hierarchy edge; `category → subcategory` fails on one child group because the fixture includes NULL subcategories. The full path is therefore not verified for this fixture. SQL shows 10 rows for the sales/inventory join without day (8 same-day, 2 cross-day) and 8 rows when day is included; SCE reports `warning_many_to_many` for the former and `accepted` for the latter. The warning is not an abstention result or a business-safety guarantee. The Phase 3 `monthly_targets` table is empty, so this fixture provides no measured relationship evidence for targets. Broader inference coverage remains a known alpha limitation.

## Scope

No live provider call, public SCE release, SQL agent, or deployment service is part of the deterministic verification. The local artifacts in `runs/` are excluded from commits by default.
