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

This PoC has **not** selected a provider/model or made a live request. No provider credentials are included. `run_live_demo` rejects non-test models unless the caller explicitly passes `live_authorized=True`; only do so after maintainer approval for the selected provider/model, request limit and budget. A consumer must set transport limits deliberately and report provider, exact model, usage and latency available from its adapter. SCE bridge invocation counts do not prove underlying transport request counts when provider retries or routing are hidden. Costs remain unknown unless provider and usage data support a documented estimate. Do not run broad model comparisons or E07 against a paid provider without separate approval.

## Dataset and evaluation

`data/schema.sql`, `data/seed.sql`, and `data/ground_truth.yaml` describe only synthetic data. The seed contains the four canonical sales rows and adds products, daily inventory, a two-level product hierarchy, sparse gross revenue, incompatible join candidates, mixed daily/monthly grain, composite keys, and discriminator-specific JSON event payloads. Ground-truth values are calculated with independent DuckDB SQL; they are not included in the config or model context.

The evaluator checks numeric truth and structural object/column coverage. It explicitly reports semantic checks as unsupported when there is no relevant artifact or reviewed expectation; successful compilation is not treated as semantic correctness. Column roles, hierarchy validity, formula safety, relationship false positives/negatives, and override precedence need scenario-specific reviewed assertions before any full semantic-quality claim. Descriptions still require human review.

## Runtime and evidence limits

Runtime examples use the public `load_view(storage, namespace).as_tool()` API with the same storage object returned from compilation, after closing the DuckDB connection. Memory storage is process-local; this PoC does not claim persistence across process restarts. The DuckDB adapter does not expose table DDL, which SCE reports as `ddl_unavailable`; metadata and deterministic relationship evidence are evaluated separately. Artifacts record the pinned SCE revision, dataset revision, config, compilation report, structural and semantic catalog, runtime output, deterministic checks, elapsed wall time and adapter telemetry when exposed. Provider replies and credentials are not written to the experiment artifacts.

## Scope

No live provider call, public SCE release, SQL agent, or deployment service is part of the deterministic verification. The local artifacts in `runs/` are excluded from commits by default.
