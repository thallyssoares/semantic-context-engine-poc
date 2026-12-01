"""Explicit BYOL entry point; callers instantiate and authorize their model."""

from __future__ import annotations

from typing import Any

from sce_poc.experiments import run_live_demo


def main_with_model(
    model: Any,
    *,
    enrichment_model: Any = None,
    relations_model: Any = None,
):
    """Inject already-instantiated consumer models; no model is created here."""
    return run_live_demo(
        model,
        enrichment_llm=enrichment_model,
        relations_llm=relations_model,
        sampling_enabled=False,
    )


if __name__ == "__main__":
    raise SystemExit(
        "Instantiate an approved LangChain model in your application, then call "
        "main_with_model(model). This executable intentionally makes no provider request."
    )
