"""Deterministic command-line entry points. None calls an external model."""

from __future__ import annotations

import json

from sce_poc.experiments import (
    experiment_e01_deterministic_baseline,
    experiment_e03_statistical_profiling,
    experiment_e04_approved_sampling,
    experiment_e05_incremental_compilation,
    prepare_wide_object,
)


def _emit(value) -> None:
    print(json.dumps(value, indent=2, default=str))


def e01() -> None:
    _emit(experiment_e01_deterministic_baseline())


def e03() -> None:
    _emit(experiment_e03_statistical_profiling())


def e04() -> None:
    _emit(experiment_e04_approved_sampling())


def e05() -> None:
    _emit(experiment_e05_incremental_compilation())


def e07() -> None:
    _emit(prepare_wide_object())
