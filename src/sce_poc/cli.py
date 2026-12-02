"""Deterministic command-line entry points. None calls an external model."""

from __future__ import annotations

import argparse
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


def _parse_command_args(command: str, description: str) -> None:
    parser = argparse.ArgumentParser(prog=command, description=description)
    parser.parse_args()


def e01() -> None:
    _parse_command_args("sce-poc-e01", "Run the deterministic E01 baseline")
    _emit(experiment_e01_deterministic_baseline())


def e03() -> None:
    _parse_command_args("sce-poc-e03", "Run statistical profiling experiment E03")
    _emit(experiment_e03_statistical_profiling())


def e04() -> None:
    _parse_command_args("sce-poc-e04", "Run approved sampling experiment E04")
    _emit(experiment_e04_approved_sampling())


def e05() -> None:
    _parse_command_args("sce-poc-e05", "Run incremental compilation experiment E05")
    _emit(experiment_e05_incremental_compilation())


def e07() -> None:
    _parse_command_args("sce-poc-e07", "Prepare the wide-object experiment E07")
    _emit(prepare_wide_object())
