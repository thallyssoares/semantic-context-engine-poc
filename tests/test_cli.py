"""CLI help and argument validation must happen before experiments run."""

from __future__ import annotations

import sys

import pytest

from sce_poc import cli


def test_e01_help_exits_before_running_the_experiment(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["sce-poc-e01", "--help"])
    monkeypatch.setattr(
        cli,
        "experiment_e01_deterministic_baseline",
        lambda: pytest.fail("--help must not run E01"),
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.e01()

    assert exc_info.value.code == 0
    assert "usage: sce-poc-e01" in capsys.readouterr().out


def test_e01_rejects_unrecognized_arguments_before_running(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["sce-poc-e01", "--unknown"])
    monkeypatch.setattr(
        cli,
        "experiment_e01_deterministic_baseline",
        lambda: pytest.fail("invalid arguments must not run E01"),
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.e01()

    assert exc_info.value.code == 2
