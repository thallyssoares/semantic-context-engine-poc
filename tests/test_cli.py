"""CLI help and argument validation must happen before experiments run."""

from __future__ import annotations

import json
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


def test_reevaluate_cli_reports_new_output_without_running_provider(
    monkeypatch, capsys
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["sce-poc-reevaluate", "saved-run", "--output-dir", "new-run"],
    )
    monkeypatch.setattr(
        cli,
        "reevaluate_artifacts",
        lambda source, output_dir, ground_truth_path=None: {
            "source_artifact": str(source),
            "output_artifact": str(output_dir),
            "result_path": f"{output_dir}/evaluation_results.json",
            "evaluation_results": {
                "sql_ground_truth": {"status": "pass"},
                "catalog_evaluation": {"checks": {"grain": {"status": "partial"}}},
                "evaluation_provenance": {"evaluator_code_sha256": "hash"},
            },
        },
    )

    cli.reevaluate()

    output = json.loads(capsys.readouterr().out)
    assert output["source_artifact"].endswith("saved-run")
    assert output["output_artifact"].endswith("new-run")
    assert output["catalog_check_statuses"] == {"grain": "partial"}
    assert output["evaluation_provenance"]["evaluator_code_sha256"] == "hash"
