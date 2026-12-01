"""Inspect exported runtime artifacts and run independent deterministic checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sce_poc.database import compute_ground_truth, get_connection
from sce_poc.evaluation import evaluate_catalog, load_ground_truth
from sce_poc.inspect_catalog import answer_catalog_questions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "artifact_dir",
        type=Path,
        nargs="?",
        default=Path("runs/e01-deterministic-baseline"),
    )
    args = parser.parse_args()
    artifact_dir = args.artifact_dir
    structural = json.loads((artifact_dir / "structural.json").read_text())
    semantic = json.loads((artifact_dir / "semantic.json").read_text())
    runtime = {
        "catalog_index": json.loads((artifact_dir / "runtime_index.json").read_text()),
        "object_details": json.loads(
            (artifact_dir / "runtime_details.json").read_text()
        ),
    }
    connection = get_connection()
    try:
        sql_results = compute_ground_truth(connection)
    finally:
        connection.close()
    print(
        json.dumps(
            {
                "catalog_questions": answer_catalog_questions(runtime),
                "catalog_evaluation": evaluate_catalog(
                    structural, semantic, load_ground_truth()
                ),
                "independent_sql_results": {
                    key: str(value) for key, value in sql_results.items()
                },
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
