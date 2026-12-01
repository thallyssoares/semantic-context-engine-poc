"""Independent evaluation harness for the SCE PoC.

Uses deterministic ground-truth checks only.  No LLM as judge.
All values derived from public catalog artifacts; no prompts, no model
context leakage.  Errors and gaps are recorded explicitly.
"""

import yaml
from pathlib import Path


def load_ground_truth(path: Path = Path("data/ground_truth.yaml")) -> dict:
    """Load the independent ground-truth dataset."""
    if path.exists():
        return yaml.safe_load(path.read_text())
    return {}


def check_object_coverage(report: dict, ground_truth: dict) -> list[str]:
    """Check object and column coverage against ground truth."""
    errors = []
    actual = report.get("object_count", 0)
    expected = ground_truth.get("sales_row_count")
    if actual != expected:
        errors.append(f"object_count: {actual} != {expected}")
    return errors


def check_revenue(report: dict, ground_truth: dict) -> list[str]:
    """Check revenue-related values."""
    errors = []
    tj = report.get("target_join_outcomes", {})
    actual = tj.get("reference")
    expected = ground_truth.get("revenue")
    if actual != expected:
        errors.append(f"revenue: {actual} != {expected}")
    return errors


def check_relationship_discovery(report: dict, ground_truth: dict) -> list[str]:
    """Check relationship key correctness and direction."""
    errors = []
    # No relationship data in minimal ground truth; record gap
    if "relationships" not in report:
        errors.append("relationship data not in report — gap for evaluation")
    return errors


def check_grain_correctness(report: dict, ground_truth: dict) -> list[str]:
    """Check grain correctness and temporal column selection."""
    errors = []
    # Grain is structural; no explicit ground truth in minimal dataset
    # Record that it would need separate definition
    errors.append("grain correctness: requires explicit grain definition for evaluation")
    return errors


def run_full_evaluation(report: dict, ground_truth_path: Path = Path("data/ground_truth.yaml")) -> dict:
    """Run all deterministic evaluation checks and return outcomes."""
    ground_truth = load_ground_truth(ground_truth_path)
    all_errors = []

    all_errors.extend(check_object_coverage(report, ground_truth))
    all_errors.extend(check_revenue(report, ground_truth))
    all_errors.extend(check_relationship_discovery(report, ground_truth))
    all_errors.extend(check_grain_correctness(report, ground_truth))

    return {
        "ground_truth_rows": len(ground_truth),
        "total_errors": len(all_errors),
        "errors": all_errors,
        "passed": len(all_errors) == 0,
    }
