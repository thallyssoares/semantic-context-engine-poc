"""Independent checks that keep measured results separate from model output."""

from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml


def load_ground_truth(path: Path | None = None) -> dict[str, Any]:
    selected = path or Path(str(files("sce_poc").joinpath("data", "ground_truth.yaml")))
    return yaml.safe_load(selected.read_text(encoding="utf-8")) or {}


def _equal(actual: Any, expected: Any) -> bool:
    if isinstance(expected, (int, float, Decimal)) and not isinstance(expected, bool):
        try:
            return abs(Decimal(str(actual)) - Decimal(str(expected))) <= Decimal(
                "1e-12"
            )
        except (InvalidOperation, TypeError, ValueError):
            return False
    return actual == expected


def compare_sql_ground_truth(
    actual: dict[str, Any], expected: dict[str, Any]
) -> dict[str, Any]:
    keys = (
        "sales_row_count",
        "distinct_day_store_product_combinations",
        "distinct_day_store_product_channel_combinations",
        "revenue",
        "orders",
        "correct_average_ticket",
        "incorrect_mean_of_ticket_values",
        "monthly_target_total",
        "incorrect_naive_joined_target_total",
        "correct_preaggregated_joined_target_total",
        "gross_revenue_coverage_web",
        "gross_revenue_coverage_store",
        "daily_inventory_grain_rows",
    )
    differences = {
        key: {"actual": str(actual.get(key)), "expected": expected.get(key)}
        for key in keys
        if key in expected and not _equal(actual.get(key), expected[key])
    }
    return {
        "status": "pass" if not differences else "fail",
        "checked": list(keys),
        "differences": differences,
        "actual": {key: str(actual.get(key)) for key in keys},
    }


def evaluate_catalog(
    structural: dict[str, Any] | None,
    semantic: dict[str, Any] | None,
    ground_truth: dict[str, Any] | None = None,
    report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Report independently checkable coverage and explicit unsupported areas."""
    truth = ground_truth or load_ground_truth()
    checks: dict[str, Any] = {}
    if not structural:
        checks["object_and_column_coverage"] = {
            "status": "unsupported",
            "reason": "no published structural snapshot",
        }
        return {
            "checks": checks,
            "human_review_required": ["all semantic descriptions"],
            "model_proposals_are_verified": False,
        }

    objects = structural.get("objects", {})
    expected_objects = truth.get("object_columns", {})
    missing_objects = sorted(set(expected_objects) - set(objects))
    extra_objects = sorted(set(objects) - set(expected_objects))
    column_differences = {}
    for key in sorted(set(objects) & set(expected_objects)):
        cols = objects[key].get("columns", {})
        actual_columns = set(cols if isinstance(cols, dict) else cols.keys())
        expected_columns = set(expected_objects[key])
        if actual_columns != expected_columns:
            column_differences[key] = {
                "missing": sorted(expected_columns - actual_columns),
                "unexpected": sorted(actual_columns - expected_columns),
            }
    checks["object_and_column_coverage"] = {
        "status": "pass"
        if not (missing_objects or extra_objects or column_differences)
        else "fail",
        "missing_objects": missing_objects,
        "unexpected_objects": extra_objects,
        "column_differences": column_differences,
    }

    entities = (semantic or {}).get("entities", {})
    if not entities:
        for name in (
            "column_roles",
            "hallucinated_semantic_references",
            "grain_and_temporal_columns",
            "formula_operands_and_aggregation_safety",
            "hierarchy_validity",
            "relationship_keys_direction_coverage_and_fanout",
            "unsafe_aggregation_recommendations",
            "human_override_precedence",
        ):
            checks[name] = {
                "status": "unsupported",
                "reason": "no semantic entity artifact",
            }
        # Structural-only runs still contain independently measured relation
        # evidence. Evaluate it instead of conflating missing semantics with
        # missing relationship results.
        if report is not None:
            checks.update(evaluate_relationships(report, truth))
    else:
        valid = {
            key: set((obj.get("columns") or {}).keys()) for key, obj in objects.items()
        }
        hallucinations: list[dict[str, str]] = []
        for key, entity in entities.items():
            allowed = valid.get(key, set())
            for col in entity.get("columns", []):
                column_name = col.get("name") if isinstance(col, dict) else None
                if column_name and column_name not in allowed:
                    hallucinations.append({"object": key, "column": column_name})
        checks["hallucinated_semantic_references"] = {
            "status": "pass" if not hallucinations else "fail",
            "references": hallucinations,
        }
        # Semantic quality requires explicit, independently reviewed labels.
        # The canonical fixture defines grains, but model proposals are not
        # treated as verified until the consumer compares those labels.
        grain_errors: dict[str, Any] = {}
        for key, expected in truth.get("expected_grains", {}).items():
            entity = entities.get(key)
            if entity is None:
                grain_errors[key] = "missing_semantic_entity"
            elif set(entity.get("grain", [])) != set(expected):
                grain_errors[key] = {
                    "actual": entity.get("grain"),
                    "expected": expected,
                }
        checks["grain_and_temporal_columns"] = {
            "status": "pass" if not grain_errors else "fail",
            "grain_differences": grain_errors,
        }
        role_differences = {}
        for key, columns in truth.get("expected_column_roles", {}).items():
            entity = entities.get(key, {})
            actual_roles = {
                col.get("name"): col.get("role")
                for col in entity.get("columns", [])
                if isinstance(col, dict)
            }
            for col_name, expected_role in columns.items():
                if actual_roles.get(col_name) != expected_role:
                    role_differences[f"{key}.{col_name}"] = {
                        "actual": actual_roles.get(col_name),
                        "expected": expected_role,
                    }
        checks["column_roles"] = {
            "status": "pass" if not role_differences else "fail",
            "differences": role_differences,
        }

        time_differences = {}
        for key, expected_time in truth.get("expected_time_columns", {}).items():
            actual_time = entities.get(key, {}).get("time_column")
            if actual_time != expected_time:
                time_differences[key] = {
                    "actual": actual_time,
                    "expected": expected_time,
                }
        checks["grain_and_temporal_columns"]["time_column_differences"] = (
            time_differences
        )
        if time_differences:
            checks["grain_and_temporal_columns"]["status"] = "fail"

        formula_items = entities.get("sales", {}).get("formula_coverage", [])
        formula_found = any(
            isinstance(item, dict)
            and "average_ticket" in json.dumps(item, sort_keys=True)
            for item in formula_items
        )
        checks["formula_operands_and_aggregation_safety"] = {
            "status": "pass" if formula_found else "fail",
            "expected_formula_column": "average_ticket",
            "correct_calculation": "SUM(revenue) / SUM(orders)",
            "naive_mean_of_average_ticket": str(
                truth.get("incorrect_mean_of_ticket_values")
            ),
            "formula_evidence_found": formula_found,
        }

        hierarchy_differences = {}
        for key, expected_hierarchies in truth.get("expected_hierarchies", {}).items():
            actual = entities.get(key, {}).get("hierarchies", [])
            actual_normalized = [
                list(item) for item in actual if isinstance(item, (list, tuple))
            ]
            for expected in expected_hierarchies:
                if expected not in actual_normalized:
                    hierarchy_differences[key] = {
                        "actual": actual_normalized,
                        "expected": expected_hierarchies,
                    }
        checks["hierarchy_validity"] = {
            "status": "pass" if not hierarchy_differences else "fail",
            "differences": hierarchy_differences,
        }

        if report is None:
            checks["relationship_keys_direction_coverage_and_fanout"] = {
                "status": "unsupported",
                "reason": "compilation relationship report was not supplied",
            }
            checks["unsafe_aggregation_recommendations"] = {
                "status": "unsupported",
                "reason": "compilation relationship report was not supplied",
            }
        else:
            checks.update(evaluate_relationships(report, truth))
        checks["human_override_precedence"] = {
            "status": "unsupported",
            "reason": "this deterministic PoC run does not install a human override",
        }
    return {
        "checks": checks,
        "human_review_required": ["semantic descriptions and business meaning"],
        "model_proposals_are_verified": False,
    }


def _relationship_signature(item: dict[str, Any]) -> tuple[Any, ...]:
    return (
        item.get("source"),
        item.get("target"),
        tuple(item.get("source_keys", [])),
        tuple(item.get("target_keys", [])),
        item.get("type"),
    )


def evaluate_relationships(
    report: dict[str, Any], truth: dict[str, Any]
) -> dict[str, Any]:
    relation_report = report.get("relations") or {}
    items = relation_report.get("items", [])
    safe_expected = {
        (row[0], row[1], tuple(row[2]), tuple(row[3]), row[4])
        for row in truth.get("expected_safe_relationships", [])
    }
    unsafe_expected = {
        (row[0], row[1], tuple(row[2]), tuple(row[3]), row[4])
        for row in truth.get("expected_unsafe_relationships", [])
    }
    by_signature = {
        _relationship_signature(item): item for item in items if isinstance(item, dict)
    }
    missing = sorted(
        repr(signature) for signature in safe_expected if signature not in by_signature
    )
    not_accepted = sorted(
        repr(signature)
        for signature in safe_expected
        if signature in by_signature
        and by_signature[signature].get("verdict") != "accepted"
    )
    unsafe_details: list[dict[str, Any]] = []
    unsafe_violations = []
    for signature in unsafe_expected:
        item = by_signature.get(signature)
        if item is None:
            unsafe_details.append(
                {"signature": repr(signature), "status": "not_proposed"}
            )
            continue
        safety = item.get("aggregation_safety", {})
        metrics = item.get("metrics", {})
        unsafe_details.append(
            {
                "signature": repr(signature),
                "verdict": item.get("verdict"),
                "target_fanout": metrics.get("target_fanout"),
                "safety_status": safety.get("status"),
                "recommended_preaggregation": safety.get("recommended_preaggregation"),
            }
        )
        if safety.get("status") in {"safe", "verified"} or safety.get(
            "recommended_preaggregation"
        ):
            unsafe_violations.append(repr(signature))
    unexpected_accepted = [
        {
            "signature": repr(signature),
            "metrics": item.get("metrics", {}),
            "verdict": item.get("verdict"),
        }
        for signature, item in by_signature.items()
        if item.get("verdict") == "accepted" and signature not in safe_expected
    ]
    return {
        "relationship_keys_direction_coverage_and_fanout": {
            "status": "pass" if not (missing or not_accepted) else "fail",
            "expected_safe_relationships_missing": missing,
            "expected_relationships_not_accepted": not_accepted,
            "unexpected_accepted_candidates": unexpected_accepted,
            "aggregate_queries": relation_report.get("aggregate_queries"),
            "note": (
                "Unexpected accepted candidates need semantic review; absence from the "
                "fixture truth set alone does not prove a false positive."
            ),
        },
        "unsafe_aggregation_recommendations": {
            "status": "pass" if not unsafe_violations else "fail",
            "known_unsafe_candidates": unsafe_details,
            "unsafe_recommendation_violations": unsafe_violations,
        },
    }


def run_full_evaluation(
    sql_actual: dict[str, Any],
    structural: dict[str, Any] | None,
    semantic: dict[str, Any] | None,
    ground_truth: dict[str, Any] | None = None,
    report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    truth = ground_truth or load_ground_truth()
    return {
        "sql_ground_truth": compare_sql_ground_truth(sql_actual, truth),
        "catalog_evaluation": evaluate_catalog(structural, semantic, truth, report),
    }
