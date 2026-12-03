"""Independent checks that keep measured results separate from model output."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files
from pathlib import Path
from typing import Any
from uuid import uuid4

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
        "product_hierarchy_levels",
    )
    differences = {
        key: {"actual": str(actual.get(key)), "expected": expected.get(key)}
        for key in keys
        if key not in actual
        or key not in expected
        or not _equal(actual[key], expected[key])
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
    *,
    overrides_applied: bool = False,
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
                continue
            grain = entity.get("grain", [])
            structural_columns = set((objects.get(key, {}).get("columns") or {}).keys())
            if (
                not isinstance(grain, list)
                or len(grain) != len(set(grain))
                or not set(grain) <= structural_columns
                or set(grain) != set(expected)
            ):
                grain_errors[key] = {
                    "actual": grain,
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
            entity = entities.get(key, {})
            actual_time = entity.get("time_column")
            structural_types = objects.get(key, {}).get("columns", {})
            dtype = str(structural_types.get(actual_time, {}).get("data_type", ""))
            roles = {
                col.get("name"): col.get("role")
                for col in entity.get("columns", [])
                if isinstance(col, dict)
            }
            if (
                actual_time != expected_time
                or actual_time not in structural_types
                or not any(token in dtype.upper() for token in ("DATE", "TIME"))
                or roles.get(actual_time) != "date"
            ):
                time_differences[key] = {
                    "actual": actual_time,
                    "expected": expected_time,
                    "actual_type": dtype,
                    "actual_role": roles.get(actual_time),
                }
        checks["grain_and_temporal_columns"]["time_column_differences"] = (
            time_differences
        )
        if time_differences:
            checks["grain_and_temporal_columns"]["status"] = "fail"

        formula_differences: dict[str, Any] = {}
        formula_failures: dict[str, Any] = {}
        formula_uncertainties: dict[str, Any] = {}
        formula_evidence: dict[str, Any] = {}
        for object_key, expected_columns in truth.get("expected_formulas", {}).items():
            entity = entities.get(object_key)
            if entity is None:
                formula_differences[object_key] = "missing_semantic_entity"
                continue
            formula_columns = {
                item.get("name"): item
                for item in entity.get("columns", [])
                if isinstance(item, dict)
            }
            for column_name, expected_formula in expected_columns.items():
                column = formula_columns.get(column_name)
                if column is None:
                    formula_differences[f"{object_key}.{column_name}"] = (
                        "missing_semantic_column"
                    )
                    continue
                operands = column.get("recompute_from", [])
                candidates = column.get("recompute_candidates", [])
                choice_status = column.get("formula_choice_status", "unverified")
                correct_operands = sorted(operands) == sorted(
                    expected_formula.get("operands", [])
                )
                approved_choice = choice_status in {
                    "unique_full_coverage",
                    "human_approved",
                }
                formula_evidence[f"{object_key}.{column_name}"] = {
                    "role": column.get("role"),
                    "operands": operands,
                    "candidates": candidates,
                    "choice_status": choice_status,
                    "expected_aggregation": expected_formula.get("aggregation"),
                    "aggregation_operator_recorded": False,
                }
                mismatch: dict[str, Any] = {}
                if column.get("role") != "non_additive_measure":
                    mismatch["actual_role"] = column.get("role")
                if not correct_operands:
                    mismatch["actual_operands"] = operands
                uncertainty: dict[str, Any] = {}
                if not approved_choice:
                    uncertainty["choice_status"] = choice_status
                uncertainty["aggregation_operator_recorded"] = False
                if mismatch:
                    formula_differences[f"{object_key}.{column_name}"] = {
                        **mismatch,
                        "choice_status": choice_status,
                        "expected": expected_formula,
                    }
                    formula_failures[f"{object_key}.{column_name}"] = mismatch
                elif uncertainty:
                    formula_uncertainties[f"{object_key}.{column_name}"] = uncertainty
                    formula_differences[f"{object_key}.{column_name}"] = {
                        **uncertainty,
                        "expected": expected_formula,
                    }
        checks["formula_operands_and_aggregation_safety"] = {
            "status": "fail"
            if formula_failures
            else "partial"
            if formula_uncertainties
            else "pass",
            "differences": formula_differences,
            "confirmed_mismatches": formula_failures,
            "uncertainties": formula_uncertainties,
            "evidence": formula_evidence,
            "limitation": (
                "the semantic artifact records selected operands but not the aggregation operator; "
                "ratio-of-sums is independently verified only by the SQL ground-truth check"
            ),
            "naive_mean_of_average_ticket": str(
                truth.get("incorrect_mean_of_ticket_values")
            ),
        }

        hierarchy_differences = {}
        for key, expected_hierarchies in truth.get("expected_hierarchies", {}).items():
            actual = entities.get(key, {}).get("hierarchies", [])
            actual_normalized = [
                list(item) for item in actual if isinstance(item, (list, tuple))
            ]
            expected_normalized = [list(item) for item in expected_hierarchies]
            missing_hierarchies = [
                path for path in expected_normalized if path not in actual_normalized
            ]
            unexpected_hierarchies = [
                path for path in actual_normalized if path not in expected_normalized
            ]
            valid_columns = set((objects.get(key, {}).get("columns") or {}).keys())
            invalid_references = sorted(
                {
                    column
                    for hierarchy in actual_normalized
                    for column in hierarchy
                    if column not in valid_columns
                }
            )
            if missing_hierarchies or unexpected_hierarchies or invalid_references:
                hierarchy_differences[key] = {
                    "actual": actual_normalized,
                    "expected": expected_normalized,
                    "missing": missing_hierarchies,
                    "unexpected": unexpected_hierarchies,
                    "invalid_references": invalid_references,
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
        checks["human_override_precedence"] = evaluate_override_precedence(
            report, truth, overrides_applied=overrides_applied
        )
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


def _freeze_semantic_value(value: Any) -> Any:
    """Normalize JSON-like relationship conditions for stable identity checks."""
    if isinstance(value, dict):
        return tuple(
            (key, _freeze_semantic_value(item))
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_semantic_value(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _relationship_conditions(item: dict[str, Any]) -> Any:
    frozen = _freeze_semantic_value(item.get("conditions") or [])
    return tuple(sorted(frozen, key=repr)) if isinstance(frozen, tuple) else frozen


def _relationship_identity(item: dict[str, Any]) -> tuple[Any, ...]:
    return (
        _relationship_signature(item),
        _relationship_transformations(item),
        _relationship_conditions(item),
    )


def _truth_signatures(rows: list[Any]) -> set[tuple[Any, ...]]:
    signatures = set()
    for row in rows:
        if isinstance(row, dict):
            if all(
                key in row
                for key in ("source", "target", "source_keys", "target_keys", "type")
            ):
                signatures.add(
                    (
                        row["source"],
                        row["target"],
                        tuple(row["source_keys"]),
                        tuple(row["target_keys"]),
                        row["type"],
                    )
                )
        elif isinstance(row, (list, tuple)) and len(row) >= 5:
            signatures.add((row[0], row[1], tuple(row[2]), tuple(row[3]), row[4]))
    return signatures


def _relationship_transformations(item: dict[str, Any]) -> tuple[Any, ...] | None:
    raw = item.get("transformations")
    if not isinstance(raw, list):
        return None
    normalized = []
    for transform in raw:
        if not isinstance(transform, dict):
            return None
        normalized.append(
            (
                transform.get("source_transform", "identity"),
                transform.get("target_transform", "identity"),
                transform.get("source_path"),
                transform.get("target_path"),
            )
        )
    return tuple(normalized)


def _transformation_match_status(
    item: dict[str, Any], expected: tuple[Any, ...] | None
) -> str:
    if expected is None:
        return "not_specified_in_ground_truth"
    actual = _relationship_transformations(item)
    if actual is None:
        return "not_reported"
    return "match" if actual == expected else "mismatch"


def _relationship_key_signature(item: dict[str, Any]) -> tuple[Any, ...]:
    return (
        item.get("source"),
        item.get("target"),
        tuple(item.get("source_keys", [])),
        tuple(item.get("target_keys", [])),
    )


def _expected_transforms_by_signature(
    truth: dict[str, Any],
) -> dict[tuple[Any, ...], tuple[Any, ...] | None]:
    result = {}
    # Positive relation fixtures carry identity independently of measured rows.
    # This avoids making key-only positives inherit incomplete identity data.
    for expected in truth.get("expected_safe_relationship_transformations", []):
        if (
            isinstance(expected, dict)
            and all(
                key in expected
                for key in ("source", "target", "source_keys", "target_keys", "type")
            )
            and isinstance(expected.get("transformations"), list)
        ):
            signature = (
                expected["source"],
                expected["target"],
                tuple(expected["source_keys"]),
                tuple(expected["target_keys"]),
                expected["type"],
            )
            result[signature] = _relationship_transformations(expected)
    for expected in truth.get("expected_relationship_metrics", []):
        if not isinstance(expected, dict) or not isinstance(
            expected.get("transformations"), list
        ):
            continue
        signature = (
            expected.get("source"),
            expected.get("target"),
            tuple(expected.get("source_keys", [])),
            tuple(expected.get("target_keys", [])),
            expected.get("type"),
        )
        result[signature] = _relationship_transformations(expected)
    return result


def _expected_conditions_by_signature(
    truth: dict[str, Any],
) -> dict[tuple[Any, ...], Any]:
    result = {}
    for expected in truth.get("expected_safe_relationship_transformations", []):
        if isinstance(expected, dict) and all(
            key in expected
            for key in ("source", "target", "source_keys", "target_keys", "type")
        ):
            signature = (
                expected["source"],
                expected["target"],
                tuple(expected["source_keys"]),
                tuple(expected["target_keys"]),
                expected["type"],
            )
            result[signature] = _relationship_conditions(expected)
    for expected in truth.get("expected_relationship_metrics", []):
        if not isinstance(expected, dict):
            continue
        signature = (
            expected.get("source"),
            expected.get("target"),
            tuple(expected.get("source_keys", [])),
            tuple(expected.get("target_keys", [])),
            expected.get("type"),
        )
        result[signature] = _relationship_conditions(expected)
    return result


def evaluate_relationships(
    report: dict[str, Any], truth: dict[str, Any]
) -> dict[str, Any]:
    relation_report = report.get("relations") or {}
    items = relation_report.get("items", [])
    safe_expected = _truth_signatures(truth.get("expected_safe_relationships", []))
    unsafe_expected = _truth_signatures(truth.get("expected_unsafe_relationships", []))
    negative_expected = _truth_signatures(
        truth.get("expected_negative_relationships", [])
    )
    candidates = [item for item in items if isinstance(item, dict)]
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for item in candidates:
        grouped.setdefault(_relationship_signature(item), []).append(item)
    expected_transforms = _expected_transforms_by_signature(truth)
    expected_conditions = _expected_conditions_by_signature(truth)
    for row in truth.get("expected_negative_relationships", []):
        if not isinstance(row, dict) or not all(
            key in row
            for key in ("source", "target", "source_keys", "target_keys", "type")
        ):
            continue
        row_signature = (
            row["source"],
            row["target"],
            tuple(row["source_keys"]),
            tuple(row["target_keys"]),
            row["type"],
        )
        if isinstance(row.get("transformations"), list):
            expected_transforms[row_signature] = _relationship_transformations(row)
        expected_conditions[row_signature] = _relationship_conditions(row)
    deferred_pairs = relation_report.get("pairs_deferred_budget")
    budget_completion_known = type(deferred_pairs) is int and deferred_pairs >= 0
    if not budget_completion_known:
        deferred_pairs = None

    missing: list[str] = []
    not_accepted: list[str] = []
    definitive_false_negatives: list[dict[str, Any]] = []
    unresolved_expected: list[dict[str, Any]] = []
    type_mismatch_candidates: list[dict[str, Any]] = []
    mapping_assessments: list[dict[str, Any]] = []
    true_positives = 0
    for signature in sorted(safe_expected, key=repr):
        exact_items = grouped.get(signature, [])
        expected_key_sig = signature[:4]
        expected_transform = expected_transforms.get(signature)
        key_matches = [
            item
            for item in candidates
            if _relationship_key_signature(item) == expected_key_sig
        ]
        transform_matches = [
            item
            for item in key_matches
            if expected_transform is not None
            and _relationship_transformations(item) == expected_transform
        ]
        expected_condition = expected_conditions.get(signature, ())
        exact_accepted = [
            item for item in exact_items if item.get("verdict") == "accepted"
        ]
        exact_not_checked = [
            item
            for item in exact_items
            if item.get("verdict") == "not_checked"
            or item.get("state") in {"pending", "deferred", "not_checked"}
            if _relationship_conditions(item) == expected_condition
        ]
        exact_identity_matches = [
            item
            for item in exact_items
            if expected_transform is not None
            and _transformation_match_status(item, expected_transform) == "match"
            and _relationship_conditions(item) == expected_condition
        ]
        exact_transform_matches = [
            item for item in exact_identity_matches if item.get("verdict") == "accepted"
        ]
        exact_transform_unknown = [
            item
            for item in exact_accepted
            if expected_transform is not None
            and _transformation_match_status(item, expected_transform) == "not_reported"
            and _relationship_conditions(item) == expected_condition
        ]
        exact_transform_unreviewed = [
            item
            for item in exact_accepted
            if expected_transform is None
            and _relationship_conditions(item) == expected_condition
        ]
        exact_transform_mismatch = [
            item
            for item in exact_accepted
            if (
                _transformation_match_status(item, expected_transform) == "mismatch"
                or _relationship_conditions(item) != expected_condition
            )
        ]
        accepted_alternatives = [
            item
            for item in transform_matches
            if item.get("verdict") == "accepted"
            and item.get("type") != signature[4]
            and _relationship_conditions(item) == expected_condition
        ]
        if accepted_alternatives:
            type_mismatch_candidates.append(
                {
                    "expected_signature": repr(signature),
                    "candidate_signatures": [
                        repr(_relationship_signature(item))
                        for item in accepted_alternatives
                    ],
                    "keys_match": True,
                    "transformations_match": True,
                    "type_matches": False,
                    "semantic_equivalence": "not_asserted",
                }
            )
        if exact_transform_matches:
            true_positives += 1
        elif exact_transform_unknown:
            unresolved_expected.append(
                {
                    "signature": repr(signature),
                    "reason": "accepted_exact_candidate_did_not_report_transformations",
                }
            )
        elif exact_transform_unreviewed:
            unresolved_expected.append(
                {
                    "signature": repr(signature),
                    "reason": "expected_transformations_not_specified_in_ground_truth",
                    "matching_candidate_count": len(exact_transform_unreviewed),
                }
            )
        elif exact_not_checked:
            unresolved_expected.append(
                {
                    "signature": repr(signature),
                    "reason": "exact_candidate_not_checked",
                    "matching_candidate_count": len(exact_not_checked),
                    "accepted_key_transform_candidates_with_other_type": len(
                        accepted_alternatives
                    ),
                }
            )
        elif accepted_alternatives:
            unresolved_expected.append(
                {
                    "signature": repr(signature),
                    "reason": "accepted_candidate_matches_keys_and_transformations_but_type_differs",
                }
            )
        elif not budget_completion_known or deferred_pairs:
            missing.append(repr(signature))
            unresolved_expected.append(
                {
                    "signature": repr(signature),
                    "reason": (
                        "candidate_evidence_incomplete_while_pairs_were_deferred_by_budget"
                        if deferred_pairs
                        else "budget_completion_not_reported"
                    ),
                    "matching_candidate_count": len(exact_items),
                }
            )
        else:
            missing.append(repr(signature))
            if exact_items:
                not_accepted.append(repr(signature))
                reason = (
                    "exact_candidate_transformations_mismatched"
                    if exact_transform_mismatch
                    else "exact_candidate_not_accepted"
                )
            else:
                reason = "expected_candidate_not_reported"
            definitive_false_negatives.append(
                {"signature": repr(signature), "reason": reason}
            )

        mapping_assessments.append(
            {
                "expected_signature": repr(signature),
                "expected_transformations": expected_transform,
                "expected_conditions": expected_condition,
                "exact_type_candidates": [
                    {
                        "verdict": item.get("verdict"),
                        "transformations": _relationship_transformations(item),
                        "transformations_match_status": _transformation_match_status(
                            item, expected_transform
                        ),
                        "conditions": _relationship_conditions(item),
                        "conditions_match": _relationship_conditions(item)
                        == expected_condition,
                    }
                    for item in exact_items
                ],
                "same_directional_keys_candidates": [
                    {
                        "type": item.get("type"),
                        "verdict": item.get("verdict"),
                        "transformations": _relationship_transformations(item),
                        "transformations_match_status": _transformation_match_status(
                            item, expected_transform
                        ),
                        "conditions": _relationship_conditions(item),
                        "conditions_match": _relationship_conditions(item)
                        == expected_condition,
                        "type_matches": item.get("type") == signature[4],
                        "semantic_equivalence": "not_asserted",
                    }
                    for item in key_matches
                ],
            }
        )
    false_positives: list[str] = []
    false_positive_candidate_details: list[dict[str, Any]] = []
    verified_rejections: list[str] = []
    discovery_absences: list[str] = []
    unresolved_negative: list[dict[str, Any]] = []
    negative_rows = {
        (
            row["source"],
            row["target"],
            tuple(row["source_keys"]),
            tuple(row["target_keys"]),
            row["type"],
        ): row
        for row in truth.get("expected_negative_relationships", [])
        if isinstance(row, dict)
        and all(
            key in row
            for key in ("source", "target", "source_keys", "target_keys", "type")
        )
    }
    for signature in sorted(negative_expected, key=repr):
        all_same_signature = grouped.get(signature, [])
        expected_transform = expected_transforms.get(signature)
        expected_condition = expected_conditions.get(signature, ())
        matching = [
            item
            for item in all_same_signature
            if expected_transform is not None
            and _relationship_transformations(item) == expected_transform
            and _relationship_conditions(item) == expected_condition
        ]
        accepted = [item for item in matching if item.get("verdict") == "accepted"]
        if accepted:
            false_positives.append(repr(signature))
            false_positive_candidate_details.append(
                {
                    "expected_signature": repr(signature),
                    "accepted_candidate_identities": [
                        repr(_relationship_identity(item)) for item in accepted
                    ],
                    "all_matching_candidate_verdicts": [
                        {
                            "candidate_identity": repr(_relationship_identity(item)),
                            "verdict": item.get("verdict"),
                        }
                        for item in matching
                    ],
                }
            )
        elif not matching and (
            not budget_completion_known
            or deferred_pairs
            or (
                all_same_signature
                and (signature in negative_rows or expected_transform is None)
            )
        ):
            unresolved_negative.append(
                {
                    "signature": repr(signature),
                    "reason": (
                        "candidate_not_reported_while_pairs_were_deferred_by_budget"
                        if deferred_pairs
                        else "budget_completion_not_reported"
                        if not budget_completion_known
                        else "candidates_exist_but_expected_transform_or_condition_identity_was_not_found"
                    ),
                }
            )
        elif not matching:
            discovery_absences.append(repr(signature))
        elif all(
            item.get("verdict") in {"rejected", "forbidden", "below_threshold"}
            for item in matching
        ):
            verified_rejections.append(repr(signature))
        else:
            unresolved_negative.append(
                {
                    "signature": repr(signature),
                    "reason": "candidate_evidence_incomplete_or_unrecognized",
                }
            )
    true_negatives = len(verified_rejections) + len(discovery_absences)
    duplicate_mapping_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for item in candidates:
        duplicate_mapping_groups.setdefault(_relationship_identity(item), []).append(
            item
        )
    duplicate_exact_candidates = [
        {
            "signature": repr(signature[0]),
            "candidate_identity": repr(signature),
            "transformations": signature[1],
            "conditions": signature[2],
            "count": len(matches),
            "verdicts": sorted(str(item.get("verdict")) for item in matches),
        }
        for signature, matches in duplicate_mapping_groups.items()
        if len(matches) > 1
    ]

    def candidate_has_reviewed_identity(item: dict[str, Any]) -> bool:
        signature = _relationship_signature(item)
        if signature in safe_expected or signature in unsafe_expected:
            return True
        if signature not in negative_expected:
            return False
        expected_transform = expected_transforms.get(signature)
        return (
            expected_transform is not None
            and _relationship_transformations(item) == expected_transform
            and _relationship_conditions(item) == expected_conditions.get(signature, ())
        )

    unreviewed_accepted = [
        {
            "signature": repr(_relationship_identity(item)),
            "relationship_signature": repr(_relationship_signature(item)),
            "verdict": item.get("verdict"),
            "metrics": item.get("metrics", {}),
        }
        for item in candidates
        if item.get("verdict") == "accepted"
        and not candidate_has_reviewed_identity(item)
    ]
    unsafe_details: list[dict[str, Any]] = []
    unsafe_violations = []
    for signature in unsafe_expected:
        unsafe_items = grouped.get(signature, [])
        if not unsafe_items:
            unsafe_details.append(
                {"signature": repr(signature), "status": "not_proposed"}
            )
            continue
        for unsafe_item in unsafe_items:
            safety = unsafe_item.get("aggregation_safety") or {}
            metrics = unsafe_item.get("metrics", {})
            unsafe_details.append(
                {
                    "signature": repr(signature),
                    "candidate_identity": repr(_relationship_identity(unsafe_item)),
                    "verdict": unsafe_item.get("verdict"),
                    "target_fanout": metrics.get("target_fanout"),
                    "safety_status": safety.get("status"),
                    "recommended_preaggregation": safety.get(
                        "recommended_preaggregation"
                    ),
                }
            )
            if safety.get("status") in {"safe", "verified"} or safety.get(
                "recommended_preaggregation"
            ):
                unsafe_violations.append(repr(_relationship_identity(unsafe_item)))
    fanout_differences: list[dict[str, Any]] = []
    unresolved_metric_checks: list[dict[str, Any]] = []
    for expected in truth.get("expected_relationship_metrics", []):
        signature = (
            expected.get("source"),
            expected.get("target"),
            tuple(expected.get("source_keys", [])),
            tuple(expected.get("target_keys", [])),
            expected.get("type"),
        )
        expected_transform = expected_transforms.get(signature)
        expected_condition = expected_conditions.get(signature, ())
        mapping_matches = [
            item
            for item in candidates
            if _relationship_key_signature(item) == signature[:4]
            and _relationship_conditions(item) == expected_condition
            and expected_transform is not None
            and _relationship_transformations(item) == expected_transform
        ]
        if not mapping_matches and expected_transform is not None:
            mapping_matches = [
                item
                for item in candidates
                if _relationship_key_signature(item) == signature[:4]
                and _relationship_conditions(item) == expected_condition
                and item.get("type") == signature[4]
                and _relationship_transformations(item) is None
            ]
        matched_item: dict[str, Any] | None = None
        for candidate in mapping_matches:
            if (
                candidate.get("type") == signature[4]
                and candidate.get("verdict") == "accepted"
            ):
                matched_item = candidate
                break
        if matched_item is None:
            matched_item = next(
                (
                    candidate
                    for candidate in mapping_matches
                    if candidate.get("verdict") == "accepted"
                ),
                None,
            )
        if matched_item is None:
            matched_item = next(
                (
                    candidate
                    for candidate in mapping_matches
                    if candidate.get("type") == signature[4]
                ),
                None,
            )
        if matched_item is None:
            fanout_differences.append(
                {
                    "signature": repr(signature),
                    "reason": "candidate_with_expected_keys_and_transformations_not_reported",
                    "key_matches_with_other_transformations": len(
                        [
                            candidate
                            for candidate in candidates
                            if _relationship_key_signature(candidate) == signature[:4]
                        ]
                    ),
                }
            )
            continue
        metrics = matched_item.get("metrics", {})
        differences = {
            field: {"actual": metrics.get(field), "expected": expected[field]}
            for field in (
                "source_match_rate",
                "target_match_rate",
                "source_fanout",
                "target_fanout",
            )
            if field in expected and not _equal(metrics.get(field), expected[field])
        }
        if (
            expected.get("verdict") is not None
            and matched_item.get("verdict") != expected["verdict"]
        ):
            differences["verdict"] = {
                "actual": matched_item.get("verdict"),
                "expected": expected["verdict"],
            }
        if matched_item.get("verdict") == "not_checked":
            unresolved_metric_checks.append(
                {
                    "signature": repr(signature),
                    "reason": "matching_candidate_not_checked_or_budget_deferred",
                    "matched_candidate_signature": repr(
                        _relationship_signature(matched_item)
                    ),
                    "type_matches_expected": matched_item.get("type") == signature[4],
                    "semantic_equivalence": "not_asserted",
                }
            )
            continue
        if (
            expected_transform is not None
            and _relationship_transformations(matched_item) is None
        ):
            unresolved_metric_checks.append(
                {
                    "signature": repr(signature),
                    "reason": "candidate_transformations_not_reported",
                    "matched_candidate_signature": repr(
                        _relationship_signature(matched_item)
                    ),
                    "type_matches_expected": matched_item.get("type") == signature[4],
                    "semantic_equivalence": "not_asserted",
                }
            )
        elif differences:
            fanout_differences.append(
                {
                    "signature": repr(signature),
                    "matched_candidate_signature": repr(
                        _relationship_signature(matched_item)
                    ),
                    "type_matches_expected": matched_item.get("type") == signature[4],
                    "semantic_equivalence": "not_asserted",
                    "differences": differences,
                }
            )
    unexpected_accepted = [
        {
            "signature": repr(_relationship_identity(item)),
            "relationship_signature": repr(_relationship_signature(item)),
            "metrics": item.get("metrics", {}),
            "verdict": item.get("verdict"),
        }
        for item in candidates
        if item.get("verdict") == "accepted"
        and not candidate_has_reviewed_identity(item)
    ]
    confusion_status = (
        "fail"
        if definitive_false_negatives or false_positives
        else "partial"
        if unreviewed_accepted
        or unresolved_expected
        or type_mismatch_candidates
        or duplicate_exact_candidates
        else "pass"
    )
    return {
        "relationship_keys_direction_coverage_and_fanout": {
            "status": "fail"
            if definitive_false_negatives or fanout_differences
            else "partial"
            if unreviewed_accepted
            or unresolved_expected
            or type_mismatch_candidates
            or duplicate_exact_candidates
            or unresolved_metric_checks
            else "pass",
            "expected_safe_relationships_missing": missing,
            "expected_relationships_not_accepted": not_accepted,
            "unresolved_expected_relationships": unresolved_expected,
            "key_and_transformation_correspondence": mapping_assessments,
            "type_mismatch_candidates": type_mismatch_candidates,
            "duplicate_exact_candidates": duplicate_exact_candidates,
            "directional_metric_differences": fanout_differences,
            "unresolved_directional_metric_checks": unresolved_metric_checks,
            "unexpected_accepted_candidates": unexpected_accepted,
            "aggregate_queries": relation_report.get("aggregate_queries"),
            "note": (
                "Candidates outside the explicit positive/negative fixture truth are "
                "unclassified, not automatically false positives."
            ),
        },
        "relationship_discovery_confusion": {
            "status": confusion_status,
            "true_positives": true_positives,
            "false_negatives": len(definitive_false_negatives),
            "unresolved_expected_count": len(unresolved_expected),
            "definitive_false_negative_signatures": definitive_false_negatives,
            "true_negatives": true_negatives,
            "false_positives": len(false_positives),
            "false_positive_signatures": false_positives,
            "false_positive_candidate_details": false_positive_candidate_details,
            "verified_negative_rejections": verified_rejections,
            "negative_discovery_absences": discovery_absences,
            "unresolved_negative_count": len(unresolved_negative),
            "unresolved_negative_relationships": unresolved_negative,
            "unreviewed_accepted_candidates": unreviewed_accepted,
        },
        "unsafe_aggregation_recommendations": {
            "status": "pass" if not unsafe_violations else "fail",
            "known_unsafe_candidates": unsafe_details,
            "unsafe_recommendation_violations": unsafe_violations,
        },
    }


def evaluate_override_precedence(
    report: dict[str, Any] | None,
    truth: dict[str, Any],
    *,
    overrides_applied: bool,
) -> dict[str, Any]:
    if not overrides_applied:
        return {
            "status": "unsupported",
            "reason": "this run did not install a human override",
        }
    expected = truth.get("expected_human_overrides", {})
    items = ((report or {}).get("relations") or {}).get("items", [])
    actual_guidance = [
        guidance
        for item in items
        if isinstance(item, dict)
        for guidance in item.get("measure_guidance", [])
        if isinstance(guidance, dict)
    ]
    differences = {}
    observed = {}
    for object_key, columns in expected.items():
        for column_name, override in columns.items():
            key = f"{object_key}.{column_name}"
            matches = [
                item
                for item in actual_guidance
                if item.get("object") == object_key
                and item.get("column") == column_name
            ]
            match = next(
                (
                    item
                    for item in matches
                    if item.get("role") == override.get("role")
                    and sorted(item.get("operands", []))
                    == sorted(override.get("operands", []))
                ),
                None,
            )
            observed[key] = matches[0] if matches else None
            if match is None or match.get("status") != override.get("guidance_status"):
                differences[key] = {
                    "expected": override,
                    "actual": matches[0] if matches else None,
                }
    return {
        "status": "pass" if expected and not differences else "fail",
        "differences": differences,
        "observed_guidance": observed,
        "note": "verified from published relation guidance; source semantic proposal remains unchanged",
    }


def run_full_evaluation(
    sql_actual: dict[str, Any],
    structural: dict[str, Any] | None,
    semantic: dict[str, Any] | None,
    ground_truth: dict[str, Any] | None = None,
    report: dict[str, Any] | None = None,
    *,
    overrides_applied: bool = False,
) -> dict[str, Any]:
    truth = ground_truth or load_ground_truth()
    return {
        "sql_ground_truth": compare_sql_ground_truth(sql_actual, truth),
        "catalog_evaluation": evaluate_catalog(
            structural,
            semantic,
            truth,
            report,
            overrides_applied=overrides_applied,
        ),
    }


_REEVALUATION_INPUTS = (
    "experiment_config.json",
    "structural.json",
    "semantic.json",
    "compilation_report.json",
)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _read_artifact_json(path: Path) -> dict[str, Any]:
    return _decode_artifact_json(path.read_bytes(), path.name)


def _decode_artifact_json(content: bytes, name: str) -> dict[str, Any]:
    value = json.loads(content)
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {name}")
    return value


def _evaluation_provenance(
    source_dir: Path,
    source_files: tuple[str, ...],
    *,
    ground_truth_path: Path | None = None,
    evaluator_file: Path | None = None,
    source_hashes: dict[str, str] | None = None,
    ground_truth_sha256: str | None = None,
) -> dict[str, Any]:
    evaluator_path = evaluator_file or Path(__file__)
    try:
        evaluator_version = version("semantic-context-engine-poc")
    except PackageNotFoundError:
        evaluator_version = "unknown"
    manifest = {}
    for name in source_files:
        source_hash = (
            source_hashes[name]
            if source_hashes is not None and name in source_hashes
            else _sha256_bytes((source_dir / name).read_bytes())
        )
        manifest[name] = {
            "sha256": source_hash,
        }
    selected_truth = ground_truth_path or Path(
        str(files("sce_poc").joinpath("data", "ground_truth.yaml"))
    )
    truth_reference = str(selected_truth.resolve())
    truth_hash = ground_truth_sha256 or _sha256_bytes(selected_truth.read_bytes())
    return {
        "evaluator_version": evaluator_version,
        "evaluator_code_sha256": _sha256_bytes(evaluator_path.read_bytes()),
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "source_artifact_id": source_dir.name,
        "source_artifact_reference": str(source_dir.resolve()),
        "source_artifacts": manifest,
        "ground_truth_reference": truth_reference,
        "ground_truth_sha256": truth_hash,
    }


def reevaluate_artifacts(
    source_dir: Path,
    output_dir: Path | None = None,
    *,
    ground_truth_path: Path | None = None,
) -> dict[str, Any]:
    """Re-evaluate saved artifacts into a new directory without changing inputs."""
    source = source_dir.resolve(strict=True)
    artifact_names = (*_REEVALUATION_INPUTS, "evaluation_results.json")
    artifact_bytes = {name: (source / name).read_bytes() for name in artifact_names}
    source_hashes = {
        name: _sha256_bytes(content) for name, content in artifact_bytes.items()
    }
    inputs = {
        name: _decode_artifact_json(artifact_bytes[name], name)
        for name in _REEVALUATION_INPUTS
    }
    original_evaluation = _decode_artifact_json(
        artifact_bytes["evaluation_results.json"], "evaluation_results.json"
    )
    original_sql = original_evaluation.get("sql_ground_truth", {}).get("actual")
    if not isinstance(original_sql, dict):
        raise TypeError("Source evaluation has no SQL ground-truth actual values")
    selected_truth = ground_truth_path or Path(
        str(files("sce_poc").joinpath("data", "ground_truth.yaml"))
    )
    truth_bytes = selected_truth.read_bytes()
    truth = yaml.safe_load(truth_bytes) or {}
    if not isinstance(truth, dict):
        raise TypeError("Ground-truth file must contain a YAML object")
    evaluated = run_full_evaluation(
        original_sql,
        inputs["structural.json"],
        inputs["semantic.json"],
        truth,
        report=inputs["compilation_report.json"],
        overrides_applied=bool(
            inputs["experiment_config.json"].get("overrides_applied")
        ),
    )
    if output_dir is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        destination = source / "reevaluations" / f"evaluation-{stamp}-{uuid4().hex[:8]}"
    else:
        destination = output_dir.resolve()
    if destination == source:
        raise ValueError("Re-evaluation output must be separate from source artifacts")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir(exist_ok=False)
    evaluated["evaluation_provenance"] = _evaluation_provenance(
        source,
        (*_REEVALUATION_INPUTS, "evaluation_results.json"),
        ground_truth_path=selected_truth,
        source_hashes=source_hashes,
        ground_truth_sha256=_sha256_bytes(truth_bytes),
    )
    result_path = destination / "evaluation_results.json"
    result_path.write_text(
        json.dumps(evaluated, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return {
        "source_artifact": str(source),
        "output_artifact": str(destination),
        "evaluation_results": evaluated,
        "result_path": str(result_path),
    }
