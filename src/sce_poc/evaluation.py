"""Independent checks that keep measured results separate from model output."""

from __future__ import annotations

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


def _truth_signatures(rows: list[Any]) -> set[tuple[Any, ...]]:
    signatures = set()
    for row in rows:
        if isinstance(row, (list, tuple)) and len(row) >= 5:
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
    # Keep the pre-existing last-candidate selection for the legacy summaries;
    # grouped entries are retained separately for duplicate diagnostics.
    by_signature = {signature: matches[-1] for signature, matches in grouped.items()}
    expected_transforms = _expected_transforms_by_signature(truth)
    deferred_pairs = relation_report.get("pairs_deferred_budget", 0)
    if type(deferred_pairs) is not int or deferred_pairs < 0:
        deferred_pairs = 0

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
        exact_accepted = [
            item for item in exact_items if item.get("verdict") == "accepted"
        ]
        exact_not_checked = [
            item
            for item in exact_items
            if item.get("verdict") == "not_checked"
            or item.get("state") in {"pending", "deferred", "not_checked"}
        ]
        exact_transform_matches = [
            item
            for item in exact_accepted
            if expected_transform is None
            or _transformation_match_status(item, expected_transform) == "match"
        ]
        exact_transform_unknown = [
            item
            for item in exact_accepted
            if _transformation_match_status(item, expected_transform) == "not_reported"
        ]
        exact_transform_mismatch = [
            item
            for item in exact_accepted
            if _transformation_match_status(item, expected_transform) == "mismatch"
        ]
        accepted_alternatives = [
            item
            for item in transform_matches
            if item.get("verdict") == "accepted" and item.get("type") != signature[4]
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
        elif not exact_items and deferred_pairs:
            missing.append(repr(signature))
            unresolved_expected.append(
                {
                    "signature": repr(signature),
                    "reason": "candidate_not_reported_while_pairs_were_deferred_by_budget",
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
                "exact_type_candidates": [
                    {
                        "verdict": item.get("verdict"),
                        "transformations": _relationship_transformations(item),
                        "transformations_match_status": _transformation_match_status(
                            item, expected_transform
                        ),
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
                        "type_matches": item.get("type") == signature[4],
                        "semantic_equivalence": "not_asserted",
                    }
                    for item in key_matches
                ],
            }
        )
    false_positives = sorted(
        repr(signature)
        for signature in negative_expected
        if signature in by_signature
        and by_signature[signature].get("verdict") == "accepted"
    )
    true_negatives = sum(
        signature not in by_signature
        or by_signature[signature].get("verdict") != "accepted"
        for signature in negative_expected
    )
    duplicate_mapping_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for item in candidates:
        duplicate_mapping_groups.setdefault(
            (_relationship_signature(item), _relationship_transformations(item)), []
        ).append(item)
    duplicate_exact_candidates = [
        {
            "signature": repr(signature[0]),
            "transformations": signature[1],
            "count": len(matches),
            "verdicts": sorted(str(item.get("verdict")) for item in matches),
        }
        for signature, matches in duplicate_mapping_groups.items()
        if len(matches) > 1
    ]
    unreviewed_accepted = [
        {
            "signature": repr(signature),
            "verdict": item.get("verdict"),
            "metrics": item.get("metrics", {}),
        }
        for signature, item in by_signature.items()
        if item.get("verdict") == "accepted"
        and signature not in safe_expected
        and signature not in unsafe_expected
        and signature not in negative_expected
    ]
    unsafe_details: list[dict[str, Any]] = []
    unsafe_violations = []
    for signature in unsafe_expected:
        unsafe_item = by_signature.get(signature)
        if unsafe_item is None:
            unsafe_details.append(
                {"signature": repr(signature), "status": "not_proposed"}
            )
            continue
        safety = unsafe_item.get("aggregation_safety") or {}
        metrics = unsafe_item.get("metrics", {})
        unsafe_details.append(
            {
                "signature": repr(signature),
                "verdict": unsafe_item.get("verdict"),
                "target_fanout": metrics.get("target_fanout"),
                "safety_status": safety.get("status"),
                "recommended_preaggregation": safety.get("recommended_preaggregation"),
            }
        )
        if safety.get("status") in {"safe", "verified"} or safety.get(
            "recommended_preaggregation"
        ):
            unsafe_violations.append(repr(signature))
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
        mapping_matches = [
            item
            for item in candidates
            if _relationship_key_signature(item) == signature[:4]
            and expected_transform is not None
            and _relationship_transformations(item) == expected_transform
        ]
        if not mapping_matches and expected_transform is not None:
            mapping_matches = [
                item
                for item in candidates
                if _relationship_key_signature(item) == signature[:4]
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
            "signature": repr(signature),
            "metrics": item.get("metrics", {}),
            "verdict": item.get("verdict"),
        }
        for signature, item in by_signature.items()
        if item.get("verdict") == "accepted"
        and signature not in safe_expected
        and signature not in unsafe_expected
        and signature not in negative_expected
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
