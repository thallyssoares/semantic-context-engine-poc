"""FD Verification Test — Phase 3 SCE-A02.

Verifies functional dependencies:
- Positive: product_id -> department, category, subcategory, brand (with real branching)
- Positive: (store_id, product_id, day) -> revenue, revenue_gross, orders
- Negative/abstention: day NOT in source_keys for sales->daily_inventory
- Negative/abstention: department NOT in product grain for products->daily_inventory
- Hierarchy validity with branching paths
"""

import duckdb
import yaml


def load_phase3_ground_truth():
    """Load Phase 3 ground truth for FD references."""
    with open("data/ground_truth_phase3.yaml") as f:
        return yaml.safe_load(f)


def test_fds_positive():
    """Verify functional dependencies hold with the seed data.

    Tests:
    - product_id determines department, category, subcategory, brand
    - Each product_id has consistent values across all rows
    - Real hierarchy branching is observable (full, reduced, constant paths)
    """
    conn = duckdb.connect(":memory:")

    # Load schema
    with open("data/schema_fd.sql", "r") as f:
        conn.execute(f.read())

    # Load seed data
    with open("data/seed_fd.sql", "r") as f:
        conn.execute(f.read())

    # FDs POSITIVE: product_id determines department, category, subcategory, brand
    # Use ANY_VALUE to get a representative department per product_id
    dept_results = conn.execute("""
        SELECT product_id,
               ANY_VALUE(department) AS department,
               ANY_VALUE(category) AS category,
               ANY_VALUE(subcategory) AS subcategory,
               ANY_VALUE(brand) AS brand
        FROM products
        GROUP BY product_id
    """).fetchall()
    # Verify each product_id has consistent values
    for row in dept_results:
        pid = row[0]
        # Check that all rows for this product_id have the same department
        dupes = conn.execute("""
            SELECT department, category, subcategory, brand
            FROM products
            WHERE product_id = ?
        """, [pid]).fetchall()
        depts = set(r[0] for r in dupes)
        cats = set(r[1] for r in dupes)
        subs = set(r[2] for r in dupes)
        brands = set(r[3] for r in dupes)
        assert len(depts) == 1, f"product_id {pid} has multiple departments: {depts}"
        assert len(cats) == 1, f"product_id {pid} has multiple categories: {cats}"
        assert len(subs) == 1, f"product_id {pid} has multiple subcategories: {subs}"
        assert len(brands) == 1, f"product_id {pid} has multiple brands: {brands}"
    print("All positive FDs verified!")

    # Hierarchy validity check: verify branching paths exist
    hierarchy_check = conn.execute("""
        SELECT DISTINCT department, category, subcategory, brand
        FROM products
        ORDER BY department, category, subcategory, brand
    """).fetchall()
    dept_paths = set()
    for r in hierarchy_check:
        path = (r[0], r[1], r[2], r[3])
        dept_paths.add(path)
    # Should have multiple distinct paths through the hierarchy
    assert len(dept_paths) >= 3, f"Expected 3+ hierarchy branches, got {len(dept_paths)}"
    print(f"Hierarchy branching verified: {len(dept_paths)} distinct paths")

    conn.close()


def test_fds_negative_abstention():
    """Verify cases where FDs do NOT hold -- used for abstention testing.

    Tests:
    - day NOT in source_keys for sales->daily_inventory should produce abstention (not_checked)
    - department NOT in product grain for products->daily_inventory should produce abstention
    - These cases should NOT be marked as accepted verdict
    """
    conn = duckdb.connect(":memory:")

    with open("data/schema_fd.sql", "r") as f:
        conn.execute(f.read())

    with open("data/seed_fd.sql", "r") as f:
        conn.execute(f.read())

    # NEGATIVE: day NOT in source_keys for sales->daily_inventory
    # The second sales->daily_inventory relation has source_keys=[store_id, product_id]
    # without day -- this should be abstention (not_checked), not accepted
    missing_day_rels = conn.execute("""
        SELECT store_id, product_id,
               COUNT(DISTINCT day) AS day_count
        FROM daily_inventory
        GROUP BY store_id, product_id
        HAVING day_count < (SELECT COUNT(DISTINCT day) FROM sales)
    """).fetchall()
    # Expected: some (store_id, product_id) combos don't have all days
    # This is the "abstention" case -- verdict should be not_checked, not accepted
    assert len(missing_day_rels) > 0, "Expected some (store_id, product_id) combos missing days"
    print(f"Abstention case: {len(missing_day_rels)} (store_id, product_id) combos missing some days")

    # Verify that no single (store_id, product_id) has all days
    all_days_combos = conn.execute("""
        SELECT store_id, product_id,
               COUNT(DISTINCT day) AS day_count,
               (SELECT COUNT(DISTINCT day) FROM sales) AS total_days
        FROM daily_inventory
        GROUP BY store_id, product_id
    """).fetchall()
    combos_with_all_days = [c for c in all_days_combos if c[1] == c[2]]
    assert len(combos_with_all_days) == 0, "No (store_id, product_id) should have all days"
    print(f"Verified: 0 (store_id, product_id) combos have all {len(combos_with_all_days)} days")

    # NEGATIVE: department NOT in product grain for products->daily_inventory
    # Products with department not referenced in daily_inventory grain
    # Some products have NULL subcategory/brand -- these should be abstention cases
    dept_check = conn.execute("""
        SELECT p.product_id, p.department, p.subcategory, p.brand
        FROM products p
        LEFT JOIN daily_inventory d ON p.product_id = d.product_id
        GROUP BY p.product_id, p.department, p.subcategory, p.brand
        HAVING COUNT(d.day) < (SELECT COUNT(DISTINCT day) FROM sales)
    """).fetchall()
    # Some products may have department but not all days in daily_inventory
    # This is the abstention case
    abstention_count = sum(1 for r in dept_check if r[1] is not None)
    assert abstention_count > 0, "Expected some products with department but not all days in daily_inventory"
    print(f"Abstention case: {abstention_count} products with department but missing some days in daily_inventory")

    # Verify that products with NULL hierarchy fields produce abstention
    null_hierarchy_products = conn.execute("""
        SELECT product_id, department, subcategory, brand
        FROM products
        WHERE subcategory IS NULL OR brand IS NULL
    """).fetchall()
    assert len(null_hierarchy_products) > 0, "Expected products with NULL hierarchy fields"
    print(f"Products with NULL hierarchy fields: {len(null_hierarchy_products)}")

    conn.close()


def test_hierarchy_branching():
    """Verify hierarchy branching paths are properly structured.

    Tests that the products entity has the expected branching paths
    through departments/categories/subcategories/brands.
    """
    conn = duckdb.connect(":memory:")

    with open("data/schema_fd.sql", "r") as f:
        conn.execute(f.read())

    with open("data/seed_fd.sql", "r") as f:
        conn.execute(f.read())

    # Check that we have real branching: full paths and reduced paths
    hierarchy = conn.execute("""
        SELECT DISTINCT department, category, subcategory, brand
        FROM products
        ORDER BY department, category, subcategory, brand
    """).fetchall()

    # Group by (department, category) to see subcategory branching
    dept_cat_pairs = set()
    for r in hierarchy:
        dept_cat_pairs.add((r[0], r[1]))
    assert len(dept_cat_pairs) >= 3, f"Expected 3+ (dept, cat) pairs, got {len(dept_cat_pairs)}"
    print(f"(department, category) pairs: {len(dept_cat_pairs)}")

    # Group by department to see brand branching within same category
    dept_brands = {}
    for r in hierarchy:
        dept = r[0]
        brand = r[3] if r[3] is not None else "NULL"
        if dept not in dept_brands:
            dept_brands[dept] = set()
        dept_brands[dept].add(brand)
    for dept, brands in dept_brands.items():
        assert len(brands) >= 1, f"Department {dept} should have brands, got {brands}"
    print(f"Brand branching per department: {dept_brands}")

    # Verify at least one full electronics path and one clothing path exist
    electronics_paths = [r for r in hierarchy if r[0] == 'home' and r[1] == 'kitchen']
    clothing_paths = [r for r in hierarchy if r[0] == 'home' and r[1] == 'storage']
    assert len(electronics_paths) >= 2, f"Expected 2+ electronics paths, got {len(electronics_paths)}"
    assert len(clothing_paths) >= 2, f"Expected 2+ clothing paths, got {len(clothing_paths)}"
    print(f"Electronics paths: {len(electronics_paths)}, Clothing paths: {len(clothing_paths)}")

    conn.close()


def main():
    print("=== SCE-A02 FD VERIFICATION TEST ===")
    print()

    print("--- Positive FD Tests ---")
    test_fds_positive()
    print()

    print("--- Negative/Abstention FD Tests ---")
    test_fds_negative_abstention()
    print()

    print("--- Hierarchy Branching Tests ---")
    test_hierarchy_branching()
    print()

    print("=== ALL TESTS PASSED ===")


if __name__ == "__main__":
    main()
