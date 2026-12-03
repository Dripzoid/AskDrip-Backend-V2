import copy
import math
import unittest

from app.data_refining import (
    DOMAIN_POLICIES,
    ContextBuilder,
    DomainKind,
    RefinedRecord,
    RefinementError,
    TokenBudgetManager,
    ensure_json_serializable,
    estimate_tokens,
    normalize_bool,
    normalize_image_url,
    normalize_image_urls,
    normalize_list,
    normalize_nonneg_int,
    normalize_nonneg_price,
    normalize_optional_string,
    normalize_string,
    project_collection,
    project_record,
    project_wishlist_item,
    refine_record,
    safe_json_dumps,
)


class TestV2DataRefiningFoundation(unittest.TestCase):

    def test_01_valid_string_normalization(self):
        self.assertEqual(
            normalize_string("  Spider   Printed\n\tSweat  T-Shirt  ", field_name="name"),
            "Spider Printed Sweat T-Shirt",
        )
        self.assertEqual(
            normalize_string("abc123", max_length=10, field_name="id"),
            "abc123",
        )
        self.assertEqual(
            normalize_string("Hello World", max_length=5, truncate=True, field_name="short"),
            "Hello",
        )
        self.assertTrue(normalize_bool(True))
        self.assertFalse(normalize_bool(False))
        with self.assertRaises(RefinementError):
            normalize_bool("true")

    def test_02_empty_and_whitespace_only_strings(self):
        for blank in ("", "   ", "\n\t  "):
            with self.assertRaises(RefinementError):
                normalize_string(blank, field_name="name")
            self.assertIsNone(normalize_optional_string(blank, field_name="note"))
        self.assertIsNone(normalize_optional_string(None, field_name="note"))
        self.assertEqual(normalize_string("  ", allow_empty=True, field_name="empty_ok"), "")

    def test_03_missing_optional_fields(self):
        minimal_wishlist = {
            "product_id": "prod-minimal-1",
            "name": "Minimal Hoodie",
            "price": 0,
        }
        llm_proj = project_wishlist_item(minimal_wishlist, audience="llm")
        fe_proj = project_wishlist_item(minimal_wishlist, audience="frontend")
        self.assertEqual(llm_proj.data, {"product_id": "prod-minimal-1", "name": "Minimal Hoodie", "price": 0.0})
        self.assertEqual(fe_proj.data, {"product_id": "prod-minimal-1", "name": "Minimal Hoodie", "price": 0.0, "images": []})

    def test_04_invalid_numeric_values(self):
        for bad_int in (None, "N/A", "", "12.5", 12.5, -1, "-5", {}, []):
            with self.assertRaises(RefinementError):
                normalize_nonneg_int(bad_int, field_name="quantity")
        for bad_price in (None, "N/A", "", "free", {}, []):
            with self.assertRaises(RefinementError):
                normalize_nonneg_price(bad_price, field_name="price")

        # Valid zeros must be preserved
        self.assertEqual(normalize_nonneg_int(0, field_name="stock"), 0)
        self.assertEqual(normalize_nonneg_price(0, field_name="price"), 0.0)
        self.assertEqual(normalize_nonneg_price("0.00", field_name="price"), 0.0)

    def test_05_boolean_rejection_in_numeric_fields(self):
        for bool_val in (True, False):
            with self.assertRaises(RefinementError) as ctx_int:
                normalize_nonneg_int(bool_val, field_name="stock")
            self.assertEqual(ctx_int.exception.error_code, "boolean_not_numeric")

            with self.assertRaises(RefinementError) as ctx_price:
                normalize_nonneg_price(bool_val, field_name="price")
            self.assertEqual(ctx_price.exception.error_code, "boolean_not_numeric")

            with self.assertRaises(RefinementError):
                normalize_list([1, bool_val], field_name="counts", item_type=int)

    def test_06_negative_price_rejection(self):
        for neg in (-1, -0.01, -999.99, "-50"):
            with self.assertRaises(RefinementError) as ctx:
                normalize_nonneg_price(neg, field_name="price")
            self.assertEqual(ctx.exception.error_code, "negative_price")

    def test_07_nan_and_infinity_rejection(self):
        for bad_float in (float("nan"), float("inf"), float("-inf"), "NaN", "Infinity", "-Infinity"):
            with self.assertRaises(RefinementError):
                normalize_nonneg_price(bad_float, field_name="price")
            with self.assertRaises(RefinementError):
                normalize_nonneg_int(bad_float, field_name="qty")
        with self.assertRaises(RefinementError):
            ensure_json_serializable({"val": math.nan})
        with self.assertRaises(RefinementError):
            ensure_json_serializable({"val": math.inf})

    def test_08_invalid_image_url_handling(self):
        self.assertIsNone(normalize_image_url(None))
        self.assertIsNone(normalize_image_url("   "))
        self.assertEqual(normalize_image_url("https://cdn.dripzoid.com/img1.png"), "https://cdn.dripzoid.com/img1.png")

        for bad_url in (
            "javascript:alert(1)",
            "data:image/png;base64,abc",
            "ftp://files.example.com/img.png",
            "not-a-url",
            "https://bad url.com/a.png",
            "https://example.com/<script>",
            12345,
        ):
            with self.assertRaises(RefinementError):
                normalize_image_url(bad_url)

        filtered = normalize_image_urls(
            ["https://cdn.example.com/ok.png", "javascript:evil()", "https://cdn.example.com/ok2.jpg"],
            drop_invalid=True,
        )
        self.assertEqual(filtered, ["https://cdn.example.com/ok.png", "https://cdn.example.com/ok2.jpg"])

    def test_09_malformed_list_rejection(self):
        for malformed in (None, "not-a-list", {"a": 1}, 42, True):
            with self.assertRaises(RefinementError) as ctx:
                normalize_list(malformed, field_name="items")
            self.assertEqual(ctx.exception.error_code, "invalid_list")

        with self.assertRaises(RefinementError):
            project_collection({"unexpected": "dict"}, domain="wishlist", audience="llm")  # type: ignore[arg-type]

    def test_10_input_immutability(self):
        raw = {
            "id": "wishlist-row-123",
            "product_id": "product-456",
            "name": "Spider Printed Sweat T-Shirt",
            "price": 599,
            "images": [
                "https://example.com/image1.png",
                "https://example.com/image2.png",
            ],
            "created_at": "2026-12-02T07:26:00Z",
            "nested": {"tags": ["streetwear"]},
        }
        original_snapshot = copy.deepcopy(raw)

        refined = refine_record(raw, domain="wishlist")
        fe_proj = project_wishlist_item(raw, audience="frontend")
        llm_proj = project_wishlist_item(raw, audience="llm")

        fe_proj.data["images"].append("https://mutated.example/x.png")
        llm_proj.data["name"] = "Mutated Name"
        refined.refined_data["nested"]["tags"].append("mutated")

        self.assertEqual(raw, original_snapshot)
        self.assertEqual(refined.raw_snapshot, original_snapshot)

    def test_11_12_13_independent_projections_and_sensitive_exclusion(self):
        raw_wishlist = {
            "id": "wishlist-row-123",
            "product_id": "product-456",
            "name": "Spider Printed Sweat T-Shirt",
            "price": 599,
            "images": [
                "https://example.com/image1.png",
                "https://example.com/image2.png",
            ],
            "created_at": "2026-12-02T07:26:00Z",
            "jwt": "eyJhbGciOiJIUzI1NiJ9.secret.sig",
            "authorization": "Bearer top-secret",
            "cookie": "token=abc",
            "x_internal_key": "internal-123",
            "password": "user-pass",
            "paymentDetails": {"cvv": "999", "card_number": "4111111111111111"},
            "email": "customer@example.com",
        }

        llm_res = project_wishlist_item(raw_wishlist, audience="llm")
        fe_res = project_wishlist_item(raw_wishlist, audience="frontend")

        self.assertEqual(
            llm_res.data,
            {
                "product_id": "product-456",
                "name": "Spider Printed Sweat T-Shirt",
                "price": 599.0,
            },
        )
        self.assertEqual(
            fe_res.data,
            {
                "id": "wishlist-row-123",
                "product_id": "product-456",
                "name": "Spider Printed Sweat T-Shirt",
                "price": 599.0,
                "images": [
                    "https://example.com/image1.png",
                    "https://example.com/image2.png",
                ],
                "created_at": "2026-12-02T07:26:00Z",
            },
        )
        for sensitive_key in ("jwt", "authorization", "cookie", "x_internal_key", "password", "paymentDetails", "email"):
            self.assertIn(sensitive_key, llm_res.redacted_fields)
            self.assertNotIn(sensitive_key, llm_res.data)
            self.assertNotIn(sensitive_key, fe_res.data)

        # Verify all 7 supported domains project independently without error
        all_domains: tuple[DomainKind, ...] = tuple(DOMAIN_POLICIES.keys())  # type: ignore[assignment]
        self.assertEqual(len(all_domains), 7)
        sample_cart = {
            "cart_id": "cart-1",
            "product_id": "prod-1",
            "name": "Oversized Tee",
            "quantity": 2,
            "selectedSize": "M",
            "selectedColor": "Black",
            "price": 999,
            "stock": 5,
            "images": ["https://example.com/a.png"],
            "token": "leak-me-not",
        }
        cart_llm = project_record(sample_cart, domain="cart", audience="llm")
        cart_fe = project_record(sample_cart, domain="cart", audience="frontend")
        self.assertNotIn("images", cart_llm.data)
        self.assertNotIn("token", cart_llm.data)
        self.assertEqual(cart_fe.data["images"], ["https://example.com/a.png"])

    def test_14_maximum_collection_size_enforcement(self):
        items = [
            {
                "id": f"wl-{i}",
                "product_id": f"prod-{i}",
                "name": f"Tee #{i}",
                "price": 499 + i,
                "images": ["https://example.com/img.png"],
                "created_at": "2026-12-02T07:26:00Z",
            }
            for i in range(25)
        ]

        llm_collection = project_collection(items, domain="wishlist", audience="llm", max_items=5)
        self.assertEqual(llm_collection.total_input_count, 25)
        self.assertEqual(llm_collection.included_count, 5)
        self.assertEqual(llm_collection.truncated_count, 20)
        self.assertEqual(llm_collection.policy_max_items, 5)

        # Respects domain ceiling even if larger max_items is requested
        capped_collection = project_collection(items, domain="wishlist", audience="llm", max_items=99)
        self.assertEqual(capped_collection.included_count, DOMAIN_POLICIES["wishlist"].max_llm_items)
        self.assertEqual(capped_collection.truncated_count, 25 - DOMAIN_POLICIES["wishlist"].max_llm_items)

    def test_15_16_17_18_token_estimation_budget_truncation_and_critical_protection(self):
        sample_rec = {"product_id": "prod-1", "name": "Spider Tee", "price": 599}
        est1 = estimate_tokens(sample_rec)
        est2 = estimate_tokens(sample_rec)
        self.assertEqual(est1, est2)
        self.assertGreater(est1, 0)

        cart_records = [
            {
                "cart_id": "cart-crit-1",
                "product_id": "prod-1",
                "name": "Critical Hoodie",
                "quantity": 1,
                "price": 1999,
                "selectedSize": "Oversized-Medium-Variant-Label",
                "selectedColor": "Washed-Charcoal-Black-Edition",
                "stock": 5,
            },
            {
                "cart_id": "cart-opt-2",
                "product_id": "prod-2",
                "name": "Optional Cargo",
                "quantity": 2,
                "price": 1499,
                "selectedSize": "L",
                "selectedColor": "Olive",
                "stock": 3,
            },
            {
                "cart_id": "cart-opt-3",
                "product_id": "prod-3",
                "name": "Overflow Cap",
                "quantity": 1,
                "price": 799,
                "selectedSize": "Free",
                "selectedColor": "White",
                "stock": 10,
            },
        ]
        # Budget large enough to keep record 1 (after trimming optional fields if tight) or record 1+2, omit excess
        full_cost_first = estimate_tokens(cart_records[0])
        trimmed_first = {
            k: v for k, v in cart_records[0].items()
            if k not in {"selectedSize", "selectedColor", "stock"}
        }
        trimmed_cost_first = estimate_tokens(trimmed_first)
        self.assertLess(trimmed_cost_first, full_cost_first)

        # Pick budget so full first record does NOT fit, trimmed first record DOES fit, rest omitted
        budget_mgr = TokenBudgetManager(max_estimated_tokens=trimmed_cost_first)
        result = budget_mgr.apply_budget(
            cart_records,
            critical_fields=("cart_id", "product_id", "name", "quantity", "price"),
            optional_fields=("selectedSize", "selectedColor", "stock"),
            critical_record_ids={"cart-crit-1"},
        )
        self.assertTrue(result.is_estimate)
        self.assertLessEqual(result.estimated_total_tokens, trimmed_cost_first)
        self.assertEqual(result.included_count, 1)
        self.assertEqual(result.truncated_count, 1)
        self.assertEqual(result.omitted_count, 2)
        self.assertEqual(result.omitted_record_ids, ["cart-opt-2", "cart-opt-3"])

        included_crit = result.included_records[0]
        for crit_field in ("cart_id", "product_id", "name", "quantity", "price"):
            self.assertIn(crit_field, included_crit)
            self.assertEqual(included_crit[crit_field], cart_records[0][crit_field])
        self.assertEqual(result.decisions[0].status, "truncated_optional")
        self.assertEqual(result.decisions[1].status, "omitted")
        self.assertEqual(result.decisions[2].status, "omitted")

        # Even if budget is tiny, designated critical record keeps its critical fields intact
        tiny_mgr = TokenBudgetManager(max_estimated_tokens=5)
        tiny_res = tiny_mgr.apply_budget(
            cart_records,
            critical_fields=("cart_id", "product_id", "quantity", "price"),
            optional_fields=("selectedSize", "selectedColor", "stock", "name"),
            critical_record_ids={"cart-crit-1"},
        )
        self.assertEqual(tiny_res.included_count, 1)
        self.assertTrue(tiny_res.budget_exceeded_by_critical_only)
        self.assertEqual(tiny_res.included_records[0]["cart_id"], "cart-crit-1")
        self.assertEqual(tiny_res.omitted_count, 2)

    def test_19_duplicate_record_handling_and_boundaries(self):
        rec1 = refine_record(
            {"product_id": "prod-1", "name": "Tee One", "price": 599, "token": "hide"},
            domain="wishlist",
        )
        rec_dup = {"product_id": "prod-1", "name": "Tee One Duplicate", "price": 599}
        rec2 = {"product_id": "prod-2", "name": "Tee Two", "price": 799}
        rec3 = {"product_id": "prod-3", "name": "Tee Three", "price": 899}

        builder = ContextBuilder()
        built = builder.build(
            [rec1, rec_dup, rec2, rec3],
            domain="wishlist",
            max_items=2,
            header="Wishlist Context",
        )
        self.assertEqual(built.total_received, 4)
        self.assertEqual(built.deduplicated_count, 1)
        self.assertEqual(built.included_count, 2)
        self.assertEqual(built.truncated_count, 1)
        self.assertEqual(built.omitted_record_ids, ["prod-3"])
        self.assertIn('<record index="1" domain="wishlist">', built.formatted_text)
        self.assertIn('<record index="2" domain="wishlist">', built.formatted_text)
        self.assertNotIn("hide", built.formatted_text)
        self.assertNotIn("Tee One Duplicate", built.formatted_text)

    def test_20_serialization_safety(self):
        class CustomObj:
            pass

        for unsafe in (
            {"fn": lambda x: x},
            {"obj": CustomObj()},
            {"set_val": {1, 2, 3}},
            {123: "non-str-key"},
            {"nan": float("nan")},
        ):
            with self.assertRaises(RefinementError):
                ensure_json_serializable(unsafe)
            with self.assertRaises(RefinementError):
                safe_json_dumps(unsafe)

        # Excessive nesting depth rejected
        deep: dict = {}
        cursor = deep
        for _ in range(15):
            cursor["next"] = {}
            cursor = cursor["next"]
        with self.assertRaises(RefinementError) as ctx_depth:
            ensure_json_serializable(deep, max_depth=8)
        self.assertEqual(ctx_depth.exception.error_code, "max_depth_exceeded")


if __name__ == "__main__":
    unittest.main()
