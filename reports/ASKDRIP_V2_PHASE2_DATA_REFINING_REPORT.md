# AskDrip V2.1 — Phase 2 Data Refining Layer Performance & Architecture Report

> **Important Measurement Caveat:** All payload and token measurements below were computed deterministically in Python against **representative synthetic payloads** matching Dripzoid V2 and AskDrip tool schemas. Live Groq API calls were not executed in automated tests, so **actual live Groq prompt token savings and end-to-end network latency remain unverified** in production. Token counts use `app.data_refining.token_budget.estimate_tokens` (`heuristic_chars_div3_5_plus_4`, `is_estimate=True`), not a model-specific BPE tokenizer.

---

## 1. Architecture Summary

In Phase 2, `app/agent/orchestrator.py` separates the two consumers of automatic read-only tool outputs without executing tools twice or mutating raw tool results:

1. **Frontend & Conversation Context Path (Unchanged)**
   - `ToolExecutionSummary.data` inside `AgentChatResponse.tool_results` receives the untouched `exec_result` returned by `execute_automatic_tool()`.
   - `AgentChatResponse.products`, `PendingConfirmationView`, and `conversation_item_context` retain full product images, cart IDs, wishlist row IDs, and tracking structures.
2. **Groq `role="tool"` Message Path (Refined)**
   - `app.data_refining.project_tool_result(tool_name=..., raw_data=exec_result, audience="llm")` validates, redacts sensitive keys, projects only domain-relevant LLM fields, applies `TokenBudgetManager` with critical-field protection, and serializes via `safe_json_dumps(...)`.
   - If validation/refinement raises `RefinementError`, the orchestrator sends `{"status": "error", "error": "Tool result failed data validation and could not be refined safely."}` to Groq rather than fabricating commerce data or returning `{}`.

---

## 2. Synthetic Payload & Estimated Token Comparison

Measured using deterministic sorted compact JSON (`raw_bytes`, `refined_bytes`) and `estimate_tokens`:

| Tool | Domain | Raw Bytes | Refined Bytes | Byte Reduction | Raw Est. Tokens | Refined Est. Tokens | Est. Token Reduction | Refinement Overhead |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `search_products` (3 items) | `product_search` | 2,697 | 1,327 | 50.8% | 775 | 384 | 50.5% | 1.059 ms |
| `get_product_details` | `product_details` | 689 | 432 | 37.3% | 201 | 128 | 36.3% | 0.278 ms |
| `view_cart` (2 items) | `cart` | 779 | 410 | 47.4% | 226 | 122 | 46.0% | 0.498 ms |
| `view_wishlist` (3 items) | `wishlist` | 808 | 283 | 65.0% | 235 | 85 | 63.8% | 0.601 ms |
| `get_order_history` (2 orders) | `order_history` | 2,091 | 743 | 64.5% | 602 | 217 | 64.0% | 0.930 ms |
| `get_order_details` | `order_details` | 1,348 | 716 | 46.9% | 390 | 209 | 46.4% | 0.452 ms |
| `track_order` (5 events) | `shipment_tracking` | 1,590 | 844 | 46.9% | 459 | 246 | 46.4% | 0.394 ms |

**Aggregate across the 7 synthetic samples:** `10,002 B` raw -> `4,755 B` refined (`52.5%` combined byte reduction).

---

## 3. Field Inclusion & Exclusion Matrix

| Domain | Included in LLM Projection | Omitted from LLM Projection (Preserved in Frontend Result) |
|---|---|---|
| `product_search` | `product_id`, `name`, `price`, `available_sizes`, `available_colors`, `stock`, bounded `description` (200 chars), `category`, `semanticScore` | `image`, `images`, `slug`, `actualPrice`, `originalPrice`, `sizeStock`, `filter_report`, sensitive keys |
| `product_details` | `product_id`, `name`, `price`, `actualPrice`, `originalPrice`, `category`, `subcategory`, `description` (400 chars), `available_sizes`, `available_colors`, `sizeStock`, `stock`, `rating` | `image`, `images`, `slug`, timestamps, sensitive keys |
| `cart` | `status`, `item_count`, `subtotal`, `currency`, items (`cart_id`, `product_id`, `name`, `quantity`, `selectedSize`, `selectedColor`, `price`, `stock`) | Item `images`, descriptive `note`, raw `summary`, sensitive keys |
| `wishlist` | `status`, `count`, items (`product_id`, `name`, `price`) | Wishlist row `id` (prevents `product_id` confusion), `images`, `created_at`, `summary`, sensitive keys |
| `order_history` | `status`, `count`, `empty`, `history_truncated`, compact `orders` (`order_id`, `order_number`, `status`, `shipment_status`, `total_amount`, `payment_status`, `created_at`, `delivery_date`, `item_count`, `items_summary`) | Duplicated `order_summaries`, `meta`, full `destination`/`shippingAddress`, `trackingEvents`, payment credentials |
| `order_details` | `status`, `order` (`order_id`, `order_number`, `order_status`, `total_amount`, `payment_method`, `payment_status`, `created_at`, `delivery_date`, `shipping_region {city, state}`, compact `items`, compact `shipment`), `latest_tracking_event` | `updatedAt`, street/phone/pincode PII, full duplicated `events`/`trackingEvents` arrays |
| `shipment_tracking` | `status`, `tracking_available`, `shipment_created`, `awb_assigned`, `has_tracking_events`, `order_id`, `order_number`, `order_status`, `shipment_status`, `courier_name`, `tracking_number`, `tracking_url`, `estimated_delivery`, `delivered_at`, `latest_event`, `recent_events` (max 3) | Duplicated raw `shipment`/`local_shipment` blobs, excess historical scans, unvalidated Shiprocket wrappers |

---

## 4. Remaining Limitations & Next Steps
- **Not verified live against Groq API**: Actual prompt token savings with `openai/gpt-oss-120b` must be validated against staging telemetry (`groq_calls[].token_usage` vs `refinement_estimated_tokens`).
- **Heuristic estimator**: Token counts in `app/data_refining/token_budget.py` are conservative character heuristics (`is_estimate=True`), not exact BPE counts.
- **No Phase 3 changes performed**: No GraphQL, no second agent, no Dripzoid API changes, and no conversation-history pruning were introduced.
