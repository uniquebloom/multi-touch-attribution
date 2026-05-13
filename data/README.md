# Data Directory

## journeys.csv — Synthetic customer journeys

Long-format: one row per touchpoint.

| Column | Type | Description |
|--------|------|-------------|
| `customer_id` | int | Unique customer (0–9,999) |
| `touch_order` | int | 1-indexed position in journey |
| `channel` | str | paid_search / display / email / social / organic |
| `converted` | bool | True on the last touch of a converting journey |
| `journey_len` | int | Total touches for this customer |
| `journey_converted` | bool | Whether this customer converted at all |

**Ground-truth uplifts:** paid_search=0.35, display=0.05, email=0.20, social=0.08, organic=0.30

## attribution_comparison.csv — Model outputs

One row per channel, one column per model plus `true_budget_share`.

## budget_error.csv — Accuracy metrics

MAE and RMSE vs true budget share for each of the five models.
