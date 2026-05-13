"""
Synthetic customer journey generator for multi-touch attribution.

Generates journeys with a known ground-truth data-generating process so each
attribution method can be benchmarked against the true causal contribution.

Ground truth: Shapley-style contribution baked into the simulator.
  - Paid Search (PS): high intent, high conversion probability (+0.35 uplift)
  - Display (DI): awareness, low direct conversion (+0.05 uplift)
  - Email (EM): re-engagement, moderate conversion (+0.20 uplift)
  - Social (SO): broad awareness, low-moderate (+0.08 uplift)
  - Organic (OR): high intent (free), high conversion (+0.30 uplift)

True budget allocation (proportional to causal uplift) is used as the
ground truth against which each attribution model is evaluated.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict

CHANNELS = ["paid_search", "display", "email", "social", "organic"]

# True causal uplift per channel touch (probability increment toward conversion)
TRUE_UPLIFT = {
    "paid_search": 0.35,
    "display":     0.05,
    "email":       0.20,
    "social":      0.08,
    "organic":     0.30,
}

# Normalised true budget share (what a perfect model would recommend)
_total = sum(TRUE_UPLIFT.values())
TRUE_BUDGET_SHARE = {k: v / _total for k, v in TRUE_UPLIFT.items()}


def generate_journeys(
    n_customers: int = 10_000,
    max_touches: int = 6,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Return a long-format DataFrame of customer journey touchpoints.

    Columns:
        customer_id  : unique customer identifier
        touch_order  : 1-indexed position in journey
        channel      : channel name (one of CHANNELS)
        converted    : True on the last touchpoint if the journey ended in conversion
        journey_len  : total number of touches in this customer's journey

    Conversion probability is a sigmoid of the sum of per-channel uplifts,
    capped at 0.95.  Base conversion probability (zero touches) = 0.02.
    """
    rng = np.random.default_rng(seed)
    rows = []

    # Channel transition probabilities (realistic sequential behavior)
    # First touch: display and social dominate (awareness)
    first_touch_probs = np.array([0.25, 0.25, 0.10, 0.25, 0.15])
    # Subsequent touches conditioned on previous (simplified)
    transition = np.array([
        [0.20, 0.15, 0.25, 0.15, 0.25],  # after paid_search
        [0.30, 0.10, 0.15, 0.25, 0.20],  # after display
        [0.25, 0.10, 0.10, 0.20, 0.35],  # after email
        [0.30, 0.20, 0.15, 0.10, 0.25],  # after social
        [0.35, 0.10, 0.15, 0.15, 0.25],  # after organic
    ])
    ch_idx = {c: i for i, c in enumerate(CHANNELS)}

    for cid in range(n_customers):
        n_touches = int(rng.integers(1, max_touches + 1))
        journey = []
        prev = None
        for t in range(n_touches):
            if prev is None:
                probs = first_touch_probs
            else:
                probs = transition[ch_idx[prev]]
            probs = probs / probs.sum()
            ch = CHANNELS[rng.choice(len(CHANNELS), p=probs)]
            journey.append(ch)
            prev = ch

        # Conversion: sigmoid of cumulative causal uplift
        cumulative_uplift = sum(TRUE_UPLIFT[c] for c in journey)
        base = 0.02
        p_convert = base + (1 - base) / (1 + np.exp(-2 * (cumulative_uplift - 0.5)))
        p_convert = min(p_convert, 0.95)
        converted = bool(rng.random() < p_convert)

        for t, ch in enumerate(journey):
            rows.append({
                "customer_id": cid,
                "touch_order": t + 1,
                "channel": ch,
                "converted": converted and (t == len(journey) - 1),
                "journey_len": len(journey),
                "journey_converted": converted,
            })

    return pd.DataFrame(rows)


def compute_channel_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Summary: touches, converting journeys, conversion rate per channel."""
    converters = df[df["journey_converted"]]["customer_id"].unique()
    ch_stats = []
    for ch in CHANNELS:
        ch_df = df[df["channel"] == ch]
        n_touches = len(ch_df)
        n_journeys = ch_df["customer_id"].nunique()
        n_converting = ch_df[ch_df["customer_id"].isin(converters)]["customer_id"].nunique()
        ch_stats.append({
            "channel": ch,
            "total_touches": n_touches,
            "journeys_touched": n_journeys,
            "converting_journeys": n_converting,
            "conversion_rate": round(n_converting / n_journeys, 4) if n_journeys > 0 else 0,
            "true_budget_share": round(TRUE_BUDGET_SHARE[ch], 4),
        })
    return pd.DataFrame(ch_stats)


if __name__ == "__main__":
    df, = [generate_journeys()]
    df.to_csv("data/journeys.csv", index=False)
    stats = compute_channel_stats(df)
    print(stats.to_string(index=False))
    n_conv = df[df["journey_converted"]]["customer_id"].nunique()
    n_total = df["customer_id"].nunique()
    print(f"\nTotal customers: {n_total:,} | Conversions: {n_conv:,} | Rate: {n_conv/n_total:.1%}")
