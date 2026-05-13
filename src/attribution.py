"""
Five attribution models for multi-touch customer journeys.

Each model returns a dict mapping channel -> fractional credit (sums to 1.0
across all converting journeys), which can be interpreted as the implied
budget allocation recommendation.

Models implemented:
  1. last_touch    — 100% credit to the final channel before conversion
  2. first_touch   — 100% credit to the first channel in the journey
  3. linear        — Equal credit split across all touches in the journey
  4. time_decay    — Exponentially more credit to channels closer to conversion
  5. markov_chain  — Removal-effect method on channel transition graph

Reference for Markov chains:
  Anderl et al. (2016) "Mapping the customer journey: A graph-based framework
  for online attribution modeling", Int. J. of Research in Marketing.
"""

import numpy as np
import pandas as pd
from typing import Dict, List
from collections import defaultdict

CHANNELS = ["paid_search", "display", "email", "social", "organic"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_converting_journeys(df: pd.DataFrame) -> List[List[str]]:
    """Return list of channel sequences for converting customers only."""
    conv_ids = df[df["journey_converted"]]["customer_id"].unique()
    journeys = []
    for cid in conv_ids:
        seq = df[df["customer_id"] == cid].sort_values("touch_order")["channel"].tolist()
        journeys.append(seq)
    return journeys


def _normalise(credits: Dict[str, float]) -> Dict[str, float]:
    total = sum(credits.values())
    if total == 0:
        return {k: 1 / len(credits) for k in credits}
    return {k: v / total for k, v in credits.items()}


# ── Attribution models ────────────────────────────────────────────────────────

def last_touch(df: pd.DataFrame) -> Dict[str, float]:
    """100% credit to the last channel touched before conversion."""
    journeys = _get_converting_journeys(df)
    credits = defaultdict(float)
    for j in journeys:
        credits[j[-1]] += 1.0
    return _normalise(dict(credits))


def first_touch(df: pd.DataFrame) -> Dict[str, float]:
    """100% credit to the first channel in the journey."""
    journeys = _get_converting_journeys(df)
    credits = defaultdict(float)
    for j in journeys:
        credits[j[0]] += 1.0
    return _normalise(dict(credits))


def linear(df: pd.DataFrame) -> Dict[str, float]:
    """Equal credit split across every touch in the journey."""
    journeys = _get_converting_journeys(df)
    credits = defaultdict(float)
    for j in journeys:
        w = 1.0 / len(j)
        for ch in j:
            credits[ch] += w
    return _normalise(dict(credits))


def time_decay(df: pd.DataFrame, half_life: float = 7.0) -> Dict[str, float]:
    """
    Exponential decay: channels closer to conversion get more credit.
    half_life is in 'touch positions' (not calendar days in this simulation).
    Credit for touch at position k from end: 2^(-k/half_life).
    """
    journeys = _get_converting_journeys(df)
    credits = defaultdict(float)
    for j in journeys:
        n = len(j)
        weights = np.array([2 ** (-(n - 1 - i) / half_life) for i in range(n)])
        weights /= weights.sum()
        for ch, w in zip(j, weights):
            credits[ch] += float(w)
    return _normalise(dict(credits))


def markov_chain(df: pd.DataFrame) -> Dict[str, float]:
    """
    Markov-chain removal effect attribution (analytical absorption probabilities).

    Steps:
      1. Build a transition probability matrix over states:
         {start} ∪ CHANNELS ∪ {conversion, null}
      2. Use absorbing Markov chain theory: Q = transient×transient submatrix,
         R = transient→absorbing submatrix.
         Fundamental matrix N = (I - Q)^{-1}.
         Absorption prob from start = (N × R)[start, conversion].
      3. For each channel c, zero out its row/column and re-solve.
      4. Removal effect = 1 - P(conversion|c removed) / P(conversion|full).
      5. Normalise removal effects → budget share.

    This is exact (no Monte Carlo variance) and runs in milliseconds.
    """
    all_ids = df["customer_id"].unique()
    journeys_all = []
    for cid in all_ids:
        sub = df[df["customer_id"] == cid].sort_values("touch_order")
        seq = sub["channel"].tolist()
        converted = bool(sub["journey_converted"].iloc[0])
        journeys_all.append((seq, converted))

    transient_states = ["start"] + CHANNELS
    absorbing_states = ["conversion", "null"]
    all_states = transient_states + absorbing_states
    idx = {s: i for i, s in enumerate(all_states)}
    n_t = len(transient_states)

    def _build_matrix(journeys, remove_channel=None):
        counts = np.zeros((len(all_states), len(all_states)))
        for seq, converted in journeys:
            filtered = [c for c in seq if c != remove_channel]
            if not filtered:
                counts[idx["start"]][idx["null"]] += 1
                continue
            counts[idx["start"]][idx[filtered[0]]] += 1
            for a, b in zip(filtered[:-1], filtered[1:]):
                counts[idx[a]][idx[b]] += 1
            end = filtered[-1]
            if converted:
                counts[idx[end]][idx["conversion"]] += 1
            else:
                counts[idx[end]][idx["null"]] += 1
        # Normalise rows to probabilities
        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        return counts / row_sums

    def _absorption_prob(P):
        """P(conversion | start) via fundamental matrix."""
        Q = P[:n_t, :n_t]                    # transient → transient
        R = P[:n_t, n_t:]                     # transient → absorbing
        try:
            N = np.linalg.inv(np.eye(n_t) - Q)  # fundamental matrix
        except np.linalg.LinAlgError:
            return 0.0
        B = N @ R                              # absorption probabilities
        conv_col = absorbing_states.index("conversion")
        return float(B[0, conv_col])           # row 0 = "start" state

    P_full = _build_matrix(journeys_all)
    base_rate = _absorption_prob(P_full)

    removal_effects = {}
    for ch in CHANNELS:
        P_removed = _build_matrix(journeys_all, remove_channel=ch)
        rate_removed = _absorption_prob(P_removed)
        removal_effects[ch] = max(0.0, 1.0 - rate_removed / (base_rate + 1e-9))

    return _normalise(removal_effects)


# ── Comparison ────────────────────────────────────────────────────────────────

def run_all(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run all five models and return a comparison DataFrame.

    Rows = channels, columns = [last_touch, first_touch, linear,
                                 time_decay, markov_chain, true_budget_share].
    """
    from src.data import TRUE_BUDGET_SHARE
    models = {
        "last_touch":   last_touch(df),
        "first_touch":  first_touch(df),
        "linear":       linear(df),
        "time_decay":   time_decay(df),
        "markov_chain": markov_chain(df),
    }
    rows = []
    for ch in CHANNELS:
        row = {"channel": ch}
        for name, result in models.items():
            row[name] = round(result.get(ch, 0.0), 4)
        row["true_budget_share"] = round(TRUE_BUDGET_SHARE[ch], 4)
        rows.append(row)
    return pd.DataFrame(rows)


def budget_error(comparison_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each model, compute MAE and RMSE vs the true budget share.
    Lower is better.
    """
    models = ["last_touch", "first_touch", "linear", "time_decay", "markov_chain"]
    errors = []
    truth = comparison_df["true_budget_share"].values
    for m in models:
        pred = comparison_df[m].values
        mae = float(np.mean(np.abs(pred - truth)))
        rmse = float(np.sqrt(np.mean((pred - truth) ** 2)))
        errors.append({"model": m, "MAE": round(mae, 4), "RMSE": round(rmse, 4)})
    return pd.DataFrame(errors).sort_values("MAE")
