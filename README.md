# Multi-Touch Attribution Comparison

Five attribution models benchmarked against a known ground truth on 10,000 synthetic
customer journeys. Shows exactly where each model wins, where it fails, and when to
use it.

---

## TL;DR — Key Findings

| Model | MAE vs truth | Best channel estimate | Worst channel estimate |
|-------|-------------|----------------------|----------------------|
| **Last touch** | **0.061** ✅ | Organic (closest) | Email (under) |
| Time decay | 0.075 | Paid Search | Display (over 3×) |
| Linear | 0.077 | Balanced | Display (over 3×) |
| Markov chain | 0.096 | Paid Search | Display (over 3×) |
| **First touch** | **0.130** ❌ | — | Display (over 4×) |

**Every model overestimates Display** (true budget share: 5.1%; models assign 12–22%).
Display benefits from selection bias — it's shown to everyone, so it appears in
converting journeys by chance.

**Last touch wins in this simulation** because high-uplift channels (Paid Search,
Organic) happen to close the journey. In a funnel where awareness channels matter
more, last touch would fail.

**Markov chains are most principled** but most sensitive to data quality and
require proper matrix-based removal-effect computation (not Monte Carlo simulation).

---

## Problem Statement

A marketing team runs campaigns across 5 channels. At month-end, they have a budget
reallocation decision: which channels drove conversions? Traditional last-touch
attribution says "give all credit to the final click." But is that right?

This project runs five attribution methods on the same data and shows how the
budget recommendation changes — sometimes by 4× for the same channel.

---

## Stack

| Package | Purpose |
|---------|---------|
| `numpy`, `pandas` | Data generation and manipulation |
| `scipy` | Statistical utilities |
| `matplotlib`, `seaborn` | 5 publication-quality figures |
| `nbformat` | Reproducible notebook generation |

---

## Project Structure

```
multi-touch-attribution/
├── data/
│   ├── journeys.csv                    # 10k synthetic customer journeys (long format)
│   ├── attribution_comparison.csv      # Budget share by model and channel
│   ├── budget_error.csv                # MAE/RMSE per model vs truth
│   └── README.md
├── src/
│   ├── data.py                         # Journey generator with known ground truth
│   ├── attribution.py                  # Five models + comparison utilities
│   └── visualize.py                    # Plotting helpers
├── notebooks/
│   ├── 01_eda.ipynb                    # Data exploration, channel stats, transitions
│   ├── 02_attribution_models.ipynb     # All five models, visual comparison
│   └── 03_decision_memo.ipynb          # Budget recommendation memo
├── scripts/
│   └── build_notebooks.py
├── figures/                             # 5 PNG charts
├── INTERVIEW_PREP.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## Setup

```bash
git clone https://github.com/uniquebloom/multi-touch-attribution.git
cd multi-touch-attribution
pip install -r requirements.txt

# Generate data
python src/data.py

# Build notebooks
python scripts/build_notebooks.py

# Run comparison
python -c "
from src.data import generate_journeys
from src.attribution import run_all, budget_error
df = generate_journeys()
print(run_all(df).to_string(index=False))
print(budget_error(run_all(df)).to_string(index=False))
"
```

---

## Roadmap

1. **Shapley value attribution** — game-theoretic fair allocation (computationally expensive)
2. **Data-driven attribution via logistic regression** — train a model on observed journeys
3. **Counterfactual Markov** — use holdout data to calibrate the Markov removal effects
4. **Position-based model** — 40/40/20 (first, last, middle) as a common industry default
5. **Apply to real Criteo attribution dataset** — [available on Kaggle](https://www.kaggle.com/datasets/arashnic/ctr-in-online-advertising)

---

## License

MIT © 2026 Gulnaz
