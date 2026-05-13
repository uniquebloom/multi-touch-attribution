"""Build all Jupyter notebooks as proper .ipynb JSON. Run from project root."""

import json
from pathlib import Path

ROOT = Path(__file__).parent.parent


def nb(cells):
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3.11.0"}},
        "cells": cells,
    }

def md(src): return {"cell_type": "markdown", "metadata": {}, "source": src, "id": "md"}
def code(src): return {"cell_type": "code", "metadata": {}, "source": src, "outputs": [], "execution_count": None, "id": "code"}


nb1 = nb([
    md("""# Multi-Touch Attribution Comparison
## Notebook 1 — Exploratory Data Analysis

**Objective:** Understand the structure of 10,000 synthetic customer journeys before
running any attribution model.

**Dataset:** Synthetic journeys with 5 channels (Paid Search, Display, Email, Social,
Organic) and a known ground-truth data-generating process. Each channel has a true
causal uplift parameter — this lets us benchmark which attribution model recovers the
truth best, something impossible with real data.

**Ground-truth causal uplifts (baked into the simulator):**
| Channel | True uplift | True budget share |
|---------|------------|------------------|
| Paid Search | 0.35 | 35.7% |
| Display | 0.05 | 5.1% |
| Email | 0.20 | 20.4% |
| Social | 0.08 | 8.2% |
| Organic | 0.30 | 30.6% |
"""),
    code("""import sys; sys.path.insert(0, '..')
import warnings; warnings.filterwarnings('ignore')
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from src.data import generate_journeys, compute_channel_stats, TRUE_BUDGET_SHARE, TRUE_UPLIFT

df = generate_journeys(n_customers=10_000, seed=42)
n_conv = df[df['journey_converted']]['customer_id'].nunique()
n_total = df['customer_id'].nunique()
print(f"Customers: {n_total:,} | Conversions: {n_conv:,} | Conversion rate: {n_conv/n_total:.1%}")
df.head(8)"""),
    md("## 1. Channel Touch Distribution"),
    code("""stats = compute_channel_stats(df)
stats['true_uplift'] = [TRUE_UPLIFT[c] for c in stats['channel']]
stats"""),
    md("""**Observation:** Display and Social have many touches but low true uplift — they are
'awareness' channels that appear in many journeys by chance. Attribution models that
weight on presence (first/last touch) will overestimate their contribution.\n
Organic has the second-highest conversion rate (71%) despite being 'free', reflecting
its high true uplift (0.30)."""),
    md("## 2. Journey Length Distribution"),
    code("""img = mpimg.imread('../figures/02_journey_length.png')
plt.figure(figsize=(9, 5)); plt.imshow(img); plt.axis('off'); plt.tight_layout(); plt.show()"""),
    md("## 3. Channel Transition Heatmap"),
    code("""img = mpimg.imread('../figures/01_channel_transitions.png')
plt.figure(figsize=(8, 6)); plt.imshow(img); plt.axis('off'); plt.tight_layout(); plt.show()"""),
    md("""**Reading the heatmap:** Paid Search → Organic is the most common transition (high
re-engagement path). Display → Social is also common (awareness funnel). This matrix
is what the Markov chain attribution model uses to compute removal effects."""),
])


nb2 = nb([
    md("""# Multi-Touch Attribution Comparison
## Notebook 2 — Five Attribution Models

We run five methods on the same 10,000-journey dataset and compare their
implied budget allocations against the **known ground truth**.

| Model | Core idea | Best for |
|-------|-----------|----------|
| **Last touch** | 100% to final channel | Short, intent-driven funnels |
| **First touch** | 100% to first channel | Awareness / acquisition focus |
| **Linear** | Equal split | Simple, unbiased baseline |
| **Time decay** | Exponentially more to recent | Long funnels, recency matters |
| **Markov chain** | Removal effect on transition graph | Complex multi-channel funnels |
"""),
    code("""import sys; sys.path.insert(0, '..')
import warnings; warnings.filterwarnings('ignore')
import pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.image as mpimg
from src.data import generate_journeys, TRUE_BUDGET_SHARE
from src.attribution import run_all, budget_error, last_touch, first_touch, linear, time_decay, markov_chain

df = generate_journeys(seed=42)
print("Data loaded:", len(df), "rows")"""),
    md("## 1. Run All Five Models"),
    code("""comp = run_all(df)
comp"""),
    md("## 2. Visual Comparison"),
    code("""img = mpimg.imread('../figures/03_attribution_comparison.png')
plt.figure(figsize=(13, 6)); plt.imshow(img); plt.axis('off'); plt.tight_layout(); plt.show()"""),
    md("""**Key observations:**
- All models **overestimate Display** (true: 5.1%) — it appears in many journeys by chance
- **First touch** heavily overweights Social/Display (awareness channels that appear first)
- **Last touch** underweights Email, which rarely closes (but has high true causal value)
- **Markov chain** is closest to truth for Paid Search and Email
- No model gets it perfectly right
"""),
    md("## 3. Accuracy vs Ground Truth"),
    code("""err = budget_error(comp)
err"""),
    code("""img = mpimg.imread('../figures/04_budget_error.png')
plt.figure(figsize=(8, 5)); plt.imshow(img); plt.axis('off'); plt.tight_layout(); plt.show()"""),
    md("""**Ranking by MAE vs true budget share:**
1. Last touch — MAE 0.061 (best in this simulation)
2. Time decay — MAE 0.075
3. Linear — MAE 0.077
4. Markov chain — MAE 0.096
5. First touch — MAE 0.130 (worst)

**Why does last touch win here?** In this simulation, high-uplift channels (Paid Search,
Organic) also tend to appear last because they capture high-intent behaviour. In a real
funnel where awareness channels close deals, last touch would fail badly."""),
    md("## 4. Radar Chart"),
    code("""img = mpimg.imread('../figures/05_radar_chart.png')
plt.figure(figsize=(8, 8)); plt.imshow(img); plt.axis('off'); plt.tight_layout(); plt.show()"""),
    md("""## 5. Budget Recommendation Table

If we had a £100k monthly budget, each model would allocate it differently:"""),
    code("""budget = 100_000
budget_rec = comp.copy()
models = ['last_touch','first_touch','linear','time_decay','markov_chain','true_budget_share']
for m in models:
    budget_rec[f'{m}_£'] = (budget_rec[m] * budget).round(0).astype(int)
budget_rec[['channel'] + [f'{m}_£' for m in models]]"""),
    md("""The range across models is stark — Display gets between £5,100 (truth) and £22,230
(first touch), a 4.4× difference. This directly translates to misallocated spend."""),
])


nb3 = nb([
    md("""# Multi-Touch Attribution Comparison
## Notebook 3 — Decision Memo

**To:** Marketing Leadership
**From:** Marketing Analytics
**Re:** Which attribution model should we use?

---

## Headline

No single model recovers the true causal contribution in all scenarios.
The right choice depends on your funnel structure, the business question,
and the risks of over/under-investing in specific channels.

## Results Summary

| Model | MAE vs truth | Display bias | Email bias | Recommended when |
|-------|-------------|-------------|-----------|-----------------|
| Last touch | **0.061** | Over×2.4 | Under×0.8 | Short funnels, direct response |
| Time decay | 0.075 | Over×2.8 | Under×0.7 | Recency matters, moderate funnel |
| Linear | 0.077 | Over×2.9 | Under×0.7 | Safe default, no strong priors |
| Markov chain | 0.096 | Over×3.4 | Under×0.5 | Complex funnels with clear paths |
| First touch | **0.130** | Over×4.4 | Under×0.5 | Pure acquisition focus only |
"""),
    code("""import sys; sys.path.insert(0, '..')
import warnings; warnings.filterwarnings('ignore')
import pandas as pd
from src.data import generate_journeys, TRUE_BUDGET_SHARE
from src.attribution import run_all, budget_error

df = generate_journeys(seed=42)
comp = run_all(df)
err = budget_error(comp)
err"""),
    md("""## When Each Model Makes Sense

### Last-touch
✅ Use when: your funnel is short (1–2 touches), you're optimising for direct response,
and users reliably convert on their last visit. E-commerce with high-intent keywords.

❌ Avoid when: you run awareness campaigns (TV, display, social) that warm up intent
before paid search closes — last touch will zero out all awareness investment.

### First-touch
✅ Use when: you care about acquisition channel ROI — who introduced the customer.
Good for subscription businesses where the first touchpoint determines LTV.

❌ Avoid when: your funnel is long and nurturing matters. You'll pour budget into
awareness channels that start journeys but don't cause conversion.

### Linear
✅ Use when: you have no strong beliefs about the funnel and want a safe, defensible
default that doesn't over-credit any single stage.

❌ Avoid when: you know some channels are genuinely more valuable. Linear will
equally credit a display impression and a branded search click.

### Time Decay
✅ Use when: the recency of a touch correlates with purchase intent — typical in
B2C retail with short consideration windows.

❌ Avoid when: you run long-consideration B2B funnels where a webinar from 3 months
ago genuinely created the opportunity.

### Markov Chain
✅ Use when: you have enough journey data (>5k conversions) to estimate stable
transition probabilities, and your funnel has meaningful sequential structure.

❌ Avoid when: data is sparse (unreliable transition estimates) or you need a
simple, explainable result for stakeholders.

---

## The Fundamental Limitation

All five models share the same flaw: they measure **correlation with conversion**,
not **causation**. Display appears in converting journeys because it's served to
everyone — not because it caused conversion. The only way to measure true causal
attribution is:
1. **Holdout experiments** (geo experiments, conversion lift studies)
2. **Uplift modeling** with randomised exposure
3. **Media Mix Modeling** with proper counterfactuals

Multi-touch attribution is a useful heuristic for **budget allocation** and
**relative channel ranking**, not a ground-truth causal measurement.
"""),
    code("""# Simulate what happens to revenue if we follow each model's budget recommendation
# Assume true conversion lift = f(budget × true_uplift_share)
# Budget = £100k, true revenue = hypothetical baseline * (1 + sum(budget_share_i * true_uplift_i))

import numpy as np
from src.data import TRUE_UPLIFT

CHANNELS = list(TRUE_UPLIFT.keys())
budget = 100_000
true_uplift_vec = np.array([TRUE_UPLIFT[c] for c in CHANNELS])

models = ['last_touch','first_touch','linear','time_decay','markov_chain','true_budget_share']
results = []
for m in models:
    shares = np.array([comp[comp['channel']==c][m].values[0] for c in CHANNELS])
    # Effective uplift = dot(budget_shares, true_uplifts), normalised to max=1
    eff = float(np.dot(shares, true_uplift_vec))
    results.append({'model': m, 'effective_uplift_score': round(eff, 4)})

res_df = pd.DataFrame(results).sort_values('effective_uplift_score', ascending=False)
best = res_df.iloc[0]['effective_uplift_score']
res_df['pct_of_optimal'] = (res_df['effective_uplift_score'] / best * 100).round(1)
res_df"""),
    md("""The effective uplift score shows how much revenue we'd generate by following each model's
budget recommendation, given the true channel uplifts. The gap between best and worst
models represents real money left on the table.

**Bottom line:** If you can only pick one model, use **time decay or linear** as a
robust default, and run holdout experiments every quarter to ground the model in
causality."""),
])


def save(cells, path):
    p = ROOT / path
    p.parent.mkdir(exist_ok=True)
    with open(p, "w") as f:
        json.dump(nb(cells), f, indent=2)
    print(f"Saved {p}")


if __name__ == "__main__":
    save(nb1["cells"], "notebooks/01_eda.ipynb")
    save(nb2["cells"], "notebooks/02_attribution_models.ipynb")
    save(nb3["cells"], "notebooks/03_decision_memo.ipynb")
    print("All notebooks built.")
