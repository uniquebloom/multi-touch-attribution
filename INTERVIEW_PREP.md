# INTERVIEW PREP — Multi-Touch Attribution Comparison

*Prepared for: Gulnaz | Date: 2026-05-13 | For personal use*

---

## Problem Statement & Why Hiring Managers Care

**The problem:** A customer visits your website after seeing a display ad, clicking a
Facebook post, and then searching for your brand. They convert. Which channel gets
credit, and how much budget should each receive next month?

**Why it matters:** Multi-touch attribution (MTA) directly drives marketing budget
allocation decisions. A wrong attribution model can misallocate millions — over-funding
display while starving email, or defunding awareness campaigns that prime intent.

**Why hiring managers care:**
- MTA is one of the most common analytical problems in marketing organisations
- The ability to explain WHY each model is wrong in specific scenarios signals depth
- Most analysts have used one attribution tool; few have benchmarked multiple methods
  against ground truth — this project does exactly that
- The transition from correlation-based attribution to causal methods (geo-experiments,
  uplift models) is a major industry trend; this project sets up that narrative

---

## Full Methodology

### Data Generation (src/data.py)

**10,000 synthetic customer journeys** across 5 channels with a known causal DGP.

**Why synthetic?** With real data you never know the true causal contribution of each
channel. By baking in ground-truth uplifts, we can measure model accuracy — something
impossible with real marketing data.

**Channel design:** Each channel has a true causal uplift parameter (probability
increment toward conversion per touch):
- Paid Search: 0.35 (high-intent, near-conversion)
- Organic: 0.30 (high-intent, high trust)
- Email: 0.20 (re-engagement, moderate intent)
- Social: 0.08 (awareness, moderate reach)
- Display: 0.05 (awareness, lowest causal value)

**Journey generation:**
1. Journey length: Uniform(1, 6) touches per customer
2. Channel sequence: Markov process with realistic transition matrix
   (Display/Social dominate first touch; Paid Search/Organic appear late)
3. Conversion: Sigmoid of cumulative uplift: `base + (1-base) / (1 + exp(-2*(uplift-0.5)))`
   This produces a 61.7% overall conversion rate — intentionally high to give all
   models sufficient signal

**Why multiplicative uplift?** A 0.35 increment in conversion probability is
interpretable and allows non-linear interactions (multiple high-uplift touches
compound their effect through the sigmoid).

---

### Five Attribution Models (src/attribution.py)

#### 1. Last Touch
- **Algorithm:** 100% credit to the channel in position -1 (final touch before conversion)
- **Implementation:** `defaultdict(float)` counting final channels across converting journeys, normalised
- **Why it's used in practice:** Simple, defensible, directly measurable in web analytics. Google Analytics default until 2023.
- **MAE: 0.061** — best in this simulation because high-uplift channels happen to close journeys

#### 2. First Touch
- **Algorithm:** 100% credit to channel in position 0
- **Why it's used:** Acquisition-focused teams care about which channel introduced the customer
- **MAE: 0.130** — worst in this simulation. Overweights Display/Social (which start journeys) and massively underweights channels with high causal value that appear later

#### 3. Linear
- **Algorithm:** Equal weight `1/n` per touch, where n = journey length. Each channel gets `1/n` for each touch they occupy
- **Why it's used:** Intuitive, no parameters, respects all touches
- **MAE: 0.077** — middle of the pack. Displays' over-representation in journeys still inflates its score

#### 4. Time Decay
- **Algorithm:** Exponential weights `2^(-(n-1-i)/half_life)` for touch at position i, normalised within journey. `half_life=7` touch positions
- **Parameter choice (half_life=7):** Calibrated so that touch 7 positions before conversion gets half the weight of the final touch. Sensible for weekly marketing cadences
- **MAE: 0.075** — second best. Correlates with last touch but distributes some credit earlier

#### 5. Markov Chain (Removal Effect)
- **Algorithm (Anderl et al. 2016):**
  1. Build state transition matrix over states: `{start} ∪ CHANNELS ∪ {conversion, null}`
  2. Solve absorption probabilities analytically: Q = transient×transient submatrix, R = transient→absorbing, fundamental matrix N = (I-Q)⁻¹, absorption prob = (N×R)[start, conversion]
  3. For each channel c: zero out its row/column and re-solve
  4. Removal effect = 1 - P(conversion|c removed) / P(conversion|all channels)
  5. Normalise removal effects → budget shares

- **Critical implementation note:** Must use the **analytical matrix solution**, NOT Monte Carlo random walk. Random walk requires ~500k simulations to converge; matrix inversion is exact and runs in milliseconds. My first implementation used Monte Carlo and gave near-uniform allocation (MAE 0.140); the analytical fix reduced MAE to 0.096.

- **MAE: 0.096** — fourth place but most theoretically sound for complex funnels

---

### Budget Error Metric

**MAE** = mean(|predicted_share - true_share|) across 5 channels. Simple, interpretable.
**RMSE** penalises large errors more — used as secondary metric to detect one-channel disasters (e.g., first touch assigning 22% to Display when truth is 5%).

---

## Key Findings with Exact Numbers

| Channel | True share | Last touch | First touch | Linear | Time decay | Markov |
|---------|-----------|------------|-------------|--------|------------|--------|
| Paid Search | **35.7%** | 30.0% | 28.2% | 29.4% | 29.5% | 33.0% |
| Display | **5.1%** | 12.3% | 22.2% | 14.8% | 14.5% | 17.2% |
| Email | **20.4%** | 15.8% | 10.6% | 14.7% | 14.9% | 10.8% |
| Social | **8.2%** | 16.2% | 23.4% | 17.8% | 17.5% | 20.0% |
| Organic | **30.6%** | 25.7% | 15.5% | 23.3% | 23.6% | 19.1% |

**All models overestimate Display.** Display gets 12–22% budget share across models
vs. a true causal contribution of 5.1%. This is the attribution fallacy in action:
Display is shown to everyone, so it's present in converting journeys — but its
presence is coincidental, not causal.

**Markov chain is closest for Paid Search (33.0% vs 35.7% truth)** but worst for
Display and Email. It struggles when channels have similar transition patterns.

---

## Code Design Decisions and Tradeoffs

| Decision | Alternative | Tradeoff |
|----------|------------|---------|
| Analytical Markov (matrix) | Monte Carlo simulation | Exact, fast; less intuitive to explain |
| Sigmoid conversion DGP | Logistic/threshold model | Smooth, differentiable; conversion rate very high (61.7%) |
| Half-life = 7 (time decay) | Half-life = 2 or 14 | 7 is neutral; smaller → closer to last touch |
| 10k customers | 100k | Fast to run; 10k gives stable estimates (SE < 0.5% on shares) |
| Long-format journey data | Wide pivot matrix | Easier filtering, matches real CRM/CDP exports |

---

## Anticipated Interview Q&A

### Q1: "Which attribution model is best?"

**A:** None is universally best — it depends on funnel structure and the business question. In this benchmark, last touch had the lowest MAE (0.061), but that's because high-uplift channels happen to close journeys in this simulation. In a funnel where awareness channels warm up intent before a final branded search, last touch would give zero credit to awareness and massively overinvest in search. My recommendation: use time decay or linear as a robust default, run holdout experiments quarterly to calibrate, and never treat any attribution model as ground truth for causal inference.

---

### Q2: "Walk me through the Markov chain model."

**A:** The Markov chain model treats the customer journey as a random walk through channel states. We build a transition probability matrix from observed journeys — for example, 30% of paid search touches are followed by an organic touch. We then solve for the probability of reaching the "conversion" absorbing state from "start" using fundamental matrix theory: P(convert) = (I-Q)⁻¹ × R, where Q is the transient-to-transient block and R is the transient-to-absorbing block. For each channel, we "remove" it by zeroing its row and column and re-solving. The removal effect — how much conversion probability drops when channel c is unavailable — becomes its attribution credit. This is more principled than heuristic models but requires enough data to estimate stable transition probabilities (roughly 5,000+ converting journeys).

---

### Q3: "Why does Display get over-credited by every model?"

**A:** Attribution fallacy from selection bias. Display is shown to almost every potential customer, so it appears in a large fraction of converting journeys — not because it caused conversion, but because it was shown to people who would have converted anyway. Every model that weights on "presence in converting journeys" will over-credit display. The only way to correctly attribute Display is a holdout experiment: show display to a random 50% and measure the conversion rate difference. The lift measures the true causal contribution. Attribution models measure correlation, not causation — that's their fundamental limitation.

---

### Q4: "What's the difference between attribution and Marketing Mix Modeling?"

**A:** Attribution is user-level and journey-based: it looks at each customer's touchpoints and allocates credit backward from conversion. It tells you "which channels were present when users converted." MMM is aggregate and regression-based: it correlates changes in weekly/monthly spend levels with changes in revenue, controlling for seasonality, price, etc. It tells you the elasticity of revenue to spend, not which individual touchpoints caused which conversions. They're complementary: MMM gives strategic budget allocation across channels; attribution gives tactical optimisation within channels. The key limitation of both is correlation-not-causation — MMM can be confounded by spend-and-demand co-movement; attribution by channel omnipresence.

---

### Q5: "How would you implement this in a production system?"

**A:** Four layers: (1) **Data pipeline** — join CRM data, ad platform impression logs, and web analytics into a unified customer-journey table keyed on customer_id × timestamp × channel. (2) **Model layer** — run the five models plus a data-driven model (logistic regression on journey features), scheduled weekly. (3) **Calibration** — run quarterly geo holdouts to measure true incremental lift per channel and use it to re-weight attribution scores toward causality. (4) **Output** — a budget allocation API that takes current channel shares and returns reallocation recommendations with confidence intervals. The Markov chain is the most production-ready of the five because it updates automatically as transition patterns change.

---

### Q6: "Your Markov chain ranks 4th on MAE. Isn't it supposed to be the best?"

**A:** Theoretically yes, but three issues limit it here. First, the synthetic data uses a relatively simple DGP (sigmoid uplift + Markov transitions) that last touch and time decay happen to approximate well. In messy real data with many channels and long windows, Markov's advantage grows. Second, the removal effect doesn't isolate causation — it measures structural importance in the transition graph, which can confound frequency with causality (high-frequency channels like Social look important even with low uplift). Third, with 5 channels and 10k journeys, the transition matrix is stable, but in real systems with 20+ channels and sparse paths, transition estimates become noisy. Markov needs more data to shine.

---

### Q7: "What's a 'data-driven' attribution model?"

**A:** Data-driven attribution (DDA) uses a machine learning model trained on the observed journey data to predict conversion probability, then attributes credit by measuring how each channel changes that probability (similar in spirit to Markov removal effects but using a learned model). Google's DDA uses a logistic regression or gradient boosting model; Salesforce uses a similar approach. Advantages: automatically weights channels by their predictive importance, handles non-linear interactions. Disadvantages: still correlational — a channel that appears in every journey will always look important regardless of causality. Also opaque: stakeholders struggle to understand why Display suddenly got 2% vs 15%.

---

### Q8: "How do you explain attribution results to a CMO?"

**A:** I frame it as a spectrum from "simple and wrong in predictable ways" to "complex and wrong in unpredictable ways." I show the budget table — here's what last touch says, here's what the Markov model says, here's the range of uncertainty. Then I anchor to a ground truth: our last geo experiment showed Display drove 3% incremental lift, so any model giving Display 20% budget share is wrong by a factor of 6. The attribution model is a directional tool for relative channel ranking; it's not a measurement. If we need to know the true ROI of a specific channel, we need to run an experiment.

---

## In Production I Would Extend By...

1. **Shapley value attribution** — mathematically the "fair" allocation under coalition game theory. Exact for small channel sets (2^5 = 32 coalitions here); approximated for large sets. More defensible than removal effects.

2. **Calibration against holdout experiments** — run geo or conversion lift tests for each channel annually, then scale attribution weights toward the experimentally measured incremental rates.

3. **Recency weighting on journey data** — journeys from 6 months ago are less relevant than last week. Rolling 90-day window with exponential decay on older journeys.

4. **Cross-device stitching** — in real data, the same customer appears on mobile, desktop, and tablet with different cookies. Without identity resolution, you get fragmented journeys that over-credit direct/organic.

5. **Incrementality-adjusted attribution** — multiply each channel's attribution credit by its experimentally measured incremental rate (e.g., Display has a 10% incremental rate, so halve its attribution-assigned budget share).

---

## Honest Limitations

1. **61.7% conversion rate is unrealistically high.** Real B2C conversion rates are 1–5%. High conversion rates help attribution models because almost every journey converts, making channel patterns clearer. At 2% conversion, all models would have higher MAE.

2. **Five-channel setting is too clean.** Real attribution involves 15–30 channels, offline touchpoints, view-through impressions, and cross-device journeys. The Markov transition matrix becomes sparse and unstable.

3. **No view-through impressions.** Real display attribution includes impressions (not just clicks), which are never observable with certainty in the customer journey.

4. **Ground truth is not truly causal.** Even the "true budget share" I defined is based on the average causal uplift per touch, not on counterfactual individual-level treatment effects. A proper causal ground truth requires random assignment to exposure.

5. **Markov chain doesn't model time.** A real Markov attribution should incorporate time between touches (same-session vs. cross-session). The current model treats a 3-week-old display impression the same as a same-day retargeting click.
