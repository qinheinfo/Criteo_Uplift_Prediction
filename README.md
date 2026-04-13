# Uplift Modeling on the Criteo Dataset

> Causal machine learning for smarter advertising — identifying users who convert *because* of an ad, not just users who convert.

---

## Overview

Standard conversion prediction models answer the wrong question. Targeting users most *likely* to convert wastes budget on people who would have purchased anyway. **Uplift modeling** solves this by estimating the *incremental effect* of an ad on each individual user — separating the persuadable from the indifferent.

This project applies three meta-learner approaches (S-Learner, T-Learner, X-Learner) to the Criteo Uplift Prediction Dataset, evaluates them using causal-appropriate metrics, and translates the best model into a concrete business ROI simulation.

---

## Dataset

**Criteo Uplift Prediction Dataset** — a large-scale, real-world retargeting advertising dataset.

| Property | Value |
|----------|-------|
| Total users | ~13.98 million |
| Features | 12 anonymised numeric features (f0–f11) |
| Treatment | Binary (1 = ad exposed, 0 = control) |
| Outcome | Binary conversion |
| Overall conversion rate | ~2–3% |

---

## Project Structure

```
├── Criteo_Uplift_Prediction.ipynb   # Main notebook
└── README.md
```

### Notebook Sections

| Section | Description |
|---------|-------------|
| 1.0 Environment Setup | Imports, colour palette, global config |
| 1.1 Data Loading & EDA | Dataset overview, feature distributions |
| 1.1b SRM Check | Validates randomisation between treatment and control groups |
| 1.2 Uplift Modeling | S-Learner, T-Learner, X-Learner training |
| 1.3 Score Distributions | Predicted uplift distributions per model |
| 1.4 Model Evaluation | Qini Curve & AUUC comparison |
| 1.5 Decile Analysis | Granular validation of T-Learner ranking quality |
| 1.6 Business ROI Simulation | ROI comparison across three targeting strategies |
| 1.7 Summary | Key findings and limitations |

---

## Methodology

### Meta-Learners

| Model | Approach | Key Characteristic |
|-------|---------|-------------------|
| **S-Learner** | Single model with treatment as a feature | Tends to underestimate heterogeneity |
| **T-Learner** | Separate models for treatment and control groups | Robust, stable on sparse data |
| **X-Learner** | Pseudo-ITE labels + propensity weighting | Powerful in theory, noise-sensitive on low conversion rates |

### Evaluation

- **Qini Curve & AUUC** — causal analogue of ROC/AUC, designed for uplift model evaluation
- **Decile Analysis** — validates ranking quality at a granular level
- Standard classification metrics (AUC, accuracy) are intentionally excluded — they cannot evaluate counterfactual performance

---

## Key Results

### Model Comparison (AUUC)

| Model | AUUC | Rank |
|-------|------|------|
| **T-Learner** | **3,876** | 🥇 |
| S-Learner | 2,459 | 🥈 |
| X-Learner | 1,253 | 🥉 |

**T-Learner is selected as the best model.** X-Learner underperforms due to the dataset's ~2% conversion rate: with 98% of pseudo-ITE labels dominated by Y=0 observations, the model cannot learn meaningful user rankings — a known failure mode of X-Learner on sparse outcome data.

### Business ROI Simulation

Assumptions: $0.01 ad cost per user, $10 revenue per conversion, 30% budget coverage.

| Strategy | Ad Spend | Profit | ROI |
|----------|---------|--------|-----|
| Random (30%) | $8,388 | $12,695 | 151% |
| Treat Everyone | $27,959 | $58,420 | 209% |
| **Smart Targeting (30%)** | **$8,388** | **$38,907** | **464%** |

- **$26,212 more profit** than random targeting at identical ad spend
- **$19,571 saved** versus full-coverage targeting
- **+313 percentage points** ROI gain over random

---

## Notable Findings

**Sleeping Dog Effect** — Decile analysis reveals that the bottom deciles (D9–D10) exhibit *negative* actual uplift: treatment actively harms conversion for these users. Targeting them would not only waste budget but reduce overall conversion rate. The model correctly pushes them to the bottom of the ranking.

**X-Learner Failure on Sparse Data** — Despite being the most complex model, X-Learner performs worst. Its pseudo-ITE construction amplifies noise when conversion rates are low, collapsing predicted uplift scores into a narrow band and reducing ranking to near-random.

---

## Tech Stack

| Library | Usage |
|---------|-------|
| `pandas` | Data manipulation |
| `numpy` | Numerical computation |
| `scikit-learn` | Random Forest, Logistic Regression, train/test split |
| `matplotlib` / `seaborn` | Visualisation |
| `scipy` | Statistical tests, numerical integration (AUUC) |

---

## Limitations

- Feature anonymisation (f0–f11) prevents domain-specific interpretation
- ROI simulation uses simplified assumptions; real deployment requires online A/B testing
- DR-Learner or neural uplift models may perform better in this sparse-outcome setting

---

## References

- Diemert, E., Betlei, A., Renaudin, C., & Amini, M. R. (2018). *A Large Scale Benchmark for Uplift Modeling*. AdKDD & TargetAd Workshop, KDD.
- Künzel, S. R., Sekhon, J. S., Bickel, P. J., & Yu, B. (2019). *Metalearners for estimating heterogeneous treatment effects using machine learning*. PNAS.
