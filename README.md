# ESG Scores vs Financial Performance — ML Analysis on S&P 500

**MSc Business Analytics Dissertation | Dublin Business School | 2026**

---

## Overview

This project investigates whether ESG (Environmental, Social, Governance) scores can predict financial performance across 50 S&P 500 companies using machine learning models.

The full pipeline covers data engineering, exploratory analysis, supervised ML modelling across 3 financial targets, and full model interpretability using SHAP values and Partial Dependence Plots.

---

## Research Question

> Can ESG pillar scores (Environmental, Social, Governance) predict risk-adjusted financial performance (Annual Return, Sharpe Ratio, Jensen's Alpha) in S&P 500 companies?

---

## Dataset

- **50 S&P 500 companies** — stock price data + ESG scores
- **500-row panel dataset** built from daily stock prices
- **Financial metrics computed:** Annual Return, Sharpe Ratio, Jensen's Alpha, Beta, Volatility, Alpha
- **Time split:** 2016–2022 train / 2023–2025 test
- Sources: Yahoo Finance (yfinance), manual ESG score compilation

---

## Pipeline

### Notebook 01 — Data Engineering
- Loaded stock price data, ESG scores, and returns data from multiple sources
- Mapped COMP codes to tickers
- Computed 6 financial metrics from daily stock prices
- Merged all sources into a clean 500-row panel dataset
- Saved to `processed_data.csv`

### Notebook 02 — Exploratory Data Analysis
- Descriptive statistics across ESG and financial columns
- Correlation heatmaps — ESG pillars vs financial metrics
- ESG distribution plots and financial metric distributions
- ESG bucket analysis — High / Medium / Low ESG vs financial performance boxplots
- Time series trends across companies
- Scatter matrix — ESG vs financial performance relationships
- Top vs bottom ESG performer comparison

### Notebook 03 — ML Models and Evaluation
- **3 targets:** Annual Return, Sharpe Ratio, Jensen's Alpha
- **3 models:** Linear Regression, Random Forest (300 estimators, max_depth=6), XGBoost
- Time-based train/test split — 2016–2022 train, 2023–2025 test
- Evaluation metrics: RMSE, MAE, R²
- Model comparison across all targets
- Saved trained models as `.pkl` files

### Notebook 04 — Interpretability (SHAP + PDP)
- SHAP TreeExplainer for Random Forest and XGBoost
- SHAP summary bar charts — global feature importance
- SHAP beeswarm plots — feature impact distribution per target (Annual Return, Sharpe Ratio, Jensen's Alpha)
- SHAP waterfall plots — individual prediction explanations
- SHAP dependence plots — ESG pillar interaction effects
- Partial Dependence Plots (1D) — marginal effect of each ESG pillar
- 2D PDP interaction plots — ESG pillar combinations

---

## Models

| Model | Type | Key Params |
|-------|------|------------|
| Linear Regression | Baseline | StandardScaler pipeline |
| Random Forest | Ensemble | 300 trees, max_depth=6, min_samples_leaf=3 |
| XGBoost | Gradient Boosting | Tuned regressor |

---

## Key Visualisations

| File | Description |
|------|-------------|
| `fig_01_correlation_full.png` | Full correlation heatmap |
| `fig_02_esg_vs_financial_corr.png` | ESG vs financial metrics correlation |
| `fig_05_bucket_boxplots.png` | ESG bucket vs financial performance |
| `fig_09_model_comparison.png` | RF vs XGBoost vs Linear Regression |
| `fig_11_feature_importance.png` | Feature importance — Random Forest |
| `fig_12_shap_bar_rf.png` | SHAP global importance — Random Forest |
| `fig_13_beeswarm_rf_*.png` | SHAP beeswarm per target |
| `fig_14_shap_waterfall.png` | SHAP waterfall — individual prediction |
| `fig_17_pdp_pillars.png` | Partial dependence — ESG pillars |
| `fig_18_2d_pdp.png` | 2D PDP — ESG pillar interactions |
| `fig_19_rf_vs_xgb.png` | Head-to-head model comparison |

---

## Tech Stack

- **Python** — Pandas, NumPy, Scikit-learn, XGBoost, SHAP, Matplotlib, Seaborn, SciPy, Joblib
- **Data sources** — Yahoo Finance, manual ESG compilation
- **Tools** — Jupyter Notebooks, Google Colab

---

## Project Structure

```
├── notebooks/
│   ├── 01_data_engineering.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_ml_models.ipynb
│   ├── 04_interpretability.ipynb
│   ├── fig_*.png                  # All generated visualisations
│   ├── processed_data.csv         # Final clean dataset
│   └── models/                    # Saved .pkl model files
├── datasets/
│   ├── stock_data_50_companies.xlsx
│   └── Full_Stock_Returns_Analysis.xlsx
└── README.md
```

---

## Author

**Sanjay Prakash Ravi**
MSc Business Analytics — Dublin Business School, 2026

- Portfolio: [sanjayprakash-git.github.io/portfolio](https://sanjayprakash-git.github.io/portfolio)
- LinkedIn: [linkedin.com/in/sanjay-prakash-a92291186](https://linkedin.com/in/sanjay-prakash-a92291186)
- GitHub: [github.com/sanjayprakash-git](https://github.com/sanjayprakash-git)
