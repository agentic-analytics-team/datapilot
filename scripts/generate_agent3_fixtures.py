#!/usr/bin/env python3
"""
Synthetic fixtures for Agent 3 (Analytics & ML Agent).

Generates, deterministically (SEED=42):
  tests/fixtures/agent3/data/*_raw.csv            raw data with injected quality issues (what Agent 1 profiles)
  tests/fixtures/agent3/data/*_preprocessed.csv   cleaned data (what Agent 3 receives as "structured dataset")
  tests/fixtures/agent3/data/segments_truth.csv   hidden ground truth for clustering evaluation (never a feature)
  tests/fixtures/agent3/agent1_outputs/*.json     mock Agent 1 output (Business & Data Understanding)
  tests/fixtures/agent3/agent2_outputs/*.json     mock Agent 2 output (Analysis Planning)
  tests/fixtures/agent3/states/*.json             full LangGraph state handed to Agent 3
  tests/fixtures/agent3/negative/*                failure-injection cases + manifest.json
  tests/fixtures/agent3/expected/*.json           planted drivers + acceptance thresholds

Run from the repo root:  python generate_fixtures.py
Requires: numpy, pandas
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "agent3"
DATA, A1, A2, STATE, NEG, EXP = (ROOT / p for p in
                                 ("data", "agent1_outputs", "agent2_outputs", "states", "negative", "expected"))
for d in (DATA, A1, A2, STATE, NEG, EXP):
    d.mkdir(parents=True, exist_ok=True)


def dump(obj, path):
    def default(o):
        if hasattr(o, "item"):
            return o.item()
        return str(o)
    Path(path).write_text(json.dumps(obj, indent=2, default=default))


# --------------------------------------------------------------------------- helpers
def make_profile(df):
    num = df.select_dtypes("number").columns.tolist()
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "numeric_columns": num,
        "categorical_columns": [c for c in df.columns if c not in num],
        "missing_pct": {c: round(float(df[c].isna().mean() * 100), 2) for c in df.columns if df[c].isna().any()},
        "duplicate_rows": int(df.duplicated().sum()),
        "unique_counts": {c: int(df[c].nunique()) for c in df.columns},
        "memory_mb": round(float(df.memory_usage(deep=True).sum() / 1e6), 3),
    }


def quality_issues(df):
    issues, n = [], len(df)
    sev = lambda f: "high" if f > .10 else "medium" if f > .03 else "low"
    for c in df.columns:
        m = int(df[c].isna().sum())
        if m:
            issues.append({"issue": "missing_values", "column": c, "count": m,
                           "pct": round(m / n * 100, 2), "severity": sev(m / n)})
    d = int(df.duplicated().sum())
    if d:
        issues.append({"issue": "duplicate_rows", "column": None, "count": d,
                       "pct": round(d / n * 100, 2), "severity": sev(d / n)})
    for c in [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]:
        coerced = pd.to_numeric(df[c], errors="coerce")
        bad = int(coerced.isna().sum() - df[c].isna().sum())
        if coerced.notna().mean() > .9 and bad > 0:
            issues.append({"issue": "numeric_stored_as_text", "column": c, "count": bad,
                           "pct": round(bad / n * 100, 2), "severity": "medium"})
        s = df[c].dropna().astype(str)
        if s.nunique() > s.str.strip().str.lower().nunique():
            issues.append({"issue": "inconsistent_categories", "column": c,
                           "count": int(s.nunique() - s.str.strip().str.lower().nunique()),
                           "pct": None, "severity": "low"})
    for c in df.select_dtypes("number").columns:
        sd = df[c].std()
        if sd and sd > 0:
            k = int((((df[c] - df[c].mean()) / sd).abs() > 6).sum())
            if k:
                issues.append({"issue": "extreme_outliers", "column": c, "count": k,
                               "pct": round(k / n * 100, 2), "severity": "medium"})
    if "date" in df.columns:
        d = pd.to_datetime(df["date"], errors="coerce").dropna().sort_values().drop_duplicates()
        gaps = int(len(pd.date_range(d.min(), d.max(), freq="D")) - len(d))
        if gaps:
            issues.append({"issue": "missing_dates", "column": "date", "count": gaps,
                           "pct": round(gaps / (len(d) + gaps) * 100, 2), "severity": "medium"})
    return issues


def add_missing(df, rng, col, frac):
    idx = rng.choice(df.index, int(len(df) * frac), replace=False)
    df.loc[idx, col] = np.nan


def add_dups(df, rng, frac):
    idx = rng.choice(len(df), int(len(df) * frac), replace=False)
    return pd.concat([df, df.iloc[idx]], ignore_index=True)


# --------------------------------------------------------------------------- 1. CHURN (classification)
def churn(rng):
    n = 5000
    tenure = np.clip(rng.exponential(24, n).round(), 1, 72).astype(int)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.55, .25, .20])
    internet = rng.choice(["Fiber", "DSL", "None"], n, p=[.45, .35, .20])
    base = {"Fiber": 85, "DSL": 55, "None": 25}
    monthly = np.clip(np.array([base[i] for i in internet]) + rng.normal(0, 8, n), 18, 130).round(2)
    tickets = rng.poisson(1.2, n)
    tech = rng.choice(["Yes", "No"], n, p=[.35, .65])
    pay = rng.choice(["Credit card", "Bank transfer", "Electronic check", "Mailed check"], n, p=[.25, .25, .30, .20])
    senior = rng.choice([0, 1], n, p=[.84, .16])
    logit = (-0.6 - 0.045 * tenure + 1.1 * (contract == "Month-to-month") - 0.9 * (contract == "Two year")
             + 0.02 * (monthly - 60) + 0.30 * tickets + 0.6 * (internet == "Fiber")
             - 0.5 * (tech == "Yes") + 0.4 * (pay == "Electronic check") + 0.2 * senior)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame({
        "customer_id": [f"C{100000 + i}" for i in range(n)],
        "tenure_months": tenure, "contract": contract, "internet_service": internet,
        "monthly_charges": monthly, "total_charges": (tenure * monthly * rng.uniform(.95, 1.05, n)).round(2),
        "support_tickets": tickets, "tech_support": tech, "payment_method": pay,
        "senior_citizen": senior, "churn": y})
    raw = df.copy()
    add_missing(raw, rng, "monthly_charges", .03)
    raw["total_charges"] = raw["total_charges"].astype(object)
    raw.loc[rng.choice(raw.index, 50, replace=False), "total_charges"] = " "
    raw.loc[rng.choice(raw.index, 10, replace=False), "monthly_charges"] *= 8
    raw = add_dups(raw, rng, .01)

    c = raw.drop_duplicates().copy()
    c["total_charges"] = pd.to_numeric(c["total_charges"], errors="coerce")
    c["monthly_charges"] = c["monthly_charges"].fillna(c.groupby("internet_service")["monthly_charges"].transform("median"))
    lo, hi = c["monthly_charges"].quantile([.01, .99])
    c["monthly_charges"] = c["monthly_charges"].clip(lo, hi).round(2)
    c["total_charges"] = c["total_charges"].fillna(c["tenure_months"] * c["monthly_charges"]).round(2)
    return raw, c.reset_index(drop=True)


# --------------------------------------------------------------------------- 2. SALES (regression; "Why did sales drop in Q2?")
def sales(rng):
    S, M = 60, 24  # Jan-2023 .. Dec-2024; Q2-2024 = month idx 15,16,17
    region = rng.choice(["North", "South", "East", "West"], S)
    size = rng.integers(8000, 40000, S)
    has_comp = rng.random(S) < .40
    comp_open = np.where(rng.random(S) < .7, rng.integers(15, 18, S), rng.integers(0, 24, S))
    disrupted = rng.random(S) < .50
    rows = []
    for s in range(S):
        for m in range(M):
            period = pd.Timestamp(2023 + m // 12, m % 12 + 1, 1)
            season = 1 + 0.12 * np.sin(2 * np.pi * (m % 12 - 2) / 12) + (0.08 if m % 12 == 11 else 0)
            q2_24 = 15 <= m <= 17
            comp = int(has_comp[s] and m >= comp_open[s])
            stock = float(np.clip(rng.normal(.04, .015) + (rng.normal(.10, .03) if q2_24 and disrupted[s] else 0), 0, .5))
            mkt = size[s] / 1000 * 1.6 * rng.uniform(.8, 1.2) * (0.75 if q2_24 else 1.0)
            price = rng.normal(1.0, .05)
            promo = int(rng.poisson(4))
            base = size[s] / 1000 * 22
            rev = (base * season * (1 + 0.012 * promo - 1.4 * (stock - .04) - 0.10 * comp - 0.25 * (price - 1))
                   + 2.2 * mkt + rng.normal(0, .04 * base))
            traffic = size[s] * .9 * season * (1 - .5 * comp * .3) + rng.normal(0, 600)
            rows.append([f"S{s + 1:03d}", region[s], int(size[s]), period.strftime("%Y-%m-%d"), period.year,
                         f"Q{(period.month - 1) // 3 + 1}", round(mkt, 2), round(price, 3), promo, comp,
                         round(stock, 4), round(traffic, 0), round(rev, 2)])
    df = pd.DataFrame(rows, columns=["store_id", "region", "store_size_sqft", "month", "year", "quarter",
                                     "marketing_spend_k", "avg_price_index", "promo_days", "competitor_nearby",
                                     "stockout_rate", "foot_traffic", "revenue_k"])
    raw = df.copy()
    add_missing(raw, rng, "marketing_spend_k", .04)
    add_missing(raw, rng, "foot_traffic", .03)
    raw.loc[rng.choice(raw.index, 6, replace=False), "revenue_k"] *= 8
    idx = rng.choice(raw.index, int(len(raw) * .05), replace=False)
    raw.loc[idx, "region"] = [r.upper() if i % 2 else f" {r.lower()}" for i, r in enumerate(raw.loc[idx, "region"])]
    raw = add_dups(raw, rng, .015)

    c = raw.drop_duplicates().copy()
    c["region"] = c["region"].str.strip().str.title()
    for col in ["marketing_spend_k", "foot_traffic"]:
        c[col] = c[col].fillna(c.groupby("store_id")[col].transform("median"))
    med = c.groupby("store_id")["revenue_k"].transform("median")
    bad = c["revenue_k"] > 3 * med
    c.loc[bad, "revenue_k"] = med[bad]
    c["marketing_spend_k"] = c["marketing_spend_k"].round(2)
    return raw, c.sort_values(["store_id", "month"]).reset_index(drop=True)


# --------------------------------------------------------------------------- 3. SEGMENTS (clustering)
SEG_NAMES = ["Champions", "Loyal", "At-Risk", "Hibernating"]


def segments(rng):
    n = 3000
    seg = rng.choice(4, n, p=[.15, .30, .25, .30])
    rec_mean = np.array([12, 35, 110, 260])[seg]
    recency = np.clip(rng.gamma(4, rec_mean / 4), 1, 720).round().astype(int)
    freq = rng.poisson(np.array([30, 15, 6, 1.5])[seg]) + 1
    aov = rng.lognormal(np.log(np.array([95, 60, 70, 35])[seg]), .25)
    div = np.clip(rng.normal(np.array([6, 4, 3, 1.5])[seg], .8), 1, 8).round().astype(int)
    a, b = np.array([(2, 8), (4, 6), (6, 4), (7, 3)])[seg].T
    disc = rng.beta(a, b).round(3)
    df = pd.DataFrame({
        "customer_id": [f"U{200000 + i}" for i in range(n)], "recency_days": recency, "frequency": freq,
        "total_spend": (freq * aov).round(2), "avg_order_value": aov.round(2), "category_diversity": div,
        "discount_usage_rate": disc, "tenure_months": rng.integers(3, 61, n),
        "support_contacts": rng.poisson(np.array([.5, .8, 1.5, .3])[seg])})
    truth = pd.DataFrame({"customer_id": df.customer_id, "true_segment": [SEG_NAMES[i] for i in seg]})
    raw = df.copy()
    add_missing(raw, rng, "avg_order_value", .02)
    raw.loc[rng.choice(raw.index, 5, replace=False), "recency_days"] = -1
    raw = add_dups(raw, rng, .01)

    c = raw.drop_duplicates()
    c = c[c["recency_days"] >= 0].copy()
    c["avg_order_value"] = c["avg_order_value"].fillna((c["total_spend"] / c["frequency"]).round(2))
    c = c.reset_index(drop=True)
    return raw, c, truth[truth.customer_id.isin(c.customer_id)].reset_index(drop=True)


# --------------------------------------------------------------------------- 4. DEMAND (time series)
def demand(rng):
    dates = pd.date_range("2022-01-01", "2024-06-30", freq="D")
    t = np.arange(len(dates))
    weekly = np.array([1.0, .95, .95, 1.0, 1.15, 1.35, 1.25])[dates.dayofweek]
    yearly = 1 + 0.18 * np.sin(2 * np.pi * (dates.dayofyear - 80) / 365.25)
    promo = (rng.random(len(dates)) < .08).astype(int)
    temp = 15 + 12 * np.sin(2 * np.pi * (dates.dayofyear - 110) / 365.25) + rng.normal(0, 2, len(dates))
    units = (200 + .12 * t) * weekly * yearly * (1 + .25 * promo) + rng.normal(0, 10, len(dates))
    df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "daily_units": units.round(1), "promo_flag": promo,
                       "avg_temp_c": temp.round(1), "price": np.round(9.99 + rng.normal(0, .15, len(dates)), 2)})
    raw = df.drop(rng.choice(df.index, int(len(df) * .015), replace=False)).reset_index(drop=True)
    add_missing(raw, rng, "daily_units", .01)
    raw.loc[rng.choice(raw.index, 4, replace=False), "daily_units"] *= 5

    c = raw.copy()
    c["date"] = pd.to_datetime(c["date"])
    c = c.drop_duplicates("date").set_index("date").sort_index()
    c = c.reindex(pd.date_range(c.index.min(), c.index.max(), freq="D"))
    roll = c["daily_units"].rolling(15, center=True, min_periods=5).median()
    c.loc[c["daily_units"] > 2.5 * roll, "daily_units"] = np.nan
    c["daily_units"] = c["daily_units"].interpolate().round(1)
    c["avg_temp_c"] = c["avg_temp_c"].interpolate().round(1)
    c["price"] = c["price"].ffill().bfill()
    c["promo_flag"] = c["promo_flag"].fillna(0).astype(int)
    c.index.name = "date"
    c = c.reset_index()
    c["date"] = c["date"].dt.strftime("%Y-%m-%d")
    return raw, c


# --------------------------------------------------------------------------- Agent 2 shared pieces
def step(i, sid, typ, desc, **params):
    return {"step": i, "id": sid, "type": typ, "description": desc, "params": params}


def build_agent1(cfg, raw, clean):
    return {
        "agent": "business_data_understanding", "schema_version": "1.0",
        "business_question": cfg["question"], "business_objective": cfg["objective"],
        "data_profile": make_profile(raw), "data_quality_issues": quality_issues(raw),
        "target_variable": cfg["target"], "problem_type": cfg["problem_type"],
        "relevant_features": cfg["features"], "excluded_columns": cfg["excluded"],
    }


def build_state(name, cfg, a1, a2):
    return {
        "run_id": f"fx-{name}", "scenario": name,
        "user_input": {"business_question": cfg["question"], "dataset_path": f"tests/fixtures/agent3/data/{name}_raw.csv"},
        "agent1_output": a1, "agent2_output": a2,
        "structured_dataset_path": f"tests/fixtures/agent3/data/{name}_preprocessed.csv",
        "analytics_results": None, "errors": [], "warnings": [],
    }


# --------------------------------------------------------------------------- scenario configs
def cfg_churn():
    feats = ["tenure_months", "contract", "internet_service", "monthly_charges", "total_charges",
             "support_tickets", "tech_support", "payment_method", "senior_citizen"]
    cfg = dict(question="Why are customers leaving, and which customers are most likely to churn next?",
               objective="Identify churn drivers and build a model that ranks customers by churn risk.",
               target="churn", problem_type="classification", features=feats,
               excluded=[{"column": "customer_id", "reason": "identifier, not predictive"}])
    cat = ["contract", "internet_service", "tech_support", "payment_method"]
    num = ["tenure_months", "monthly_charges", "total_charges", "support_tickets", "senior_citizen"]
    a2 = {
        "agent": "analysis_planning", "schema_version": "1.0",
        "analysis_plan": [
            step(1, "eda_overview", "eda", "Summary stats, distributions, class balance, missingness"),
            step(2, "eda_target", "eda", "Churn rate by contract, internet_service, payment_method"),
            step(3, "stat_tests", "statistical_test", "Test association of each categorical and numeric feature with churn"),
            step(4, "collinearity", "statistical_test", "Check VIF; total_charges expected to correlate with tenure*monthly"),
            step(5, "preprocess_remaining", "preprocessing", "One-hot encode categoricals, scale numerics (inside Pipeline)"),
            step(6, "train_models", "model_training", "Train baseline and candidates with stratified CV"),
            step(7, "evaluate", "evaluation", "Hold-out metrics, confusion matrix, ROC and PR curves"),
            step(8, "compare", "evaluation", "Rank models on primary metric, justify the best"),
            step(9, "viz", "visualization", "Churn by segment, correlation heatmap, importances, ROC/PR, confusion matrix"),
        ],
        "statistical_techniques": [
            {"name": "chi_square_independence", "variables": ["contract", "churn"], "hypothesis": "Contract type is associated with churn"},
            {"name": "chi_square_independence", "variables": ["internet_service", "churn"], "hypothesis": "Internet service type is associated with churn"},
            {"name": "mann_whitney_u", "variables": ["tenure_months", "churn"], "hypothesis": "Tenure differs between churned and retained"},
            {"name": "t_test_welch", "variables": ["monthly_charges", "churn"], "hypothesis": "Monthly charges differ between churned and retained"},
            {"name": "vif", "variables": num, "hypothesis": "Multicollinearity among numeric features"},
        ],
        "ml_algorithms": [{"name": "logistic_regression", "role": "baseline"},
                          {"name": "random_forest", "role": "candidate"},
                          {"name": "xgboost", "role": "candidate"}],
        "preprocessing_steps": [
            {"step": "drop_duplicates", "applied": True}, {"step": "impute_median", "applied": True},
            {"step": "winsorize", "columns": ["monthly_charges"], "applied": True},
            {"step": "one_hot_encode", "columns": cat, "applied": False},
            {"step": "standard_scale", "columns": num, "applied": False}],
        "evaluation_metrics": {"primary": "roc_auc", "secondary": ["f1", "precision", "recall", "pr_auc", "accuracy"],
                               "cv": {"strategy": "stratified_kfold", "folds": 5},
                               "split": {"strategy": "stratified", "test_size": 0.2}, "random_state": 42},
    }
    return cfg, a2


def cfg_sales():
    feats = ["region", "store_size_sqft", "quarter", "marketing_spend_k", "avg_price_index", "promo_days",
             "competitor_nearby", "stockout_rate", "foot_traffic"]
    cfg = dict(question="Why did sales drop in Q2 2024?",
               objective="Quantify what drove the Q2 2024 revenue dip and build a model to predict monthly store revenue.",
               target="revenue_k", problem_type="regression", features=feats,
               excluded=[{"column": "store_id", "reason": "identifier"},
                         {"column": "month", "reason": "date; use quarter/year"},
                         {"column": "year", "reason": "kept for slicing, not as a feature"}])
    num = ["store_size_sqft", "marketing_spend_k", "avg_price_index", "promo_days", "stockout_rate", "foot_traffic"]
    a2 = {
        "agent": "analysis_planning", "schema_version": "1.0",
        "analysis_plan": [
            step(1, "eda_overview", "eda", "Summary stats and distributions"),
            step(2, "eda_trend", "eda", "Average revenue by quarter and year; isolate Q2 2024 vs Q2 2023 and Q1 2024"),
            step(3, "stat_tests", "statistical_test", "Compare Q2-2024 vs Q2-2023 revenue; test drivers (stockout, competitor, marketing)"),
            step(4, "preprocess_remaining", "preprocessing", "One-hot region/quarter, scale numerics (inside Pipeline)"),
            step(5, "train_models", "model_training", "Train baseline and candidates with 5-fold CV"),
            step(6, "evaluate", "evaluation", "Hold-out RMSE/MAE/R2, residual diagnostics"),
            step(7, "compare", "evaluation", "Rank models, report feature importance and driver effect sizes"),
            step(8, "viz", "visualization", "Revenue by quarter, driver scatter plots, residuals, importances"),
        ],
        "statistical_techniques": [
            {"name": "t_test_welch", "variables": ["revenue_k", "q2_2024_vs_q2_2023"], "hypothesis": "Q2-2024 mean revenue is lower than Q2-2023"},
            {"name": "pearson_correlation", "variables": ["revenue_k", "stockout_rate"], "hypothesis": "Stockouts reduce revenue"},
            {"name": "t_test_welch", "variables": ["revenue_k", "competitor_nearby"], "hypothesis": "Stores with a nearby competitor earn less"},
            {"name": "anova_oneway", "variables": ["revenue_k", "region"], "hypothesis": "Revenue differs across regions"},
            {"name": "vif", "variables": num, "hypothesis": "Multicollinearity among numeric features"},
        ],
        "ml_algorithms": [{"name": "linear_regression", "role": "baseline"}, {"name": "ridge", "role": "candidate"},
                          {"name": "random_forest", "role": "candidate"}, {"name": "lightgbm", "role": "candidate"}],
        "preprocessing_steps": [
            {"step": "drop_duplicates", "applied": True}, {"step": "impute_store_median", "applied": True},
            {"step": "fix_outliers", "columns": ["revenue_k"], "applied": True},
            {"step": "one_hot_encode", "columns": ["region", "quarter"], "applied": False},
            {"step": "standard_scale", "columns": num, "applied": False}],
        "evaluation_metrics": {"primary": "rmse", "secondary": ["mae", "r2", "mape"],
                               "cv": {"strategy": "kfold", "folds": 5},
                               "split": {"strategy": "random", "test_size": 0.2}, "random_state": 42},
    }
    return cfg, a2


def cfg_segments():
    feats = ["recency_days", "frequency", "total_spend", "avg_order_value", "category_diversity",
             "discount_usage_rate", "tenure_months", "support_contacts"]
    cfg = dict(question="What distinct customer segments do we have, and how should we treat each?",
               objective="Segment customers by RFM-style behavior to enable targeted retention and marketing.",
               target=None, problem_type="clustering", features=feats,
               excluded=[{"column": "customer_id", "reason": "identifier"}])
    a2 = {
        "agent": "analysis_planning", "schema_version": "1.0",
        "analysis_plan": [
            step(1, "eda_overview", "eda", "Distributions, skewness, correlations"),
            step(2, "preprocess_remaining", "preprocessing", "log1p skewed monetary features, standard scale"),
            step(3, "choose_k", "model_training", "Evaluate k=2..8 via silhouette, Davies-Bouldin, Calinski-Harabasz, elbow"),
            step(4, "train_models", "model_training", "Fit KMeans, GaussianMixture, Agglomerative at chosen k"),
            step(5, "profile_clusters", "evaluation", "Per-cluster feature means, sizes, and distinguishing features"),
            step(6, "viz", "visualization", "Elbow/silhouette, PCA scatter, cluster profile heatmap"),
        ],
        "statistical_techniques": [
            {"name": "spearman_correlation", "variables": ["recency_days", "frequency", "total_spend"], "hypothesis": "Behavioral features are correlated"},
            {"name": "kruskal_wallis", "variables": ["total_spend", "cluster"], "hypothesis": "Spend differs across clusters"},
        ],
        "ml_algorithms": [{"name": "kmeans", "role": "baseline"}, {"name": "gaussian_mixture", "role": "candidate"},
                          {"name": "agglomerative", "role": "candidate"}],
        "preprocessing_steps": [
            {"step": "drop_duplicates", "applied": True}, {"step": "remove_invalid_recency", "applied": True},
            {"step": "impute_derived", "columns": ["avg_order_value"], "applied": True},
            {"step": "log1p", "columns": ["total_spend", "avg_order_value", "frequency"], "applied": False},
            {"step": "standard_scale", "columns": feats, "applied": False}],
        "evaluation_metrics": {"primary": "silhouette", "secondary": ["davies_bouldin", "calinski_harabasz"],
                               "k_range": [2, 8], "split": {"strategy": "none"}, "random_state": 42},
    }
    return cfg, a2


def cfg_demand():
    cfg = dict(question="What will daily demand look like over the next 90 days?",
               objective="Forecast daily unit demand and quantify trend, weekly and yearly seasonality, and promo lift.",
               target="daily_units", problem_type="time_series", features=["promo_flag", "avg_temp_c", "price"],
               excluded=[{"column": "date", "reason": "time index"}])
    a2 = {
        "agent": "analysis_planning", "schema_version": "1.0",
        "analysis_plan": [
            step(1, "eda_overview", "eda", "Series plot, missing dates check, summary stats", time_column="date"),
            step(2, "decompose", "statistical_test", "Seasonal decomposition (weekly period=7)"),
            step(3, "stationarity", "statistical_test", "ADF test; difference if needed; ACF/PACF"),
            step(4, "train_models", "model_training", "Fit seasonal naive baseline, Holt-Winters, SARIMAX with exogenous, gradient boosting on lag features"),
            step(5, "evaluate", "evaluation", "Temporal hold-out of last 90 days; rolling-origin CV"),
            step(6, "forecast", "evaluation", "Produce forecast with intervals (where supported)"),
            step(7, "viz", "visualization", "Decomposition, forecast vs actual, residuals, ACF"),
        ],
        "statistical_techniques": [
            {"name": "seasonal_decomposition", "variables": ["daily_units"], "hypothesis": "Series has weekly seasonality (period 7)"},
            {"name": "adf_stationarity", "variables": ["daily_units"], "hypothesis": "Series is non-stationary (trend)"},
            {"name": "mann_whitney_u", "variables": ["daily_units", "promo_flag"], "hypothesis": "Promo days have higher demand"},
        ],
        "ml_algorithms": [{"name": "seasonal_naive", "role": "baseline"}, {"name": "holt_winters", "role": "candidate"},
                          {"name": "sarimax", "role": "candidate"}, {"name": "gradient_boosting", "role": "candidate",
                                                                    "notes": "lag/rolling features, time-aware"}],
        "preprocessing_steps": [
            {"step": "reindex_daily", "applied": True}, {"step": "interpolate_missing", "applied": True},
            {"step": "outlier_rolling_median", "columns": ["daily_units"], "applied": True},
            {"step": "make_lag_features", "columns": ["daily_units"], "params": {"lags": [1, 7, 14, 28]}, "applied": False}],
        "evaluation_metrics": {"primary": "mape", "secondary": ["rmse", "mae", "smape"],
                               "cv": {"strategy": "time_series_split", "folds": 4},
                               "split": {"strategy": "temporal", "test_horizon_days": 90},
                               "time_column": "date", "frequency": "D", "random_state": 42},
    }
    return cfg, a2


# --------------------------------------------------------------------------- main
def main():
    rng = np.random.default_rng(SEED)
    out = {}
    out["churn"] = churn(rng)
    out["sales"] = sales(rng)
    s_raw, s_clean, truth = segments(rng)
    out["segments"] = (s_raw, s_clean)
    out["demand"] = demand(rng)
    truth.to_csv(DATA / "segments_truth.csv", index=False)
    cfgs = {"churn": cfg_churn(), "sales": cfg_sales(), "segments": cfg_segments(), "demand": cfg_demand()}

    states = {}
    for name, (raw, clean) in out.items():
        raw.to_csv(DATA / f"{name}_raw.csv", index=False)
        clean.to_csv(DATA / f"{name}_preprocessed.csv", index=False)
        cfg, a2 = cfgs[name]
        a1 = build_agent1(cfg, raw, clean)
        dump(a1, A1 / f"{name}.json")
        dump(a2, A2 / f"{name}.json")
        states[name] = build_state(name, cfg, a1, a2)
        dump(states[name], STATE / f"{name}.json")
        print(f"{name:9s} raw={raw.shape} clean={clean.shape}")

    # ---- negative / failure-injection cases
    manifest = []
    base = json.loads(json.dumps(states["churn"]))
    ch = out["churn"][1]

    def neg(case, expect, state, note):
        state["run_id"] = f"fx-neg-{case}"
        dump(state, NEG / f"{case}.json")
        manifest.append({"case": case, "file": f"tests/fixtures/agent3/negative/{case}.json", "expect": expect, "note": note})

    s = json.loads(json.dumps(base)); del s["agent1_output"]["problem_type"]
    neg("missing_problem_type", "InputContractError", s, "required field absent")
    s = json.loads(json.dumps(base)); s["agent1_output"]["target_variable"] = "nonexistent_col"
    neg("target_not_in_dataset", "InputContractError", s, "target column missing from dataset")
    s = json.loads(json.dumps(base)); s["agent2_output"]["ml_algorithms"].append({"name": "quantum_forest", "role": "candidate"})
    neg("unknown_algorithm", "skip_and_warn", s, "unknown algorithm skipped, closest registry match suggested, others still run")
    s = json.loads(json.dumps(base)); s["agent2_output"]["evaluation_metrics"]["secondary"].append("made_up_score")
    neg("unsupported_metric", "warn_and_continue", s, "unsupported metric dropped with warning")
    s = json.loads(json.dumps(base)); s["agent2_output"]["analysis_plan"].append(
        step(10, "bad_step", "magic_ai_step", "Unsupported step type"))
    neg("unsupported_plan_step", "skip_and_warn", s, "unsupported plan step must not crash the run")

    d = ch.copy(); d["churn"] = 0; d.to_csv(NEG / "single_class_target.csv", index=False)
    s = json.loads(json.dumps(base)); s["structured_dataset_path"] = "tests/fixtures/agent3/negative/single_class_target.csv"
    neg("single_class_target", "InputContractError", s, "classification target has one class")

    d = ch.copy(); d["empty_feature"] = np.nan; d.to_csv(NEG / "all_nan_feature.csv", index=False)
    s = json.loads(json.dumps(base)); s["structured_dataset_path"] = "tests/fixtures/agent3/negative/all_nan_feature.csv"
    s["agent1_output"]["relevant_features"].append("empty_feature")
    neg("all_nan_feature", "warn_and_continue", s, "all-NaN feature dropped with warning")

    d = ch.copy(); r = np.random.default_rng(1)
    flip = r.random(len(d)) < .01
    d["leaky_feature"] = np.where(flip, 1 - d["churn"], d["churn"]); d.to_csv(NEG / "leakage_feature.csv", index=False)
    s = json.loads(json.dumps(base)); s["structured_dataset_path"] = "tests/fixtures/agent3/negative/leakage_feature.csv"
    s["agent1_output"]["relevant_features"].append("leaky_feature")
    neg("leakage_feature", "warn_and_continue", s, "near-perfect predictor flagged as leakage and excluded/flagged")

    d = ch.copy(); d["row_id"] = np.arange(len(d)); d.to_csv(NEG / "id_like_feature.csv", index=False)
    s = json.loads(json.dumps(base)); s["structured_dataset_path"] = "tests/fixtures/agent3/negative/id_like_feature.csv"
    s["agent1_output"]["relevant_features"].append("row_id")
    neg("id_like_feature", "warn_and_continue", s, "ID-like column flagged and excluded")

    d = ch.sample(60, random_state=1).reset_index(drop=True); d.to_csv(NEG / "tiny_dataset.csv", index=False)
    s = json.loads(json.dumps(base)); s["structured_dataset_path"] = "tests/fixtures/agent3/negative/tiny_dataset.csv"
    neg("tiny_dataset", "warn_and_continue", s, "60 rows: reduce CV folds, warn about reliability")

    dump(manifest, NEG / "manifest.json")

    # ---- expected findings / acceptance thresholds (calibrated; see README)
    dump({
        "churn": {"planted_top_drivers": ["tenure_months", "contract", "monthly_charges", "support_tickets", "internet_service"],
                  "planted_collinearity": ["total_charges"], "min_roc_auc": 0.78,
                  "best_model_should_beat_baseline_or_tie": True},
        "sales": {"planted_top_drivers": ["store_size_sqft", "stockout_rate", "marketing_spend_k", "competitor_nearby", "promo_days"],
                  "planted_finding": "Q2-2024 revenue dip driven by stockouts, competitor openings and cut marketing",
                  "min_r2": 0.95},
        "segments": {"expected_k": 4, "acceptable_k_range": [3, 5],
                     "note": "silhouette alone favours k=2 (~0.375); agent must justify its k using multiple metrics + cluster profiles",
                     "ground_truth_file": "tests/fixtures/agent3/data/segments_truth.csv",
                     "min_silhouette_at_chosen_k": 0.20, "min_adjusted_rand_index_at_k4": 0.60},
        "demand": {"weekly_period": 7, "has_trend": True, "promo_lift_positive": True,
                   "max_mape_best_model": 0.11, "must_beat_baseline": "seasonal_naive (MAPE ~0.125 on 90-day holdout)", "test_horizon_days": 90},
    }, EXP / "expected_findings.json")

    # quick sanity print for the sales dip
    s_df = out["sales"][1]
    q = s_df.groupby(["year", "quarter"])["revenue_k"].mean().round(1)
    print("\nSales mean revenue_k by quarter:\n", q.to_string())


if __name__ == "__main__":
    main()
