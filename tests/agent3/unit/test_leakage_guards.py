"""
Unit tests for leakage guards and feature screening.
Rule 1: Drop all-NaN features.
Rule 2: ID-like column guard (ratio >= 0.98, int/str only, never float).
Rule 3: Target leakage (|r| >= 0.995 for regression; single feature AUC >= 0.95 for classification).
"""
import pandas as pd
import numpy as np
from agents.agent3_analytics_ml.tools.leakage import screen_features


def test_screen_all_nan():
    df = pd.DataFrame({
        "feat1": [1.0, 2.0, 3.0],
        "nan_feat": [np.nan, np.nan, np.nan]
    })
    feats, warns = screen_features(df, ["feat1", "nan_feat"])
    assert "nan_feat" not in feats
    assert "feat1" in feats
    assert any("all-NaN" in w for w in warns)


def test_screen_id_like():
    n = 100
    df = pd.DataFrame({
        "id_str": [f"ID_{i}" for i in range(n)],
        "id_int": list(range(n)),
        "float_unique": np.linspace(0, 1, n), # Must NOT be flagged
        "regular_feat": [1, 2] * (n // 2)
    })
    feats, warns = screen_features(df, ["id_str", "id_int", "float_unique", "regular_feat"])
    assert "id_str" not in feats
    assert "id_int" not in feats
    assert "float_unique" in feats # Protected float
    assert "regular_feat" in feats


def test_screen_leakage_regression():
    np.random.seed(42)
    n = 100
    y = np.linspace(10, 200, n)
    # Legit feature with r ~ 0.97 (similar to store_size_sqft in sales)
    legit = y * 0.97 + np.random.normal(0, 15, n)
    corr_legit = np.corrcoef(legit, y)[0, 1]
    assert corr_legit < 0.995
    
    # Leaky feature with |r| >= 0.995
    leak = y * 1.0 + np.random.normal(0, 0.01, n)
    corr_leak = np.corrcoef(leak, y)[0, 1]
    assert corr_leak >= 0.995

    df = pd.DataFrame({
        "target": y,
        "legit_store_size": legit,
        "leak_feat": leak
    })
    feats, warns = screen_features(df, ["legit_store_size", "leak_feat"], target_col="target", problem_type="regression")
    assert "legit_store_size" in feats
    assert "leak_feat" not in feats
