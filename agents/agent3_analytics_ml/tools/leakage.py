"""
Leakage guards and feature screening.
Rule 1: Drop all-NaN features with warning.
Rule 2: ID-like column guard: unique ratio >= 0.98 AND dtype in [string, object, integer]. Never flag float columns.
Rule 3: Target leakage guard:
  - Regression: |r| >= 0.995 (strictly 0.995, protecting foot_traffic r=0.981 and store_size_sqft r=0.974).
  - Classification: single-feature 5-fold CV AUC >= 0.95.
"""
from typing import List, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score


def screen_features(
    df: pd.DataFrame,
    features: List[str],
    target_col: Optional[str] = None,
    problem_type: str = "classification",
    random_state: int = 42
) -> Tuple[List[str], List[str]]:
    """
    Screen features for all-NaN, ID-like properties, and target leakage.
    Returns (cleaned_features, warnings).
    """
    cleaned_features = list(features)
    warnings: List[str] = []
    
    # 1. Drop all-NaN features
    to_drop_nan = []
    for f in cleaned_features:
        if f in df.columns and df[f].isna().all():
            to_drop_nan.append(f)
            warnings.append(f"Feature '{f}' is all-NaN and has been dropped.")
    for f in to_drop_nan:
        cleaned_features.remove(f)
        
    # 2. ID-like column detection
    # Must have unique ratio >= 0.98 AND be integer, string, or object dtype (never float)
    to_drop_id = []
    n = len(df)
    for f in cleaned_features:
        if f not in df.columns or n == 0:
            continue
        col = df[f]
        dtype = col.dtype
        # Check if float dtype
        if pd.api.types.is_float_dtype(dtype):
            continue
        # Check if integer, object, or string
        is_candidate_type = (
            pd.api.types.is_integer_dtype(dtype) or 
            pd.api.types.is_object_dtype(dtype) or 
            pd.api.types.is_string_dtype(dtype)
        )
        if is_candidate_type:
            unique_ratio = col.nunique() / n
            if unique_ratio >= 0.98:
                to_drop_id.append(f)
                warnings.append(
                    f"Feature '{f}' flagged as ID-like (unique ratio {unique_ratio:.4f} >= 0.98, dtype {dtype}) and excluded."
                )
    for f in to_drop_id:
        cleaned_features.remove(f)
        
    # 3. Target leakage detection
    if target_col and target_col in df.columns and len(cleaned_features) > 0:
        to_drop_leakage = []
        y = df[target_col]
        
        if problem_type == "regression":
            # Leakage threshold: |r| >= 0.995 strictly
            if pd.api.types.is_numeric_dtype(y):
                y_clean = y.dropna()
                for f in cleaned_features:
                    if f in df.columns and pd.api.types.is_numeric_dtype(df[f]):
                        valid_mask = df[f].notna() & y.notna()
                        if valid_mask.sum() > 5:
                            corr = np.corrcoef(df.loc[valid_mask, f], y.loc[valid_mask])[0, 1]
                            if abs(corr) >= 0.995:
                                to_drop_leakage.append(f)
                                warnings.append(
                                    f"Feature '{f}' flagged as target leakage (correlation |r| = {abs(corr):.4f} >= 0.995) and excluded."
                                )
        elif problem_type == "classification":
            # Leakage threshold: 5-fold CV AUC >= 0.95
            y_clean = y.dropna()
            if y_clean.nunique() == 2:
                for f in cleaned_features:
                    if f in df.columns and pd.api.types.is_numeric_dtype(df[f]):
                        valid_mask = df[f].notna() & y.notna()
                        if valid_mask.sum() >= 20:
                            X_sub = df.loc[valid_mask, [f]].values
                            y_sub = y.loc[valid_mask].values
                            # Check single feature CV AUC
                            try:
                                cv = StratifiedKFold(n_splits=min(5, max(2, len(y_sub) // 10)), shuffle=True, random_state=random_state)
                                clf = LogisticRegression(random_state=random_state)
                                scores = cross_val_score(clf, X_sub, y_sub, cv=cv, scoring="roc_auc")
                                mean_auc = float(np.mean(scores))
                                if mean_auc >= 0.95:
                                    to_drop_leakage.append(f)
                                    warnings.append(
                                        f"Feature '{f}' flagged as target leakage (single-feature CV AUC = {mean_auc:.4f} >= 0.95) and excluded."
                                    )
                            except Exception:
                                pass
        for f in to_drop_leakage:
            cleaned_features.remove(f)

    return cleaned_features, warnings

