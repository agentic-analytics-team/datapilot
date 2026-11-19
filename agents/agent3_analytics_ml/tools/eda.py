"""
Exploratory Data Analysis (EDA) tools.
Computes summary statistics, distributions, correlations, missingness, outliers, and class balance.
"""
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from models.agent3_models import convert_numpy_types


def generate_eda_profile(
    df: pd.DataFrame,
    features: List[str],
    target_col: Optional[str] = None,
    problem_type: str = "classification"
) -> Dict[str, Any]:
    """Compute thorough, deterministic EDA summary."""
    cols_to_profile = [c for c in features if c in df.columns]
    if target_col and target_col in df.columns and target_col not in cols_to_profile:
        cols_to_profile.append(target_col)
        
    sub_df = df[cols_to_profile]
    
    # 1. Summary stats
    summary_stats: Dict[str, Dict[str, float]] = {}
    num_cols = sub_df.select_dtypes(include=[np.number]).columns.tolist()
    
    for c in num_cols:
        s = sub_df[c].dropna()
        if len(s) > 0:
            summary_stats[c] = {
                "mean": float(s.mean()),
                "std": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
                "median": float(s.median()),
                "min": float(s.min()),
                "max": float(s.max()),
                "q25": float(s.quantile(0.25)),
                "q75": float(s.quantile(0.75)),
                "skew": float(s.skew()) if len(s) > 2 else 0.0
            }

    # 2. Distributions & IQR Outliers
    outliers: Dict[str, Dict[str, Any]] = {}
    for c in num_cols:
        s = sub_df[c].dropna()
        if len(s) >= 4:
            q25 = s.quantile(0.25)
            q75 = s.quantile(0.75)
            iqr = q75 - q25
            lower_bound = q25 - 1.5 * iqr
            upper_bound = q75 + 1.5 * iqr
            outlier_count = int(((s < lower_bound) | (s > upper_bound)).sum())
            outliers[c] = {
                "count": outlier_count,
                "pct": round(float(outlier_count / len(s) * 100), 2)
            }
            
    # 3. Missingness
    missingness = {c: float(sub_df[c].isna().mean() * 100) for c in sub_df.columns if sub_df[c].isna().any()}
    
    # 4. Correlation Matrix
    correlations: Dict[str, Dict[str, float]] = {}
    if len(num_cols) > 1:
        corr_matrix = sub_df[num_cols].corr()
        for c1 in num_cols:
            correlations[c1] = {}
            for c2 in num_cols:
                val = corr_matrix.loc[c1, c2]
                correlations[c1][c2] = float(val) if not np.isnan(val) else 0.0

    # 5. Class balance
    class_balance = None
    if problem_type == "classification" and target_col and target_col in df.columns:
        counts = df[target_col].value_counts(normalize=True).to_dict()
        class_balance = {str(k): round(float(v), 4) for k, v in counts.items()}

    # 6. Top findings synthesis
    top_findings = []
    if missingness:
        top_missing = max(missingness.items(), key=lambda x: x[1])
        top_findings.append(f"Highest missingness in '{top_missing[0]}' ({top_missing[1]:.2f}%).")
    if class_balance:
        top_findings.append(f"Class distribution: {class_balance}.")
    if correlations and target_col and target_col in correlations:
        # find top correlated feature with target
        t_corrs = {k: abs(v) for k, v in correlations[target_col].items() if k != target_col}
        if t_corrs:
            top_corr = max(t_corrs.items(), key=lambda x: x[1])
            top_findings.append(f"Strongest linear association with target: '{top_corr[0]}' (|r|={top_corr[1]:.3f}).")

    result = {
        "summary_stats": summary_stats,
        "outliers": outliers,
        "missingness": missingness,
        "correlations": correlations,
        "class_balance": class_balance,
        "top_findings": top_findings
    }
    return convert_numpy_types(result)

