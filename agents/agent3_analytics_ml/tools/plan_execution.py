"""Execute DataPilot's allowlisted plan operations without generated Python code.

Unimplemented operations/parameterizations fail explicitly. A failed dependency
blocks its consumers; successful independent analyses remain available in the UI.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.seasonal import seasonal_decompose

from models.agent3_models import convert_numpy_types

MODEL_ACTIONS = {
    "train_classifier", "train_regressor", "train_clustering", "train_forecasting_model",
    "evaluate_model", "compare_models", "feature_importance", "cross_validation",
}
GROUP_PARAMETER_KEYS = ("group_by", "groupby", "group_column", "grouping_column",
                        "grouping_variable", "group_col", "factor_column", "independent_variable")
VALUE_PARAMETER_KEYS = ("value_columns", "value_column", "values", "numeric_column",
                        "value_col", "dependent_variable", "dependent_column",
                        "value_variable", "target_column")


def table(df):
    if isinstance(df, pd.Series):
        df = df.to_frame()
    return {"columns": [str(c) for c in df.columns],
            "records": convert_numpy_types(df.head(1000).to_dict(orient="records")),
            "total_rows": len(df), "truncated": len(df) > 1000}


def _columns(columns, df):
    cols = list(df.columns) if not columns or columns == ["*"] else columns
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Columns do not exist at this step: {missing}")
    return cols


def _list(value):
    return [value] if isinstance(value, str) else list(value or [])


def parameter_columns(parameters, keys):
    return next((_list(parameters[key]) for key in keys if parameters.get(key) is not None), [])


def _aggregate(df, cols, p):
    groups = parameter_columns(p, GROUP_PARAMETER_KEYS)
    if not groups:
        groups = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
    if not groups:
        raise ValueError("Specify group_by for aggregation.")
    _columns(groups, df)
    spec = p.get("aggregations", p.get("aggregation", p.get("agg", "sum")))
    if isinstance(spec, dict):
        _columns(list(spec), df)
        result = df.groupby(groups, dropna=False).agg(spec)
    else:
        if spec not in {"sum", "mean", "median", "count", "size", "min", "max", "std", "nunique"}:
            raise ValueError(f"Unsupported aggregation: {spec}")
        values = parameter_columns(p, VALUE_PARAMETER_KEYS)
        values = values or [c for c in cols if c not in groups and pd.api.types.is_numeric_dtype(df[c])]
        _columns(values, df)
        result = df.groupby(groups, dropna=False).size().to_frame("count") if spec == "size" else df.groupby(groups, dropna=False)[values].agg(spec)
    # Keep group keys once, and retain explicitly requested aggregates of a key
    # under a descriptive name instead of colliding during reset_index().
    labels, used = [], set(groups)
    for column in result.columns:
        label = "_".join(map(str, column)) if isinstance(column, tuple) else str(column)
        if label in used:
            function = spec.get(column, "aggregate") if isinstance(spec, dict) else spec
            label = f"{label}_{function if isinstance(function, str) else 'aggregate'}"
        base, suffix = label, 2
        while label in used:
            label = f"{base}_{suffix}"
            suffix += 1
        labels.append(label)
        used.add(label)
    result.columns = labels
    result = result.reset_index()
    if p.get("sort_by"):
        if p["sort_by"] not in result:
            raise ValueError("The requested sort column is absent from the grouped result.")
        result = result.sort_values(p["sort_by"],ascending=bool(p.get("ascending",False)),kind="stable").reset_index(drop=True)
    return result


def preprocess(df, step, *, modeling=False):
    op, p = step["operation"], step.get("parameters") or {}
    cols = _columns(step.get("columns"), df)
    before = len(df)
    if op == "remove_duplicates":
        df = df.drop_duplicates(subset=cols, keep=p.get("keep", "first"))
    elif op == "parse_dates":
        fmt = p.get("format")
        for c in cols:
            df[c] = pd.to_datetime(df[c], format=None if fmt in {None, "auto"} else fmt, errors="raise")
    elif op == "correct_dtypes":
        from .dtypes import correct_dtypes
        df = correct_dtypes(df, cols, p)
    elif op == "handle_missing_values":
        from core.plan_contracts import imputation_strategy
        try:
            requested_strategy = imputation_strategy(p.get("strategy", "median_for_numeric_mode_for_categorical"))
        except ValueError as exc:
            raise NotImplementedError(str(exc)) from exc
        aliases = {
            "median_for_numeric": ("median", "numeric"),
            "median_for_numerical": ("median", "numeric"),
            "mean_for_numeric": ("mean", "numeric"),
            "mean_for_numerical": ("mean", "numeric"),
            "mode_for_categorical": ("mode", "categorical"),
            "most_frequent_for_categorical": ("most_frequent", "categorical"),
        }
        strategy, scope = aliases.get(requested_strategy, (requested_strategy, "all"))
        allowed = {"median_for_numeric_mode_for_categorical", "median", "mean", "mode",
                   "most_frequent", "constant", "fill", "drop", "drop_rows"}
        if strategy not in allowed:
            raise NotImplementedError(f"Unsupported imputation strategy: {requested_strategy}")
        if scope == "numeric":
            cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
        elif scope == "categorical":
            cols = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])
                    and not pd.api.types.is_datetime64_any_dtype(df[c])]
        if not cols:
            raise ValueError(f"Imputation strategy '{requested_strategy}' has no matching {scope} columns.")
        if modeling:
            if strategy not in {"median_for_numeric_mode_for_categorical", "median", "mode", "most_frequent"}:
                raise NotImplementedError("Model pipelines currently support median numeric/mode categorical imputation only.")
            return df, {"detail": "Imputation fitted inside each training fold; holdout is excluded."}
        if strategy in {"drop", "drop_rows"}:
            df = df.dropna(subset=cols)
        else:
            for c in cols:
                if strategy in {"constant", "fill"}:
                    fill = p["fill_value"] if "fill_value" in p else p["value"]
                elif strategy in {"mean", "median"}:
                    fill = getattr(df[c], strategy)()
                elif strategy in {"mode", "most_frequent"} or not pd.api.types.is_numeric_dtype(df[c]):
                    fill = df[c].mode().iloc[0] if not df[c].mode().empty else "Unknown"
                elif strategy == "median_for_numeric_mode_for_categorical":
                    fill = df[c].median()
                df[c] = df[c].fillna(fill)
                if df[c].isna().any():
                    raise ValueError(f"Cannot impute '{c}' using '{requested_strategy}': no usable fill value; specify a constant or remove the column.")
    elif op in {"scale_numerical", "encode_categorical"}:
        method = p.get("method", p.get("strategy", "standard" if op == "scale_numerical" else "one_hot"))
        if modeling:
            if method not in {"standard", "standard_scaler", "one_hot", "onehot"}:
                raise NotImplementedError(f"Model pipeline does not support {op} with {method}.")
            return df, {"detail": "Scaling/encoding fitted inside each training fold."}
        if op == "encode_categorical" and method in {"one_hot", "onehot"}:
            df = pd.get_dummies(df, columns=cols, dtype=int)
        elif op == "scale_numerical" and method in {"standard", "standard_scaler"}:
            df[cols] = (df[cols] - df[cols].mean()) / df[cols].std(ddof=0).replace(0, 1)
        else:
            raise NotImplementedError(f"Unsupported {op} method: {method}")
    elif op == "create_time_features":
        features = p.get("features", {})
        if not isinstance(features, dict):
            if p.get("new_column"):
                features = {p["new_column"]: p.get("component", p.get("feature", "month"))}
            else:
                raise ValueError("features must map output column names to datetime components.")
        if not features and p.get("new_column"):
            features = {p["new_column"]: p.get("component", "month")}
        if not features:
            raise ValueError("Specify features or new_column for create_time_features.")
        dates = pd.to_datetime(df[cols[0]], errors="raise")
        for name, component in features.items():
            if component not in {"year", "quarter", "month", "day", "dayofweek", "dayofyear", "hour"}:
                raise NotImplementedError(f"Unsupported datetime component: {component}")
            df[name] = getattr(dates.dt, component)
    elif op == "bin_numerical":
        if modeling:
            raise NotImplementedError("Predictive binning needs a training-only fitted transformer.")
        df[p["new_column"]] = pd.cut(df[cols[0]], bins=p.get("bins", 4), labels=p.get("labels"))
    elif op == "log_transform":
        for c in cols:
            if (df[c].dropna() < 0).any():
                raise ValueError("log1p transform requires non-negative values.")
            df[p.get("new_column", c)] = np.log1p(df[c])
    elif op == "filter_rows":
        filters = p.get("filters", [p])
        if isinstance(filters, dict):
            filters = [filters]
        for item in filters:
            c = item.get("column", cols[0])
            _columns([c], df)
            operator = item.get("operator", item.get("op", "eq"))
            value = item.get("value")
            ops = {"eq": "eq", "==": "eq", "ne": "ne", "!=": "ne", "gt": "gt", ">": "gt",
                   "ge": "ge", ">=": "ge", "lt": "lt", "<": "lt", "le": "le", "<=": "le"}
            if operator in ops:
                mask = getattr(df[c], ops[operator])(value)
            elif operator == "in":
                mask = df[c].isin(value)
            elif operator == "between":
                mask = df[c].between(*value)
            else:
                raise NotImplementedError(f"Unsupported filter operator: {operator}")
            df = df.loc[mask].copy()
    elif op == "aggregate":
        df = _aggregate(df, cols, p)
    elif op == "rename_columns":
        mapping = p.get("mapping", p.get("rename_map"))
        if not mapping:
            raise ValueError("rename_columns requires parameters.mapping.")
        _columns(list(mapping), df)
        df = df.rename(columns=mapping)
    elif op in {"detect_outliers", "treat_outliers"}:
        if modeling and op == "treat_outliers":
            raise NotImplementedError("Data-dependent outlier treatment needs a fitted training-only transformer.")
        details = {}
        for c in cols:
            q1, q3 = df[c].quantile([0.25, 0.75])
            low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            details[c] = int((~df[c].between(low, high) & df[c].notna()).sum())
            if op == "treat_outliers":
                if p.get("method", "clip") not in {"clip", "cap", "winsorize"}:
                    raise NotImplementedError("Outlier treatment supports IQR clipping only.")
                df[c] = df[c].clip(low, high)
        return df, {"outlier_counts": details}
    elif op in {"split_train_test", "validate_no_leakage", "select_features"}:
        if not modeling:
            raise ValueError(f"{op} requires a modeling plan.")
        return df, {"detail": "Applied during model preparation using plan feature_columns and split settings."}
    else:
        raise NotImplementedError(f"Preprocessing operation '{op}' is not implemented; revise the plan.")
    if df.empty:
        raise ValueError(f"{op} produced an empty dataset.")
    return df, {"rows_before": before, "rows_after": len(df), "columns_after": list(df.columns)}


def _statistical(df, action, cols, p):
    name = str(p.get("test", p.get("test_name", p.get("method", "welch")))).lower().replace(" ", "_")
    alpha = float(p.get("alpha", p.get("significance_level", 0.05)))
    if not 0 < alpha < 1:
        raise ValueError("Significance level must be between zero and one.")
    if action == "chi_square_test" or name in {"chi_square", "chi-square", "chi_square_independence"}:
        contingency = pd.crosstab(df[cols[0]], df[cols[1]])
        statistic, pval, dof, expected = stats.chi2_contingency(contingency)
        checked = {"degrees_of_freedom": int(dof), "minimum_expected_frequency": float(expected.min())}
    else:
        group_columns = parameter_columns(p, GROUP_PARAMETER_KEYS)
        numeric = parameter_columns(p, VALUE_PARAMETER_KEYS)
        sample_columns = _list(p.get("sample_columns"))
        if not group_columns and not sample_columns:
            categorical = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
            if len(categorical) == 1:
                group_columns = categorical
        checked = {"normality": "not verified", "independence": "must be justified by the sampling design"}
        if group_columns:
            if len(group_columns) != 1:
                raise ValueError("Specify exactly one group_column for this statistical test.")
            group = _columns(group_columns, df)[0]
            numeric = numeric or [c for c in cols if c != group and pd.api.types.is_numeric_dtype(df[c])]
            if len(numeric) != 1 or numeric[0] == group:
                raise ValueError("Specify exactly one numeric value_column distinct from group_column.")
            value = _columns(numeric, df)[0]
            if not pd.api.types.is_numeric_dtype(df[value]):
                raise ValueError(f"Statistical value column '{value}' must be numeric.")
            paired = df[[group, value]].dropna()
            groups = [s.to_numpy() for _, s in paired.groupby(group, observed=True)[value]]
            checked.update(group_column=group, value_column=value)
            if p.get("group_source_step"):
                checked["group_source_step"] = p["group_source_step"]
        elif sample_columns:
            _columns(sample_columns, df)
            if any(not pd.api.types.is_numeric_dtype(df[c]) for c in sample_columns):
                raise ValueError("Explicit sample_columns must be numeric.")
            groups = [df[c].dropna().to_numpy() for c in sample_columns]
            checked["sample_columns"] = sample_columns
        else:
            raise ValueError("Numeric inputs are ambiguous: specify group_column and value_column for a grouped test, or sample_columns for independent samples. Different quantities must not be compared as sample groups.")
        if len(groups) < 2 or any(len(g) < 2 for g in groups):
            raise ValueError("The test requires at least two groups with two observations each.")
        if action == "anova_test" or name in {"anova", "anova_oneway", "one_way_anova"}:
            statistic, pval = stats.f_oneway(*groups)
        elif name in {"kruskal", "kruskal_wallis"}:
            statistic, pval = stats.kruskal(*groups)
        elif len(groups) != 2:
            raise ValueError("This test requires exactly two groups.")
        elif name in {"mann_whitney", "mann_whitney_u", "mann-whitney"}:
            statistic, pval = stats.mannwhitneyu(*groups, alternative="two-sided")
        elif name in {"welch", "t_test", "t-test", "welch_t_test", "t_test_welch", "ttest_ind", "independent_t_test"}:
            statistic, pval = stats.ttest_ind(*groups, equal_var=False)
        else:
            raise NotImplementedError(f"Statistical test '{name}' is not supported.")
        checked["group_sizes"] = [len(g) for g in groups]
    if not np.isfinite(statistic) or not np.isfinite(pval):
        raise ValueError("The test returned undefined statistics; check constant or insufficient data.")
    return {"test": action if action != "hypothesis_test" else name,
            "hypothesis": p.get("hypothesis", "No difference or association."),
            "statistic": float(statistic), "p_value": float(pval),
            "conclusion": f"{'Reject' if pval < alpha else 'Do not reject'} the null hypothesis at alpha={alpha}.",
            "assumptions_checked": checked}


def analyze(df, step):
    action, p = step["action"], step.get("parameters") or {}
    cols = _columns(step.get("inputs"), df)
    selected = df[cols]
    if action == "descriptive_statistics":
        if p.get("statistics"):
            requested = p["statistics"]
            allowed = {"mean", "median", "sum", "count", "min", "max", "std", "var"}
            if not isinstance(requested, list) or any(s not in allowed for s in requested):
                raise ValueError("Unsupported descriptive statistic.")
            return table(selected.select_dtypes(include="number").agg(requested).rename_axis("statistic").reset_index())
        return table(selected.describe(include="all").rename_axis("statistic").reset_index())
    if action in {"group_aggregation", "segmentation_analysis"}:
        return table(_aggregate(df, cols, p))
    if action in {"crosstab", "generate_pivot_table"}:
        if action == "crosstab":
            result = pd.crosstab(df[cols[0]], df[cols[1]]).reset_index()
        else:
            result = pd.pivot_table(df, index=p.get("index", cols[0]), columns=p.get("columns"),
                                    values=p.get("values", cols[-1]), aggfunc=p.get("aggfunc", "sum")).reset_index()
        result.columns = [str(c) for c in result.columns]
        return table(result)
    if action == "correlation_analysis":
        method = p.get("method", "pearson").lower()
        if method not in {"pearson", "spearman", "kendall"}:
            raise NotImplementedError(f"Unsupported correlation method: {method}")
        numeric = selected.select_dtypes(include="number")
        if numeric.shape[1] < 2:
            raise ValueError("Correlation requires at least two numeric columns.")
        pairs = []
        fn = {"pearson": stats.pearsonr, "spearman": stats.spearmanr, "kendall": stats.kendalltau}[method]
        for a, b in itertools.combinations(numeric.columns, 2):
            valid = numeric[[a, b]].dropna()
            if len(valid) < 3 or valid[a].nunique() < 2 or valid[b].nunique() < 2:
                raise ValueError(f"Correlation of {a}/{b} requires three paired observations and nonconstant values.")
            stat, pval = fn(valid[a], valid[b])
            pairs.append({"column_1": a, "column_2": b, "coefficient": float(stat), "p_value": float(pval), "n": len(valid)})
        return {"method": method, "matrix": convert_numpy_types(numeric.corr(method=method).to_dict()),
                "pairs": pairs, "limitation": "Association does not establish causation."}
    if action in {"hypothesis_test", "chi_square_test", "anova_test", "t_test"}:
        return _statistical(df, action, cols, p)
    if action == "distribution_analysis":
        return {c: table(df[c].value_counts(dropna=False).rename_axis(c).reset_index(name="count")) for c in cols}
    if action == "trend_analysis":
        time_col = p.get("time_column", p.get("date_column", cols[0]))
        values = [c for c in cols if c != time_col and pd.api.types.is_numeric_dtype(df[c])]
        frequency = p.get("frequency", p.get("granularity", "monthly"))
        frequency = {"daily": "D", "weekly": "W", "monthly": "MS", "quarterly": "QS", "yearly": "YS"}.get(frequency, frequency)
        work = df[[time_col, *values]].copy()
        work[time_col] = pd.to_datetime(work[time_col], errors="raise")
        agg = p.get("agg", "sum")
        if agg not in {"sum", "mean", "median", "count", "min", "max"}:
            raise ValueError(f"Unsupported trend aggregation: {agg}")
        return table(work.set_index(time_col)[values].resample(frequency).agg(agg).reset_index())
    if action in {"time_series_decomposition", "seasonal_analysis"}:
        value = p.get("value_column", cols[-1])
        series = df[value].dropna()
        period = int(p.get("period", 7))
        if len(series) < 2 * period:
            raise ValueError("Decomposition requires at least two full seasonal periods.")
        result = seasonal_decompose(series, period=period, model=p.get("model", "additive"))
        return table(pd.DataFrame({"observed": series, "trend": result.trend, "seasonal": result.seasonal,
                                   "residual": result.resid}).reset_index(drop=True))
    if action == "pareto_analysis":
        result = _aggregate(df, cols, p)
        value = p.get("value_column", result.columns[-1])
        result = result.sort_values(value, ascending=False)
        total = result[value].sum()
        result["cumulative_share"] = result[value].cumsum() / total if total else np.nan
        return table(result)
    if action in {"variance_analysis", "reconciliation_check"}:
        if len(cols) != 2:
            raise ValueError("Specify exactly two columns to compare.")
        result = selected.copy()
        result["difference"] = result[cols[0]] - result[cols[1]]
        return table(result)
    if action == "anomaly_detection":
        numeric = selected.select_dtypes(include="number")
        z = (numeric - numeric.mean()) / numeric.std(ddof=0).replace(0, 1)
        return table(df.loc[(z.abs() > float(p.get("threshold", 3))).any(axis=1), cols])
    if action == "generate_visualization":
        from pathlib import Path
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        kind = p.get("chart_type", p.get("kind", p.get("type", "bar"))).lower()
        x, y = p.get("x", cols[0]), p.get("y", cols[-1])
        path = Path(p["_artifact_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(9, 5))
        try:
            if kind in {"scatter", "scatter_plot"}:
                ax.scatter(df[x], df[y])
            elif kind in {"line", "line_chart"}:
                ordered = df.sort_values(x)
                ax.plot(ordered[x], ordered[y])
            elif kind in {"bar", "bar_chart"}:
                # A plotted row must identify one category; aggregate explicitly upstream.
                if df[x].duplicated().any():
                    raise ValueError("Bar charts require one row per category. Reference a group_aggregation step.")
                ax.bar(df[x].astype(str), df[y])
                ax.tick_params(axis="x", rotation=45)
            elif kind in {"hist", "histogram"}:
                ax.hist(df[x].dropna(), bins=int(p.get("bins", 20)))
            elif kind in {"box", "boxplot"}:
                numeric = selected.select_dtypes(include="number")
                ax.boxplot([numeric[c].dropna() for c in numeric], tick_labels=list(numeric))
            else:
                raise NotImplementedError(f"Unsupported chart type: {kind}")
            ax.set_title(p.get("title", step.get("name", "Analysis chart")))
            fig.tight_layout()
            fig.savefig(path, dpi=140)
        finally:
            plt.close(fig)
        return {"visualization": {"id": step["step_id"], "title": p.get("title", step.get("name", "Chart")),
                                  "path": str(path), "description": f"{kind.title()} chart of planned inputs.", "kind": kind}}
    raise NotImplementedError(f"Analysis action '{action}' is not implemented; revise the plan.")
