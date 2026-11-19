"""Executable operations exposed to Agent 2 without changing its plan schema."""
PREPROCESSING_OPERATIONS = {
    "handle_missing_values", "remove_duplicates", "detect_outliers", "treat_outliers",
    "correct_dtypes", "parse_dates", "encode_categorical", "scale_numerical",
    "select_features", "split_train_test", "validate_no_leakage", "create_time_features",
    "bin_numerical", "log_transform", "filter_rows", "aggregate", "rename_columns",
}
ANALYSIS_OPERATIONS = {
    "descriptive_statistics", "group_aggregation", "trend_analysis", "correlation_analysis",
    "distribution_analysis", "hypothesis_test", "chi_square_test", "t_test", "anova_test", "crosstab",
    "time_series_decomposition", "seasonal_analysis", "train_classifier", "train_regressor",
    "train_clustering", "train_forecasting_model", "evaluate_model", "compare_models",
    "feature_importance", "cross_validation", "generate_visualization", "generate_pivot_table",
    "anomaly_detection", "segmentation_analysis", "pareto_analysis", "variance_analysis", "reconciliation_check",
}

PARAMETER_CONTRACT = """
Agent 3 execution contracts (keep the existing JSON schema):
- correct_dtypes: use parameters.dtypes mapping exact column names to their intended types,
  e.g. {"Order_ID":"string","Quantity":"integer","Profit_INR":"numeric","Order_Date":"datetime"}.
  A scalar dtype applies only to explicitly selected matching columns. Never cast identifiers,
  dates or categorical fields to float. If no mapping/type is supplied, conservative inference
  preserves identifiers, padded codes, dates and nonnumeric categories; existing numeric types remain intact.
- group_aggregation/segmentation_analysis: parameters.group_by is a column or list;
  parameters.agg is sum/mean/median/count/min/max/std/nunique, or parameters.aggregations maps columns to these functions.
- correlation_analysis: inputs are numeric columns; method is pearson/spearman/kendall.
- t_test/hypothesis_test/anova_test: always specify parameters.group_column and parameters.value_column,
  even when the grouping column is numeric (e.g. discount levels). Test is welch/mann_whitney_u/kruskal_wallis/anova.
  Never compare discount and profit as two samples. For explicitly separate samples use sample_columns.
- Aggregation dictionaries may include a grouping key; its aggregated value is named <column>_<function>
  to preserve both the group label and its requested statistic without duplicate columns.
- create_time_features: one date input; features maps exact new names to year/quarter/month/day/dayofweek/dayofyear/hour.
- filter_rows: column, operator (eq/ne/gt/ge/lt/le/in/between), value. No Python or query expressions.
- handle_missing_values: strategy=median_for_numeric_mode_for_categorical for mixed columns,
  median_for_numeric (or median) for numeric columns, mode_for_categorical (or most_frequent) for categorical columns.
  Numeric/categorical strategy suffixes apply only to the matching selected column types.
  Model imputation is fitted inside training folds; do not impute the target variable.
- scale_numerical: method=standard; encode_categorical: method=one_hot. Model transforms are fitted inside training folds.
- trend_analysis: time_column, granularity=daily/weekly/monthly/quarterly/yearly, agg=sum/mean/median/count/min/max.
- generate_visualization: chart_type=bar/line/scatter/histogram/box; x and y are output columns.
  For a grouped bar chart, put the group_aggregation step ID in inputs and depends_on.
- Model operations use plan.target_variable and plan.feature_columns and candidate_algorithms.
  Use canonical names logistic_regression, linear_regression, ridge, lasso, random_forest,
  gradient_boosting, kmeans, gaussian_mixture, agglomerative, seasonal_naive, holt_winters, sarimax.
  XGBoost and LightGBM require optional packages. Use baseline sklearn algorithms by default.
  Request exactly one training action matching problem_type; follow it with evaluation/comparison/importance steps if needed.
- Forecasting supports one regularly spaced series with unique timestamps and a chronological holdout.
  For future sales, train_forecasting_model parameters must include forecast_start/forecast_end
  as ISO dates, frequency=D/W/MS, aggregation=sum, and missing_period_policy=zero or reject.
  For calendar-quarter requests use frequency=D; monthly totals are calculated from daily estimates.
  The loader sums transactions into periods. Zero filling means no supplied transactions are assumed
  to mean zero sales and must be acknowledged as an assumption. Do not build artificial lags/features.
  Select an algorithm on historical holdout metrics, then refit it on all history for future dates.
  Seasonal models use period 7; future covariates are not consumed. Future forecasts are point estimates.
- Do not request arbitrary engineered expressions, cohort analysis, oversampling, or data-dependent
  outlier treatment/log transforms/binning before predictive model splitting.
- variance_analysis/reconciliation_check compare exactly two numeric columns row by row.
- A step that consumes an earlier tabular output must include that step ID in inputs and depends_on.
"""
