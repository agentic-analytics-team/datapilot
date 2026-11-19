"""Regression checks for grouping-key collisions and grouped-test roles."""
import pandas as pd
import pytest
from scipy import stats

from agents.agent3_analytics_ml.tools.plan_execution import analyze


@pytest.fixture
def discounts():
    return pd.DataFrame({"Discount_Percent": [0, 0, 0, 5, 5, 5, 10, 10, 10],
                         "Profit_INR": [100.0, 110.0, 90.0, 70.0, 80.0, 60.0, 30.0, 40.0, 20.0]})


def execute(df, action, parameters):
    return analyze(df, {"step_id": "A1", "action": action,
                        "inputs": ["Discount_Percent", "Profit_INR"], "parameters": parameters})


@pytest.mark.parametrize("parameters", [
    {"group_by": "Discount_Percent", "aggregations": {"Discount_Percent": "mean", "Profit_INR": "mean"}},
    {"group_by": "Discount_Percent", "values": ["Discount_Percent", "Profit_INR"], "agg": "mean"},
    {"group_by": "Discount_Percent", "aggregation": {"Discount_Percent": ["mean"], "Profit_INR": ["mean"]}},
])
def test_aggregation_preserves_group_labels_and_requested_group_statistics(discounts, parameters):
    result = execute(discounts, "group_aggregation", parameters)
    columns = result["columns"]
    assert len(columns) == len(set(columns))
    assert "Discount_Percent" in columns and "Discount_Percent_mean" in columns
    profit = "Profit_INR_mean" if "Profit_INR_mean" in columns else "Profit_INR"
    assert {r["Discount_Percent"]: r[profit] for r in result["records"]} == {0: 100.0, 5: 70.0, 10: 30.0}
    assert all(r["Discount_Percent_mean"] == r["Discount_Percent"] for r in result["records"])


def test_group_named_count_does_not_collide_with_size_output():
    df = pd.DataFrame({"count": [1, 1, 2], "value": [10, 20, 30]})
    result = analyze(df, {"action": "group_aggregation", "inputs": ["count", "value"],
                          "parameters": {"group_by": "count", "agg": "size"}})
    assert result["records"] == [{"count": 1, "count_size": 2}, {"count": 2, "count_size": 1}]


@pytest.mark.parametrize("group_key,value_key", [
    ("group_column", "value_column"), ("group_by", "numeric_column"),
    ("grouping_column", "dependent_variable"), ("grouping_variable", "value_variable"),
])
@pytest.mark.parametrize("action,method,function", [("anova_test", "anova", stats.f_oneway),
                                                    ("hypothesis_test", "kruskal_wallis", stats.kruskal)])
def test_numeric_grouping_column_is_not_used_as_the_outcome(discounts, group_key, value_key, action, method, function):
    result = execute(discounts, action, {group_key: "Discount_Percent", value_key: "Profit_INR", "test": method})
    groups = [s.to_numpy() for _, s in discounts.groupby("Discount_Percent")["Profit_INR"]]
    expected = function(*groups)
    assert result["statistic"] == pytest.approx(expected.statistic)
    assert result["p_value"] == pytest.approx(expected.pvalue)
    assert result["assumptions_checked"]["group_sizes"] == [3, 3, 3]
    assert result["assumptions_checked"]["value_column"] == "Profit_INR"


def test_numeric_test_with_missing_group_roles_fails_instead_of_comparing_units(discounts):
    with pytest.raises(ValueError, match="Numeric inputs are ambiguous"):
        execute(discounts, "anova_test", {})


def test_explicit_sample_columns_still_support_independent_samples(discounts):
    result = execute(discounts, "anova_test", {"sample_columns": ["Discount_Percent", "Profit_INR"]})
    expected = stats.f_oneway(discounts.Discount_Percent, discounts.Profit_INR)
    assert result["statistic"] == pytest.approx(expected.statistic)
    assert result["assumptions_checked"]["sample_columns"] == ["Discount_Percent", "Profit_INR"]
