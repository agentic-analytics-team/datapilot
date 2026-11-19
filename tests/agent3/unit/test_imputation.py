"""Planner/executor strategy compatibility and training-fold imputation."""
import pandas as pd
import pytest

from agents.agent3_analytics_ml.tools.plan_execution import preprocess
from agents.agent3_analytics_ml.tools.modeling import create_preprocessor


def step(strategy, columns=None):
    return {"operation": "handle_missing_values", "columns": columns or ["*"],
            "parameters": {"strategy": strategy}}


@pytest.mark.parametrize("strategy,expected", [("median_for_numeric", 4.0),
                                               ("median_for_numerical", 4.0),
                                               ("mean_for_numeric", 6.0)])
def test_numeric_alias_fills_numeric_columns_only(strategy, expected):
    df = pd.DataFrame({"amount": [1.0, 4.0, 13.0, None], "region": ["East", "West", "East", None]})
    result, _ = preprocess(df.copy(), step(strategy))
    assert result.loc[3, "amount"] == expected
    assert pd.isna(result.loc[3, "region"])
    assert pd.isna(df.loc[3, "amount"])


def test_numeric_alias_succeeds_when_values_are_already_complete():
    df = pd.DataFrame({"discount": [0, 5, 10], "profit": [12.0, 8.0, 9.0]})
    result, _ = preprocess(df.copy(), step("median_for_numeric"))
    pd.testing.assert_frame_equal(result, df)


def test_categorical_alias_preserves_numeric_missing_values():
    df = pd.DataFrame({"amount": [1.0, 4.0, None], "region": ["East", "East", None]})
    result, _ = preprocess(df.copy(), step("mode_for_categorical"))
    assert result.loc[2, "region"] == "East"
    assert pd.isna(result.loc[2, "amount"])


def test_unknown_strategy_is_rejected_for_categorical_columns_too():
    with pytest.raises(NotImplementedError, match="Unsupported imputation strategy"):
        preprocess(pd.DataFrame({"region": ["East", None]}), step("invented_strategy"))


def test_numeric_alias_model_imputation_uses_training_values_only():
    train = pd.DataFrame({"amount": [1.0, 3.0, None]})
    holdout = pd.DataFrame({"amount": [1000.0, None]})
    unchanged, _ = preprocess(train.copy(), step("median_for_numeric"), modeling=True)
    pd.testing.assert_frame_equal(unchanged, train)
    transformer = create_preprocessor(["amount"], [])
    transformer.fit(unchanged)
    imputer = transformer.named_transformers_["num"].named_steps["imputer"]
    assert imputer.statistics_[0] == 2.0
    assert imputer.transform(holdout)[1, 0] == 2.0
