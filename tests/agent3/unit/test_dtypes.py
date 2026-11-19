"""Mixed-column dtype corrections must preserve identifiers and categories."""
import pandas as pd
import pytest

from agents.agent3_analytics_ml.tools.plan_execution import preprocess


@pytest.fixture
def orders():
    return pd.DataFrame({"Order_ID": ["ORD0057", "ORD0058", "ORD0059"],
                         "CustomerID": ["0001", "0002", "0003"],
                         "Region": ["East", "West", "East"],
                         "Order_Date": ["2024-01-01", "2024-01-02", "2024-01-03"],
                         "Quantity": ["1", "2", "3"], "Profit_INR": ["12.5", "8.0", None]})


def convert(df, parameters, columns=None):
    return preprocess(df, {"operation": "correct_dtypes", "columns": columns or ["*"], "parameters": parameters})[0]


@pytest.mark.parametrize("parameters", [{}, {"strategy": "infer"}, {"dtype": "auto"}])
def test_unspecified_or_auto_dtype_preserves_mixed_data(orders, parameters):
    original = orders.copy(deep=True)
    result = convert(orders, parameters)
    for column in ["Order_ID", "CustomerID", "Region", "Order_Date"]:
        pd.testing.assert_series_equal(result[column], original[column])
    assert result.Quantity.tolist() == [1, 2, 3]
    assert result.Profit_INR.dropna().tolist() == [12.5, 8.0]
    pd.testing.assert_frame_equal(orders, original)


@pytest.mark.parametrize("key", ["dtypes", "dtype_mapping", "mapping", "column_types", "type_mapping", "conversions"])
def test_explicit_mapping_aliases_are_respected(orders, key):
    result = convert(orders, {key: {"Order_ID": "string", "Quantity": "integer",
                                  "Profit_INR": "numeric", "Order_Date": "datetime"}})
    assert result.Order_ID.tolist() == orders.Order_ID.tolist()
    assert pd.api.types.is_integer_dtype(result.Quantity)
    assert pd.api.types.is_numeric_dtype(result.Profit_INR)
    assert pd.api.types.is_datetime64_any_dtype(result.Order_Date)
    pd.testing.assert_series_equal(result.Region, orders.Region)


def test_nested_dtype_mapping_and_missing_integer_values():
    df = pd.DataFrame({"quantity": ["1", None, "3"]})
    result = convert(df, {"conversions": {"quantity": {"to": "integer"}}})
    assert str(result.quantity.dtype) == "Int64"
    assert pd.isna(result.quantity.iloc[1])


def test_padded_non_identifier_codes_are_preserved():
    df = pd.DataFrame({"postal_code": ["00123", "00456"]})
    pd.testing.assert_frame_equal(convert(df, {}), df)


def test_boolean_false_is_not_cast_to_true():
    df = pd.DataFrame({"Returned": ["false", "true", None]})
    result = convert(df, {"dtypes": {"Returned": "boolean"}})
    assert not result.Returned.iloc[0] and result.Returned.iloc[1]
    assert pd.isna(result.Returned.iloc[2])


def test_explicit_numeric_identifier_conversion_fails_without_mutating_input(orders):
    original = orders.copy(deep=True)
    with pytest.raises(ValueError, match="Identifier column 'Order_ID'"):
        convert(orders, {"dtypes": {"Quantity": "integer", "Order_ID": "float64"}})
    pd.testing.assert_frame_equal(orders, original)


def test_incompatible_numeric_conversion_is_not_silently_ignored():
    with pytest.raises(ValueError):
        convert(pd.DataFrame({"amount": ["12", "not-a-number"]}), {"dtype": "numeric"})
