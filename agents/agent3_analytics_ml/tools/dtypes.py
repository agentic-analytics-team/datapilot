"""Apply declared column types or conservatively infer numeric text columns."""
from __future__ import annotations

import re

import pandas as pd

MAPPING_KEYS = ("dtypes", "dtype_mapping", "mapping", "column_types", "type_mapping",
                "column_dtypes", "types", "conversions", "target_types")


def _identifier(column):
    # Match names such as Order_ID, customerId and UUID without matching 'paid'.
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(column)).lower()
    return bool(re.search(r"(?:^|_)(?:id|identifier|uuid)(?:$|_)", name))


def _infer(series, column):
    if _identifier(column) or pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return series
    if isinstance(series.dtype, pd.CategoricalDtype):
        return series
    observed = series.dropna()
    if observed.empty:
        return series
    text = observed.astype(str).str.strip()
    # Leading zeros are meaningful in codes; do not turn them into quantities.
    if text.str.fullmatch(r"[+-]?0\d+").any():
        return series
    try:
        return pd.to_numeric(series, errors="raise")
    except (ValueError, TypeError):
        return series


def correct_dtypes(df, columns, parameters):
    """Return a copy; conversion failures never partially change the input frame."""
    mapping = next((parameters[k] for k in MAPPING_KEYS if parameters.get(k) is not None), None)
    dtype = parameters.get("dtype", parameters.get("target_dtype", parameters.get("target_type")))
    if mapping is None and isinstance(dtype, dict):
        mapping, dtype = dtype, None
    if mapping is not None and not isinstance(mapping, dict):
        raise ValueError("correct_dtypes requires a column-to-type mapping dictionary.")
    if mapping is None:
        mapping = {c: dtype or "infer" for c in columns}
    missing = [c for c in mapping if c not in df.columns]
    if missing:
        raise ValueError(f"Dtype mapping references missing columns: {missing}")
    outside = [c for c in mapping if c not in columns]
    if outside:
        raise ValueError(f"Dtype mapping contains columns not declared by this step: {outside}")
    result = df.copy(deep=True)
    for column, spec in mapping.items():
        options = spec if isinstance(spec, dict) else {"dtype": spec}
        requested = options.get("dtype", options.get("type", options.get("to", options.get("target_dtype"))))
        if not isinstance(requested, str) or not requested.strip():
            raise ValueError(f"Specify a dtype for column '{column}'.")
        normalized = requested.strip().lower()
        errors = options.get("errors", parameters.get("errors", "raise"))
        if errors not in {"raise", "coerce"}:
            raise ValueError("Dtype conversion errors must be 'raise' or 'coerce'.")
        numeric = normalized in {"numeric", "number", "numerical", "float", "float32", "float64",
                                  "int", "integer", "int32", "int64", "uint32", "uint64"}
        series = result[column]
        if normalized in {"auto", "infer", "infer_numeric", "infer_types"}:
            result[column] = _infer(series, column)
        elif numeric:
            if _identifier(column) and not pd.api.types.is_numeric_dtype(series):
                raise ValueError(f"Identifier column '{column}' must retain its text values; use dtype='string' or exclude it from numeric conversion.")
            converted = pd.to_numeric(series, errors=errors)
            if normalized not in {"numeric", "number", "numerical"}:
                target = {"float": "float64", "int": "int64", "integer": "int64"}.get(normalized, normalized)
                if target.startswith("int") and converted.isna().any():
                    target = "Int" + target[3:]
                elif target.startswith("uint") and converted.isna().any():
                    target = "UInt" + target[4:]
                converted = converted.astype(target)
            result[column] = converted
        elif normalized in {"date", "datetime", "datetime64", "datetime64[ns]"}:
            fmt = options.get("format", parameters.get("format"))
            result[column] = pd.to_datetime(series, errors=errors, format=None if fmt == "auto" else fmt)
        elif normalized in {"categorical", "category"}:
            result[column] = series.astype("category")
        elif normalized in {"str", "string", "text"}:
            result[column] = series.astype("string")
        elif normalized in {"bool", "boolean"}:
            values = series.astype("string").str.strip().str.lower()
            tokens = {"true": True, "false": False, "yes": True, "no": False, "1": True, "0": False}
            invalid = values.notna() & ~values.isin(tokens)
            if invalid.any() and errors == "raise":
                raise ValueError(f"Column '{column}' contains values that cannot be converted to boolean.")
            result[column] = values.map(tokens).astype("boolean")
        else:
            # Let pandas validate explicitly requested extension dtypes.
            result[column] = series.astype(requested)
    return result
