import pandas as pd
import numpy as np

from .schemas import DataQualityIssue


def analyze_data_quality(
    df: pd.DataFrame,
) -> list[DataQualityIssue]:
    """
    Analyze data quality issues in a dataset.

    Checks:
    - Missing values
    - Blank / whitespace-only values
    - Duplicate rows
    - Constant columns
    - High missing percentage
    - Numerical outliers using IQR
    - Non-finite numerical values
    - Potential negative numerical values
    - Invalid / inconsistent dates
    - High-cardinality categorical columns
    """

    issues = []

    # ==================================================
    # 1. Missing values
    # ==================================================

    for column in df.columns:

        series = df[column]

        # Normal Pandas missing values
        missing_mask = series.isna()

        # Treat empty strings and whitespace-only strings
        # as missing values too.
        if (
            pd.api.types.is_string_dtype(series)
            or pd.api.types.is_object_dtype(series)
        ):
            blank_mask = (
                series.astype("string")
                .str.strip()
                .eq("")
            )

            missing_mask = (
                missing_mask | blank_mask
            )

        missing_count = int(
            missing_mask.sum()
        )

        if missing_count > 0:

            missing_percentage = (
                missing_count / len(df)
            ) * 100

            if missing_percentage >= 50:
                severity = "high"

            elif missing_percentage >= 20:
                severity = "medium"

            else:
                severity = "low"

            issues.append(
                DataQualityIssue(
                    column=column,
                    issue_type="missing_values",
                    description=(
                        f"Column '{column}' contains "
                        f"{missing_count} missing values "
                        f"({missing_percentage:.2f}%)."
                    ),
                    severity=severity,
                )
            )

    # ==================================================
    # 2. Duplicate rows
    # ==================================================

    duplicate_count = int(
        df.duplicated().sum()
    )

    if duplicate_count > 0:

        duplicate_percentage = (
            duplicate_count / len(df)
        ) * 100

        if duplicate_percentage >= 20:
            severity = "high"

        elif duplicate_percentage >= 5:
            severity = "medium"

        else:
            severity = "low"

        issues.append(
            DataQualityIssue(
                column=None,
                issue_type="duplicate_rows",
                description=(
                    f"Dataset contains {duplicate_count} "
                    f"duplicate rows "
                    f"({duplicate_percentage:.2f}% of rows)."
                ),
                severity=severity,
            )
        )

    # ==================================================
    # 3. Constant columns
    # ==================================================

    for column in df.columns:

        unique_count = df[column].nunique(
            dropna=False
        )

        if unique_count <= 1:

            issues.append(
                DataQualityIssue(
                    column=column,
                    issue_type="constant_column",
                    description=(
                        f"Column '{column}' contains "
                        f"only one unique value and "
                        f"provides no variation."
                    ),
                    severity="medium",
                )
            )

    # ==================================================
    # 4. High missing percentage
    # ==================================================

    for column in df.columns:

        series = df[column]

        missing_mask = series.isna()

        if (
            pd.api.types.is_string_dtype(series)
            or pd.api.types.is_object_dtype(series)
        ):
            blank_mask = (
                series.astype("string")
                .str.strip()
                .eq("")
            )

            missing_mask = (
                missing_mask | blank_mask
            )

        missing_percentage = (
            missing_mask.mean()
        ) * 100

        if missing_percentage >= 80:

            issues.append(
                DataQualityIssue(
                    column=column,
                    issue_type="high_missing_percentage",
                    description=(
                        f"Column '{column}' has "
                        f"{missing_percentage:.2f}% "
                        f"missing values and may need "
                        f"to be removed or carefully handled."
                    ),
                    severity="high",
                )
            )

    # ==================================================
    # 5. Numerical outliers
    # ==================================================

    for column in df.select_dtypes(
        include="number"
    ).columns:

        series = df[column].dropna()

        # Need enough observations for a meaningful
        # IQR calculation.
        if len(series) < 4:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        # If all values are identical, there is no
        # meaningful outlier range.
        if iqr == 0:
            continue

        lower_bound = q1 - (1.5 * iqr)
        upper_bound = q3 + (1.5 * iqr)

        outlier_mask = (
            (series < lower_bound)
            | (series > upper_bound)
        )

        outlier_count = int(
            outlier_mask.sum()
        )

        if outlier_count > 0:

            issues.append(
                DataQualityIssue(
                    column=column,
                    issue_type="numeric_outliers",
                    description=(
                        f"Column '{column}' contains "
                        f"{outlier_count} potential outlier "
                        f"value(s) based on the IQR method."
                    ),
                    severity="medium",
                )
            )

    # ==================================================
    # 6. Non-finite numerical values
    # ==================================================

    for column in df.select_dtypes(
        include="number"
    ).columns:

        series = df[column]

        # np.isfinite() is used because Pandas Series
        # does not provide a Series.isfinite() method.
        non_finite_count = int(
            (
                ~series.isna()
                & ~np.isfinite(series)
            ).sum()
        )

        if non_finite_count > 0:

            issues.append(
                DataQualityIssue(
                    column=column,
                    issue_type="non_finite_values",
                    description=(
                        f"Column '{column}' contains "
                        f"{non_finite_count} non-finite "
                        f"value(s), such as infinity."
                    ),
                    severity="high",
                )
            )

    # ==================================================
    # 7. Potential negative numerical values
    # ==================================================

    for column in df.select_dtypes(
        include="number"
    ).columns:

        series = df[column].dropna()

        negative_count = int(
            (series < 0).sum()
        )

        if negative_count > 0:

            issues.append(
                DataQualityIssue(
                    column=column,
                    issue_type="potential_negative_values",
                    description=(
                        f"Column '{column}' contains "
                        f"{negative_count} negative value(s). "
                        f"These may be valid depending on "
                        f"the business context."
                    ),
                    severity="low",
                )
            )

    # ==================================================
    # 8. Invalid / inconsistent dates
    # ==================================================

    for column in df.columns:

        series = df[column]

        # Skip columns already recognized as datetime.
        if pd.api.types.is_datetime64_any_dtype(series):
            continue

        # Only inspect string/object columns.
        if not (
            pd.api.types.is_string_dtype(series)
            or pd.api.types.is_object_dtype(series)
        ):
            continue

        non_missing = series.dropna()

        if len(non_missing) == 0:
            continue

        converted = pd.to_datetime(
            non_missing,
            errors="coerce",
            format="mixed",
        )

        valid_ratio = converted.notna().mean()

        # If at least 80% of values look like dates,
        # treat this as a potential date column.
        if valid_ratio >= 0.8:

            invalid_count = int(
                converted.isna().sum()
            )

            if invalid_count > 0:

                issues.append(
                    DataQualityIssue(
                        column=column,
                        issue_type="invalid_dates",
                        description=(
                            f"Column '{column}' appears to "
                            f"contain dates but has "
                            f"{invalid_count} value(s) that "
                            f"cannot be interpreted as dates."
                        ),
                        severity="medium",
                    )
                )

    # ==================================================
    # 9. High-cardinality categorical columns
    # ==================================================

    for column in df.select_dtypes(
        include=[
            "object",
            "string",
            "category",
        ]
    ).columns:

        # ----------------------------------------------
        # Skip columns that actually represent dates.
        # ----------------------------------------------

        series = df[column]

        converted = pd.to_datetime(
            series,
            errors="coerce",
            format="mixed",
        )

        valid_date_ratio = converted.notna().mean()

        # If at least 80% of the values can be interpreted
        # as dates, this is likely a datetime column.
        if valid_date_ratio >= 0.8:
            continue

        # ----------------------------------------------
        # High-cardinality check
        # ----------------------------------------------

        unique_count = df[column].nunique(
            dropna=True
        )

        if len(df) == 0:
            continue

        unique_ratio = (
            unique_count / len(df)
        ) * 100

        # If most values are unique, the column may
        # actually be an identifier rather than a useful
        # categorical feature.
        if (
            unique_ratio >= 80
            and unique_count >= 10
        ):

            issues.append(
                DataQualityIssue(
                    column=column,
                    issue_type="high_cardinality",
                    description=(
                        f"Column '{column}' has "
                        f"{unique_count} unique values "
                        f"({unique_ratio:.2f}% of rows). "
                        f"It may behave like an identifier "
                        f"rather than a useful categorical feature."
                    ),
                    severity="low",
                )
        )
    return issues