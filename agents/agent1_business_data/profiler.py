from pathlib import Path

import pandas as pd

from .schemas import ColumnProfile, DatasetSummary


def load_dataset(file_path: str) -> pd.DataFrame:
    """
    Load a CSV or Excel dataset.

    Supported formats:
    - CSV
    - XLSX
    - XLS
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    extension = path.suffix.lower()

    if extension == ".csv":
        return pd.read_csv(path)

    elif extension in [".xlsx", ".xls"]:
        return pd.read_excel(path)

    else:
        raise ValueError(
            f"Unsupported file format: {extension}. "
            "Supported formats are CSV and Excel."
        )


def profile_dataset(
    df: pd.DataFrame,
) -> tuple[DatasetSummary, list[ColumnProfile]]:
    """
    Generate a basic profile of the dataset.

    The profiler identifies:
    - Numeric columns
    - Categorical columns
    - Datetime columns
    - Missing values
    - Unique values
    - Original Pandas data types
    """

    numeric_columns = []
    categorical_columns = []
    datetime_columns = []

    column_profiles = []

    for column in df.columns:

        series = df[column]

        # --------------------------------------------------
        # 1. Numeric detection
        # --------------------------------------------------

        is_numeric = pd.api.types.is_numeric_dtype(series)

        # --------------------------------------------------
        # 2. Datetime detection
        # --------------------------------------------------

        # Check whether Pandas already recognizes the column
        # as a datetime column.
        is_datetime = pd.api.types.is_datetime64_any_dtype(series)

        # If the column is a string/object column, try to
        # determine whether its values represent dates.
        if not is_datetime and (
            pd.api.types.is_string_dtype(series)
            or pd.api.types.is_object_dtype(series)
        ):

            converted = pd.to_datetime(
                series,
                errors="coerce",
                format="mixed"
            )

            valid_date_ratio = converted.notna().mean()

            # If at least 80% of the values can be interpreted
            # as dates, classify the column as datetime.
            if valid_date_ratio >= 0.8:
                is_datetime = True

        # --------------------------------------------------
        # 3. Categorical detection
        # --------------------------------------------------

        is_categorical = False

        if not is_numeric and not is_datetime:

            is_categorical = (
                pd.api.types.is_string_dtype(series)
                or pd.api.types.is_object_dtype(series)
                or pd.api.types.is_categorical_dtype(series)
            )

        # --------------------------------------------------
        # 4. Store column category
        # --------------------------------------------------

        if is_numeric:
            numeric_columns.append(column)

        elif is_datetime:
            datetime_columns.append(column)

        elif is_categorical:
            categorical_columns.append(column)

        # --------------------------------------------------
        # 5. Missing values
        # --------------------------------------------------

        missing_count = int(
            series.isna().sum()
        )

        missing_percentage = float(
            series.isna().mean() * 100
        )

        # --------------------------------------------------
        # 6. Unique values
        # --------------------------------------------------

        unique_count = int(
            series.nunique(dropna=True)
        )

        # --------------------------------------------------
        # 7. Create column profile
        # --------------------------------------------------

        column_profile = ColumnProfile(
            name=column,

            # Original Pandas data type
            data_type=str(series.dtype),

            missing_count=missing_count,

            missing_percentage=round(
                missing_percentage,
                2
            ),

            unique_count=unique_count,

            is_numeric=is_numeric,

            is_categorical=is_categorical,

            is_datetime=is_datetime,
        )

        column_profiles.append(column_profile)

    # ------------------------------------------------------
    # 8. Create dataset summary
    # ------------------------------------------------------

    dataset_summary = DatasetSummary(
        rows=len(df),

        columns=len(df.columns),

        numeric_columns=numeric_columns,

        categorical_columns=categorical_columns,

        datetime_columns=datetime_columns,
    )

    return dataset_summary, column_profiles