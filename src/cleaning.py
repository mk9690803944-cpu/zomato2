
import pandas as pd
from pathlib import Path


AUDIT_PATH = Path("reports/partA_data_audit.md")

MISSING_COLUMNS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
]


def log_audit(step, df):
    """Record row count and missing values after each cleaning step."""
    missing_count = int(df[MISSING_COLUMNS].isna().sum().sum())

    with AUDIT_PATH.open("a", encoding="utf-8") as file:
        file.write(
            f"| {step} | {len(df)} | {missing_count} |\n"
        )


def clean_orders(df):
    """Clean raw orders in the required four-step sequence."""

    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Start a fresh audit report.
    AUDIT_PATH.write_text(
        "# Part A — Data Cleaning Audit\n\n"
        "| Cleaning step | Rows remaining | Missing values in four fields |\n"
        "|---|---:|---:|\n",
        encoding="utf-8",
    )

    log_audit("Raw data", df)
    
    # Step 1: Remove exact duplicate rows.
    df = df.drop_duplicates(keep="first").copy()
    log_audit("Step 1: Remove exact duplicates", df)

    # Step 2: Standardize strings.
    for column in df.select_dtypes(include=["object"]).columns:
        df[column] = df[column].str.strip()

    df["city"] = df["city"].str.title()
    df["city"] = df["city"].replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace("NA", pd.NA)

    log_audit("Step 2: Standardize strings", df)

    # Step 3: Convert data types.
    df["order_value_inr"] = pd.to_numeric(
        df["order_value_inr"]
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip(),
        errors="raise",
    )

    # Parse year-first and day-first timestamps separately.
    timestamp_text = df["order_ts"].astype("string")
    year_first = timestamp_text.str.match(r"^\d{4}-", na=False)

    parsed_ts = pd.Series(
        pd.NaT, index=df.index, dtype="datetime64[ns]"
    )

    parsed_ts.loc[year_first] = pd.to_datetime(
        timestamp_text.loc[year_first],
        format="%Y-%m-%d %H:%M",
        errors="raise",
    )

    parsed_ts.loc[~year_first] = pd.to_datetime(
        timestamp_text.loc[~year_first],
        format="%d/%m/%Y %H:%M",
        errors="raise",
    )

    df["order_ts"] = parsed_ts

    log_audit("Step 3: Convert data types", df)

    # Step 4: Remove impossible values.
    df = df.loc[
        (df["items"] != 0)
        & (df["distance_km"].isna() | (df["distance_km"] >= 0))
    ].copy()

    # Negative distances are impossible; zero is not positive,
    # so remove zero distances too.
    df = df.loc[
        df["distance_km"].isna() | (df["distance_km"] > 0)
    ].copy()

    log_audit("Step 4: Remove impossible values", df)

    # Required assertions.
    assert not df.duplicated().any(), "Duplicate rows remain."

    expected_cities = {
        "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"
    }
    assert set(df["city"].unique()) == expected_cities
    assert (df["items"] >= 1).all()
    assert (df.loc[df["distance_km"].notna(), "distance_km"] > 0).all()
    assert df["order_ts"].notna().all()

    assert df["order_ts"].between(
        pd.Timestamp("2026-01-01 00:00"),
        pd.Timestamp("2026-04-30 23:59"),
    ).all()

    assert pd.api.types.is_numeric_dtype(df["order_value_inr"])

    assert len(df) == 11960, (
        f"Expected 11960 cleaned rows, found {len(df)}"
    )

    return df
