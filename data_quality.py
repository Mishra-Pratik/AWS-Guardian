"""Data-quality checks for AWS Guardian.

This module provides reusable, non-destructive checks for an AWS dataset.
It flags suspicious records; it does not silently modify or delete source data.
"""

from __future__ import annotations

import pandas as pd

from data_loader import load_aws_data


def assess_data_quality(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (quality_summary, flagged_records)."""
    required = {"obstime", "tempr", "ap", "ws", "wd", "rh"}
    missing_columns = required.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    data = df.copy()
    data["obstime"] = pd.to_datetime(data["obstime"], errors="coerce")

    numeric_columns = ["tempr", "ap", "ws", "wd", "rh"]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    flags = pd.DataFrame(index=data.index)
    flags["invalid_timestamp"] = data["obstime"].isna()
    flags["duplicate_timestamp"] = data["obstime"].notna() & data["obstime"].duplicated(keep=False)

    for column in numeric_columns:
        flags[f"missing_or_non_numeric_{column}"] = data[column].isna()

    flags["negative_wind_speed"] = data["ws"] < 0
    # Humidity unit and range are not documented for this source. Preserve its
    # values and report missingness; apply a physical range only after verifying it.
    flags["wind_direction_out_of_range"] = (data["wd"] < 0) | (data["wd"] > 360)
    flags["nonpositive_pressure"] = data["ap"] <= 0

    # A timestamp gap is reported separately; it does not mark either adjacent
    # observation as a sensor fault.
    valid_times = data.loc[data["obstime"].notna(), "obstime"].sort_values()
    gaps = valid_times.diff().dropna()
    median_interval = gaps[gaps > pd.Timedelta(0)].median() if not gaps.empty else pd.NaT
    gap_count = int((gaps > median_interval * 1.5).sum()) if pd.notna(median_interval) else 0

    summary_rows = [
        ("row_count", len(data)),
        ("duplicate_timestamp_rows", int(flags["duplicate_timestamp"].sum())),
        ("invalid_timestamp_rows", int(flags["invalid_timestamp"].sum())),
        ("timestamp_gaps", gap_count),
        ("median_positive_sampling_interval", str(median_interval)),
    ]

    for column in flags.columns:
        summary_rows.append((f"{column}_count", int(flags[column].sum())))

    quality_summary = pd.DataFrame(summary_rows, columns=["metric", "value"])
    flagged_mask = flags.any(axis=1)
    flagged_records = data.loc[flagged_mask].copy()
    flagged_records = pd.concat(
        [flagged_records, flags.loc[flagged_mask].add_prefix("flag_")], axis=1
    )

    return quality_summary, flagged_records


def run_quality_check(
    csv_path: str = "iig_bharati.csv",
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the dataset, assess quality, and optionally save reports."""
    data = load_aws_data(csv_path, sort_by_time=False)
    summary, flagged = assess_data_quality(data)

    if save_outputs:
        summary.to_csv("data_quality_summary.csv", index=False)
        flagged.to_csv("data_quality_flagged_records.csv", index=False)

    return summary, flagged


if __name__ == "__main__":
    quality_summary, flagged_records = run_quality_check()
    print("\nDATA QUALITY SUMMARY")
    print(quality_summary.to_string(index=False))
    print(f"\nFlagged records: {len(flagged_records)}")
    print("Saved data_quality_summary.csv and data_quality_flagged_records.csv")
