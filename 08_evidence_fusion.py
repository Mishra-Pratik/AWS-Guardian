"""
AWS Guardian — File 8: Hybrid Evidence Fusion

Purpose:
Combine anomaly evidence from:
- Rule-based detection
- Isolation Forest
- Autoencoder

The output retains each detector's result and creates a transparent
combined status and severity. A fused anomaly is a candidate for review,
not a confirmed sensor failure.

Run:
    python 08_evidence_fusion.py

Required inputs:
    rule_based_results.csv
    isolation_forest_results.csv
    autoencoder_results.csv

Generated outputs:
    hybrid_anomaly_results.csv
    hybrid_anomaly_summary.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

RULE_PATH = BASE_DIR / "rule_based_results.csv"
ISOLATION_PATH = BASE_DIR / "isolation_forest_results.csv"
AUTOENCODER_PATH = BASE_DIR / "autoencoder_results.csv"

RESULTS_PATH = BASE_DIR / "hybrid_anomaly_results.csv"
SUMMARY_PATH = BASE_DIR / "hybrid_anomaly_summary.csv"

TIMESTAMP_COLUMN = "obstime"

# Number of detector families required for a final anomaly flag.
# Two-of-three provides agreement while preserving each detector's evidence.
MIN_DETECTORS_FOR_ANOMALY = 2


# ------------------------------------------------------------
# 2. Validate and load detector outputs
# ------------------------------------------------------------

available_paths = [path for path in [RULE_PATH, ISOLATION_PATH, AUTOENCODER_PATH] if path.is_file()]
if not available_paths:
    raise FileNotFoundError("No detector result files are available; run at least one detector first.")

rule_df = pd.read_csv(RULE_PATH) if RULE_PATH.is_file() else pd.DataFrame()
isolation_df = pd.read_csv(ISOLATION_PATH) if ISOLATION_PATH.is_file() else pd.DataFrame()
autoencoder_df = pd.read_csv(AUTOENCODER_PATH) if AUTOENCODER_PATH.is_file() else pd.DataFrame()

for name, part in [
    ("rule-based", rule_df),
    ("Isolation Forest", isolation_df),
    ("Autoencoder", autoencoder_df),
]:
    if part.empty:
        continue
    if TIMESTAMP_COLUMN not in part.columns:
        raise KeyError(f"{name} results do not contain '{TIMESTAMP_COLUMN}'.")


# ------------------------------------------------------------
# 3. Standardise detector result columns
# ------------------------------------------------------------

rule_required = ["rule_based_anomaly", "rule_flag_count", "rule_severity"]
isolation_required = ["isolation_anomaly", "isolation_anomaly_score"]
autoencoder_required = ["autoencoder_anomaly", "reconstruction_error"]

for name, part, required in [
    ("rule-based", rule_df, rule_required),
    ("Isolation Forest", isolation_df, isolation_required),
    ("Autoencoder", autoencoder_df, autoencoder_required),
]:
    if part.empty:
        continue
    missing = [column for column in required if column not in part.columns]
    if missing:
        raise KeyError(f"{name} results are missing columns: {missing}")

rule_subset = rule_df[
    [TIMESTAMP_COLUMN, "rule_based_anomaly", "rule_flag_count", "rule_severity"]
].copy() if not rule_df.empty else pd.DataFrame(columns=[TIMESTAMP_COLUMN, "rule_based_anomaly", "rule_flag_count", "rule_severity"])

isolation_subset = isolation_df[
    [TIMESTAMP_COLUMN, "isolation_anomaly", "isolation_anomaly_score"]
].copy() if not isolation_df.empty else pd.DataFrame(columns=[TIMESTAMP_COLUMN, "isolation_anomaly", "isolation_anomaly_score"])

autoencoder_feature_errors = [
    column for column in autoencoder_df.columns
    if column.endswith("_reconstruction_error") and column != "reconstruction_error"
]
autoencoder_subset = autoencoder_df[
    [TIMESTAMP_COLUMN, "autoencoder_anomaly", "reconstruction_error", *autoencoder_feature_errors]
].copy() if not autoencoder_df.empty else pd.DataFrame(columns=[TIMESTAMP_COLUMN, "autoencoder_anomaly", "reconstruction_error"])

for part in [part for part in [rule_subset, isolation_subset, autoencoder_subset] if not part.empty]:
    part[TIMESTAMP_COLUMN] = pd.to_datetime(
        part[TIMESTAMP_COLUMN],
        errors="coerce"
    )
    part.dropna(subset=[TIMESTAMP_COLUMN], inplace=True)
    if part[TIMESTAMP_COLUMN].duplicated().any():
        raise ValueError(
            "A detector output contains duplicate timestamps. "
            "Resolve duplicates before evidence fusion."
        )

if not rule_subset.empty:
    rule_subset["rule_based_anomaly"] = (
    rule_subset["rule_based_anomaly"].astype(str).str.lower().eq("true")
    )
if not isolation_subset.empty:
    isolation_subset["isolation_anomaly"] = (
    isolation_subset["isolation_anomaly"].astype(str).str.lower().eq("true")
    )
if not autoencoder_subset.empty:
    autoencoder_subset["autoencoder_anomaly"] = (
    autoencoder_subset["autoencoder_anomaly"].astype(str).str.lower().eq("true")
    )


# ------------------------------------------------------------
# 4. Merge on timestamp
# ------------------------------------------------------------

merged = rule_subset.merge(
    isolation_subset,
    on=TIMESTAMP_COLUMN,
    how="outer",
    validate="one_to_one",
)

merged = merged.merge(
    autoencoder_subset,
    on=TIMESTAMP_COLUMN,
    how="outer",
    validate="one_to_one",
)

detector_flag_columns = [
    "rule_based_anomaly",
    "isolation_anomaly",
    "autoencoder_anomaly",
]

# A missing detector output is not treated as a negative prediction.
# Missing evidence is not a negative vote. Two available positive votes can
# still satisfy the configured two-of-three policy.
merged["available_detector_count"] = merged[detector_flag_columns].notna().sum(axis=1)
merged["fusion_complete"] = (
    merged["available_detector_count"] == len(detector_flag_columns)
)
merged["evidence_status"] = merged["available_detector_count"].map(
    lambda count: "COMPLETE" if count == 3 else "PARTIAL" if count >= MIN_DETECTORS_FOR_ANOMALY else "INSUFFICIENT"
)

merged["detector_agreement_count"] = (
    merged[detector_flag_columns].fillna(False).astype(bool).sum(axis=1)
)

merged["hybrid_anomaly"] = (
    (merged["available_detector_count"] >= MIN_DETECTORS_FOR_ANOMALY)
    & (
        merged["detector_agreement_count"]
        >= MIN_DETECTORS_FOR_ANOMALY
    )
)


# ------------------------------------------------------------
# 5. Assign transparent severity
# ------------------------------------------------------------

# Severity depends on detector agreement and rule evidence count.
# This is a review priority, not a calibrated probability.
merged["hybrid_severity"] = np.select(
    [
        merged["hybrid_anomaly"] & (merged["detector_agreement_count"] == 3),
        merged["hybrid_anomaly"] & (merged["rule_flag_count"].fillna(0) >= 2),
        merged["hybrid_anomaly"],
    ],
    ["HIGH", "MEDIUM", "MEDIUM"],
    default="NORMAL",
)

merged.loc[merged["available_detector_count"] < MIN_DETECTORS_FOR_ANOMALY, "hybrid_severity"] = "INCOMPLETE_EVIDENCE"


# ------------------------------------------------------------
# 6. Add a concise evidence explanation
# ------------------------------------------------------------

def build_evidence_description(row):
    evidence = []

    if pd.notna(row.get("rule_based_anomaly")) and row["rule_based_anomaly"]:
        evidence.append("Rule-based checks")

    if pd.notna(row.get("isolation_anomaly")) and row["isolation_anomaly"]:
        evidence.append("Isolation Forest")

    if pd.notna(row.get("autoencoder_anomaly")) and row["autoencoder_anomaly"]:
        evidence.append("Autoencoder")

    if int(row["available_detector_count"]) < MIN_DETECTORS_FOR_ANOMALY:
        return "Incomplete detector evidence"

    if not evidence:
        return "No detector flagged this observation"

    return "; ".join(evidence)


merged["evidence_sources"] = merged.apply(
    build_evidence_description,
    axis=1
)

merged = merged.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)


# ------------------------------------------------------------
# 7. Save results and summary
# ------------------------------------------------------------

merged.to_csv(RESULTS_PATH, index=False)

summary_rows = [
    ("total_timestamps_in_merged_results", len(merged)),
    ("complete_fusion_rows", int(merged["fusion_complete"].sum())),
    ("incomplete_fusion_rows", int((~merged["fusion_complete"]).sum())),
    ("hybrid_anomaly_count", int(merged["hybrid_anomaly"].sum())),
    (
        "hybrid_anomaly_percentage_of_complete_rows",
        round(float(merged.loc[merged["available_detector_count"] >= MIN_DETECTORS_FOR_ANOMALY, "hybrid_anomaly"].mean() * 100), 3)
        if (merged["available_detector_count"] >= MIN_DETECTORS_FOR_ANOMALY).any() else 0.0,
    ),
    ("minimum_detectors_required", MIN_DETECTORS_FOR_ANOMALY),
]

for column in detector_flag_columns:
    summary_rows.append(
        (f"{column}_count", int(merged[column].fillna(False).sum()))
    )

summary_df = pd.DataFrame(summary_rows, columns=["metric", "value"])
summary_df.to_csv(SUMMARY_PATH, index=False)

print("\n========== HYBRID EVIDENCE FUSION ==========")
print(summary_df.to_string(index=False))

print("\nSeverity distribution:")
print(merged["hybrid_severity"].value_counts(dropna=False))

print("\nGenerated files:")
print(f"- {RESULTS_PATH.name}")
print(f"- {SUMMARY_PATH.name}")

print(
    "\nFile 8 completed. Review the individual detector evidence; "
    "fusion indicates agreement, not confirmed sensor failure."
)
