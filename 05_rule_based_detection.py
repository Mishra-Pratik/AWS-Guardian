"""Run the reusable, configurable rule-based sensor screening pipeline."""
from pathlib import Path

import pandas as pd

from data_loader import load_aws_data
from rule_detector import detect_rule_anomalies

BASE_DIR = Path(__file__).resolve().parent
RESULTS_PATH = BASE_DIR / "rule_based_results.csv"
SUMMARY_PATH = BASE_DIR / "rule_based_summary.csv"


def main() -> None:
    data = load_aws_data(BASE_DIR / "iig_bharati.csv")
    result = detect_rule_anomalies(data)
    result.to_csv(RESULTS_PATH, index=False)
    flags = [c for c in result if c.startswith("rule_") and c not in {"rule_anomaly", "rule_based_anomaly", "rule_flag_count", "rule_severity"}]
    summary = pd.DataFrame([
        {"metric": "observations", "value": len(result)},
        {"metric": "flagged_observations", "value": int(result.rule_anomaly.sum())},
        {"metric": "humidity_range_check", "value": "disabled: source units/range unverified"},
        *[{"metric": column, "value": int(result[column].fillna(False).sum())} for column in flags],
    ])
    summary.to_csv(SUMMARY_PATH, index=False)
    print(summary.to_string(index=False))
    print("Flags are statistical screening indicators, not confirmed sensor failures.")


if __name__ == "__main__":
    main()
