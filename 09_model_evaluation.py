"""Run the same multi-intensity synthetic evaluation used by the Flask API."""
from pathlib import Path

import pandas as pd

from dashboard_service import run_synthetic_evaluation

BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    result = run_synthetic_evaluation({"fault_types": ["spike", "drift", "frozen", "noise"],
                                       "fraction": 0.01, "intensity": 3.0, "seed": 42,
                                       "_include_full_predictions": True})
    pd.DataFrame(result["predictions"]).to_csv(BASE_DIR / "synthetic_fault_test_data.csv", index=False)
    pd.DataFrame(result["ground_truth"]).to_csv(BASE_DIR / "synthetic_fault_ground_truth.csv", index=False)
    pd.DataFrame(result["metrics"]).to_csv(BASE_DIR / "model_evaluation_metrics.csv", index=False)
    pd.DataFrame(result["predictions"]).to_csv(BASE_DIR / "model_evaluation_predictions.csv", index=False)
    print(pd.DataFrame(result["metrics"]).to_string(index=False))
    print(result["note"])


if __name__ == "__main__":
    main()
