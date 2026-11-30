"""Fit Isolation Forest on training rows and calibrate its score cutoff on validation."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

BASE_DIR = Path(__file__).resolve().parent
PERCENTILE = 99.0
SEED = 42


def main() -> None:
    paths = {name: BASE_DIR / f"{name}_data.csv" for name in ("train", "validation", "test")}
    bundle_path = BASE_DIR / "scaler.joblib"
    if not bundle_path.is_file() or not all(p.is_file() for p in paths.values()):
        raise FileNotFoundError("Run 03_preprocessing.py before fitting Isolation Forest.")
    preprocessing = joblib.load(bundle_path)
    features, scaled = preprocessing["feature_columns"], preprocessing["scaled_columns"]
    data = {name: pd.read_csv(path) for name, path in paths.items()}
    for name, frame in data.items():
        missing = [c for c in scaled if c not in frame]
        if missing:
            raise ValueError(f"{name} split is missing model columns: {missing}")
        values = frame[scaled].replace([np.inf, -np.inf], np.nan)
        if values.isna().any().any():
            raise ValueError(f"{name} model features contain missing values.")
    model = IsolationForest(n_estimators=300, contamination="auto", random_state=SEED, n_jobs=-1)
    model.fit(data["train"][scaled])
    validation_score = -model.score_samples(data["validation"][scaled])
    threshold = float(np.percentile(validation_score, PERCENTILE))
    outputs = []
    for split, frame in data.items():
        part = frame.copy()
        score = -model.score_samples(part[scaled])
        part["isolation_anomaly_score"] = score
        part["isolation_anomaly_threshold"] = threshold
        part["isolation_prediction"] = score > threshold
        part["isolation_anomaly"] = part["isolation_prediction"]
        part["data_split"] = split
        outputs.append(part)
    joblib.dump({"model": model, "feature_columns": features, "scaled_columns": scaled,
                 "threshold": threshold, "validation_percentile": PERCENTILE,
                 "random_state": SEED}, BASE_DIR / "isolation_forest.joblib")
    result = pd.concat(outputs, ignore_index=True)
    result.to_csv(BASE_DIR / "isolation_forest_results.csv", index=False)
    summary = pd.DataFrame([{"metric":"training_rows","value":len(data["train"])},
                            {"metric":"validation_rows","value":len(data["validation"])},
                            {"metric":"test_rows","value":len(data["test"])},
                            {"metric":"validation_percentile","value":PERCENTILE},
                            {"metric":"anomaly_score_threshold","value":threshold},
                            {"metric":"test_anomalies","value":int(result.loc[result.data_split.eq("test"),"isolation_anomaly"].sum())}])
    summary.to_csv(BASE_DIR / "isolation_forest_summary.csv", index=False)
    print(summary.to_string(index=False))
    print("Threshold direction: larger negative score_samples means more anomalous.")


if __name__ == "__main__":
    main()
