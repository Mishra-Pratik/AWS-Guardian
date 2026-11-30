"""Evidence-aware voting for AWS Guardian detector outputs."""
from __future__ import annotations

import pandas as pd


def _as_bool(value):
    if pd.isna(value):
        return pd.NA
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def fuse_detector_evidence(
    rule_results: pd.DataFrame | None,
    isolation_results: pd.DataFrame | None,
    autoencoder_results: pd.DataFrame | None,
    agreement_required: int = 2,
) -> pd.DataFrame:
    """Merge timestamp-aligned outputs and vote only among available detectors.

    The default needs two positive votes and at least two available detector
    outputs. A missing output remains nullable and is never counted as normal.
    Both established numbered-script and reusable-module column names work.
    """
    if agreement_required not in (1, 2, 3):
        raise ValueError("agreement_required must be 1, 2, or 3.")
    sources = [
        (rule_results, "rule", ("rule_anomaly", "rule_based_anomaly"), ("rule_score",)),
        (isolation_results, "if", ("if_anomaly", "isolation_anomaly"), ("if_anomaly_score", "isolation_anomaly_score")),
        (autoencoder_results, "ae", ("ae_anomaly", "autoencoder_anomaly"), ("ae_reconstruction_error", "reconstruction_error")),
    ]
    merged = None
    for frame, prefix, candidates, score_candidates in sources:
        if frame is None or frame.empty:
            continue
        if "obstime" not in frame:
            raise ValueError(f"{prefix} results must contain 'obstime'.")
        flag = next((name for name in candidates if name in frame), None)
        if flag is None:
            raise ValueError(f"{prefix} results are missing a recognized anomaly column.")
        part = frame.copy()
        part["obstime"] = pd.to_datetime(part["obstime"], errors="coerce")
        part = part.dropna(subset=["obstime"])
        if part.obstime.duplicated().any():
            raise ValueError(f"{prefix} results contain duplicate timestamps.")
        columns = ["obstime", flag]
        score = next((name for name in score_candidates if name in part), None)
        if score:
            columns.append(score)
        if prefix == "rule" and "rule_flag_count" in part:
            columns.append("rule_flag_count")
        part = part[columns].rename(columns={flag: f"{prefix}_anomaly"})
        part[f"{prefix}_anomaly"] = part[f"{prefix}_anomaly"].map(_as_bool).astype("boolean")
        if score:
            part = part.rename(columns={score: f"{prefix}_score"})
        if prefix == "rule" and "rule_flag_count" in part:
            part = part.rename(columns={"rule_flag_count": "rule_flag_count"})
        merged = part if merged is None else merged.merge(part, on="obstime", how="outer", validate="one_to_one")

    if merged is None:
        return pd.DataFrame(columns=["obstime", "rule_anomaly", "if_anomaly", "ae_anomaly", "detectors_available", "anomaly_votes", "hybrid_anomaly", "evidence_status"])
    flags = ["rule_anomaly", "if_anomaly", "ae_anomaly"]
    for column in flags:
        if column not in merged:
            merged[column] = pd.Series(pd.NA, index=merged.index, dtype="boolean")
    merged["detectors_available"] = merged[flags].notna().sum(axis=1)
    merged["anomaly_votes"] = merged[flags].fillna(False).astype(bool).sum(axis=1)
    merged["available_detector_count"] = merged["detectors_available"]
    merged["detector_agreement_count"] = merged["anomaly_votes"]
    merged["fusion_complete"] = merged["detectors_available"] == 3
    merged["hybrid_anomaly"] = (merged.detectors_available >= agreement_required) & (merged.anomaly_votes >= agreement_required)
    merged["evidence_status"] = merged.detectors_available.map(lambda n: "COMPLETE" if n == 3 else "PARTIAL" if n >= agreement_required else "INSUFFICIENT")
    merged["hybrid_severity"] = "NORMAL"
    merged.loc[merged.detectors_available < agreement_required, "hybrid_severity"] = "INCOMPLETE_EVIDENCE"
    merged.loc[merged.hybrid_anomaly, "hybrid_severity"] = "MEDIUM"
    merged.loc[merged.hybrid_anomaly & (merged.anomaly_votes == 3), "hybrid_severity"] = "HIGH"
    merged["evidence_sources"] = merged.apply(lambda row: "; ".join(name for name, col in [("Rule-based", "rule_anomaly"), ("Isolation Forest", "if_anomaly"), ("Autoencoder", "ae_anomaly")] if pd.notna(row[col]) and bool(row[col])) or "No available detector flagged this observation", axis=1)
    return merged.sort_values("obstime").reset_index(drop=True)


if __name__ == "__main__":
    print("Import fuse_detector_evidence() and pass timestamp-aligned detector DataFrames.")
