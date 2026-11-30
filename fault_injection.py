"""Reproducible, non-overlapping synthetic fault injection for evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd

VALID_FAULTS = {"spike", "drift", "frozen", "noise"}


def inject_synthetic_faults(
    df: pd.DataFrame,
    sensor_columns: tuple[str, ...] = ("tempr", "ap", "ws", "wd", "rh"),
    fault_types: tuple[str, ...] = ("spike", "drift", "frozen", "noise"),
    fraction_per_fault: float = 0.01,
    random_state: int = 42,
    intensity: float = 3.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a corrupted copy and timestamp-level, non-overlapping labels.

    Drift, freeze, and noise faults occupy contiguous segments. A spike labels
    the exact affected single observation. Faults are kept disjoint even when
    the requested fraction is large enough that random placement would collide.
    """
    if not 0 < fraction_per_fault <= 0.25:
        raise ValueError("fraction_per_fault must be in (0, 0.25].")
    if not np.isfinite(intensity) or intensity <= 0:
        raise ValueError("intensity must be a finite positive number.")
    unknown = set(fault_types) - VALID_FAULTS
    if unknown:
        raise ValueError(f"Unsupported fault types: {sorted(unknown)}")
    missing = [c for c in sensor_columns if c not in df]
    if missing:
        raise ValueError(f"Missing sensor columns: {missing}")
    if "obstime" not in df:
        raise ValueError("Input must contain obstime.")
    if not fault_types:
        raise ValueError("Choose at least one fault type.")

    data = df.copy().reset_index(drop=True)
    for column in sensor_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    n = len(data)
    if n < 10:
        raise ValueError("At least 10 observations are required.")
    rng = np.random.default_rng(random_state)
    occupied = np.zeros(n, dtype=bool)
    label_type = np.full(n, "normal", dtype=object)
    label_sensor = np.full(n, "", dtype=object)
    records = []
    length = max(2, int(round(n * fraction_per_fault)))
    for fault in fault_types:
        sensor = str(rng.choice(sensor_columns))
        # Magnitude controls spike/drift/noise; for a freeze, persistence is
        # the meaningful intensity, so scale its contiguous duration.
        if fault == "spike":
            segment = 1
        elif fault == "frozen":
            segment = min(max(2, int(round(length * intensity / 3.0))), n)
        else:
            segment = min(length, n)
        candidates = [start for start in range(n-segment+1)
                      if not occupied[start:start+segment].any()
                      and data.loc[start:start+segment-1, sensor].notna().all()]
        if not candidates:
            raise ValueError("Not enough non-overlapping complete rows for all selected faults.")
        start = int(rng.choice(candidates))
        indices = np.arange(start, start+segment)
        values = data.loc[indices, sensor].astype(float).copy()
        spread = float(data[sensor].std(ddof=0))
        if sensor == "wd":
            radians = np.deg2rad(data[sensor].dropna().to_numpy(dtype=float))
            resultant = np.hypot(np.sin(radians).mean(), np.cos(radians).mean())
            spread = float(np.rad2deg(np.sqrt(max(0.0, -2.0 * np.log(max(resultant, 1e-12))))))
        if not np.isfinite(spread) or spread <= 0:
            spread = max(abs(float(data[sensor].median())) * 0.05, 1.0)
        amount = intensity * spread
        if fault == "spike":
            values.iloc[0] += amount
        elif fault == "drift":
            values += np.linspace(amount * 0.15, amount, segment)
        elif fault == "frozen":
            values.iloc[:] = float(values.iloc[0])
        else:
            values += rng.normal(0, amount, segment)
        if sensor == "wd":
            values %= 360.0
        data.loc[indices, sensor] = values.to_numpy()
        occupied[indices] = True
        label_type[indices] = fault
        label_sensor[indices] = sensor
        for i in indices:
            records.append({"row_index": int(i), "obstime": data.loc[i, "obstime"],
                            "synthetic_anomaly": True, "synthetic_fault_type": fault,
                            "synthetic_sensor": sensor})
    labels = pd.DataFrame({"row_index": np.arange(n), "obstime": data.obstime,
                           "synthetic_anomaly": occupied,
                           "synthetic_fault_type": label_type,
                           "synthetic_sensor": label_sensor})
    return data, labels
