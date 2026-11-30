# AWS Guardian

Flask based monitoring and analysis for the Bharati automatic weather station dataset. The application presents source readings, screening flags, saved detector results, heuristic sensor health, and controlled synthetic fault evaluation.

## Data and interpretation

The source file is `iig_bharati.csv` with `obstime`, `tempr`, `ap`, `ws`, `wd`, and `rh`. The repository does not include authoritative measurement-unit documentation. Values are preserved as recorded; the UI does not rescale them. In particular, humidity values near `0.01` require source investigation before they are interpreted as percentages. Wind direction is circular and model features use sine/cosine encoding.

There are no verified sensor-failure labels or maintenance records. Detector outputs are statistical screening indicators. Health scores are transparent heuristics, not calibrated failure probabilities. Synthetic evaluation measures only the injected scenarios and must not be described as real-world failure accuracy.

## Install and start

Use Python 3.10 or later in the project folder:

```powershell
python -m pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>. Plotly charts use the Plotly CDN and need network access in the browser.

## Analysis workflow

The numbered scripts remain available for exploratory analysis and artifact generation. Run them in order when rebuilding the saved models:

```powershell
python 01_data_understanding.py
python 02_data_quality.py
python 03_preprocessing.py
python 04_time_series_analysis.py
python 05_rule_based_detection.py
python 06_isolation_forest.py
python 07_autoencoder.py
python 08_evidence_fusion.py
python 09_model_evaluation.py
```

The preprocessing stage makes chronological 70/15/15 splits and fits the scaler on training observations only. Isolation Forest uses the 99th percentile of validation anomaly scores, and the autoencoder uses the 99th percentile of validation reconstruction errors. These thresholds do not use test labels. Do not use the test set to tune them.

The web app can show real source data even when optional detector artifacts are unavailable. The model-validation page has been removed from the interface. The optional synthetic evaluation script (`09_model_evaluation.py`) remains available for command-line experiments when its required artifacts are present.

## Application sections

- Overview and recent sensor trends
- Dataset records, schema, descriptive statistics, and correlations
- Data quality and timestamp gap review
- Preprocessing split and artifact summary
- Sensor time series and rolling statistics
- Saved rule, Isolation Forest, and autoencoder results
- Hybrid detector evidence and agreement
- Heuristic sensor health history
- Observation-level stored evidence
- CSV downloads for dataset, anomalies, quality, and health

## API

The frontend uses `/api/health`, `/api/dashboard`, `/api/dataset/summary`, `/api/dataset/records`, `/api/data-quality`, `/api/preprocessing`, `/api/time-series`, `/api/anomalies`, `/api/anomalies/<timestamp>`, `/api/hybrid`, and `/api/sensor-health`. CSV reports are available under `/api/reports/export/<report_type>`.

The application reports unavailable artifacts as unavailable instead of presenting placeholder metrics as results. API errors do not return local paths or Python tracebacks.
