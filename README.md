# Spacecraft Telemetry Anomaly Detection and Uncertainty-Aware Monitoring

An exploratory machine learning project investigating time-series forecasting, residual-based anomaly detection and statistical calibration for spacecraft telemetry, using the **OPS-SAT Anomaly Detection dataset**.

The project explores how predictive models and uncertainty-aware monitoring techniques can support spacecraft health monitoring by identifying deviations from expected system behaviour.

## Motivation

Spacecraft generate continuous streams of telemetry that provide information about the state and behaviour of their subsystems. Detecting unusual behaviour early is important for identifying potential anomalies and supporting reliable mission operations.

The objective of this project is to develop a lightweight and interpretable monitoring pipeline that:

- Learns nominal telemetry behaviour through time-series forecasting.
- Identifies deviations using prediction residuals.
- Calibrates anomaly thresholds using nominal operating data.
- Evaluates detection performance on held-out telemetry segments.
- Investigates the reliability and limitations of the resulting anomaly scores.

The project is intended as an exploratory study of data-driven spacecraft health monitoring and as a foundation for further work involving predictive maintenance, uncertainty quantification and digital twin technologies.

## Dataset

The project uses the OPS-SAT Anomaly Detection dataset.

The initial dataset audit identified:

| Property | Value |
|---|---:|
| Telemetry measurements | 303,493 |
| Telemetry channels | 9 |
| Reconstructed segments | 2,123 |
| Training measurements | 225,178 |
| Test measurements | 78,315 |
| Missing telemetry values | 0 |

Each measurement contains a telemetry channel, timestamp, numerical reading and associated metadata, including segment and anomaly information.

The analysis focuses initially on **CADC0872**, allowing the forecasting and anomaly detection methodology to be investigated on a single telemetry channel before considering extensions to additional channels.

## Methodology

### 1. Data auditing and preprocessing

The initial analysis includes:

- Inspection of dataset structure, data types and missing values.
- Timestamp validation and chronological ordering.
- Reconstruction of continuous telemetry segments.
- Analysis of segment lengths and sampling intervals.
- Inspection of nominal and anomalous segment distributions.
- Separation of model-fitting, calibration and evaluation data.

Special attention is given to maintaining segment-level separation to avoid using observations from the same reconstructed segment across different experimental subsets.

### 2. Autoregressive forecasting

A Ridge regression model with five autoregressive input features, Ridge AR(5), is trained to predict the next telemetry reading from the previous five observations.

The model is fitted using nominal telemetry data.

For each evaluation segment, predictions are generated sequentially and compared against the observed telemetry values.

A persistence forecasting model is also implemented as a baseline for comparison.

### 3. Residual-based anomaly detection

The absolute prediction residual is calculated as:

$$
r_t = |y_t - \hat{y}_t|
$$

where:

- $y_t$ is the observed telemetry reading.
- $\hat{y}_t$ is the predicted telemetry reading.

A segment-level anomaly score is then calculated using the 95th percentile of its absolute prediction residuals:

$$
S_{\mathrm{segment}} = Q_{0.95}(r_1, \ldots, r_n)
$$


This score captures unusually large prediction errors while reducing sensitivity to isolated extreme observations compared with a maximum-residual score.

### 4. Nominal calibration and uncertainty-aware thresholding

Anomaly thresholds are estimated using a separate calibration set containing nominal telemetry segments.

Two nominal coverage targets are investigated:

- 90% nominal coverage.
- 95% nominal coverage.

The calibrated threshold is subsequently applied to held-out test segments.

The objective is to investigate the trade-off between false alarms and anomaly detection sensitivity.

The calibration procedure is inspired by conformal prediction principles. However, the empirical results should not be interpreted as a formal distribution-free guarantee for temporally dependent and variable-length telemetry segments.

### 5. Evaluation and diagnostics

The monitoring approach is evaluated using:

- False alarm rate.
- Anomaly recall.
- Precision.
- F1-score.
- Balanced accuracy.
- Average precision.

The Ridge autoregressive model is compared against a persistence baseline.

Additional diagnostics investigate the influence of segment length on anomaly-score reliability.

## Preliminary Results

The current evaluation uses 81 held-out segments from channel CADC0872, comprising 66 nominal and 15 anomalous segments.

### Ridge AR(5)

| Metric | 90% target | 95% target |
|---|---:|---:|
| False alarm rate | 10.61% | 3.03% |
| Anomaly recall | 80.00% | 80.00% |
| Precision | 63.16% | 85.71% |
| F1-score | 0.7059 | 0.8276 |
| Balanced accuracy | 0.8470 | 0.8848 |
| Average precision | 0.8624 | 0.8624 |

At the 95% nominal coverage target, the model identifies 12 of the 15 anomalous test segments, with two false alarms among the 66 nominal segments.

### Baseline comparison

The persistence baseline achieves an F1-score of 0.4000 at the 90% target and 0.4762 at the 95% target.

The Ridge autoregressive model therefore demonstrates a promising improvement over the baseline on the current evaluation split.

These results are preliminary and should be interpreted in the context of the selected telemetry channel and evaluation protocol.

## Segment-Length Analysis

An important aspect of the investigation is understanding how the number of observations within a telemetry segment affects the reliability of the anomaly score.

The current analysis identified a negative Spearman correlation between nominal segment length and anomaly score:


| Dataset | Spearman correlation | p-value |
|---|---:|---:|
| Calibration nominal segments | -0.687 | $5.17 \times 10^{-7}$ |
| Test nominal segments | -0.569 | $6.07 \times 10^{-7}$ |


These results suggest that shorter segments tend to produce higher or less stable residual quantile estimates, potentially affecting the comparability of anomaly scores across segments.

This motivates further investigation into segment-length-aware calibration, minimum observation requirements and alternative scoring strategies.

## Project Structure

The repository is organised around a sequence of reproducible analysis notebooks.

```text
.
├── notebooks/
│   ├── 00_data_audit.ipynb
│   ├── 01_residual_conformal_monitor.ipynb
│
├── data/raw
│   └── segments.csv
│
├── reports/figures/
│   |── conformal_anomaly_confusion.png
│   |── opssat_representative_telemetry.png
│   |── residual_score_distribution.png
│   |── segment_length_distribution.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

*The notebook and directory names above describe the intended workflow; adjust them to match the actual repository contents.*

## Technologies

- **Python** — main programming language.
- **NumPy** — numerical computing.
- **pandas** — telemetry processing and data manipulation.
- **scikit-learn** — Ridge regression and evaluation metrics.
- **Matplotlib** — visualisation and diagnostic analysis.
- **Jupyter Notebook** — exploratory analysis and experimentation.
- **Git/GitHub** — version control and project management.

## Limitations and Future Work

The current implementation is a first-stage investigation rather than a complete spacecraft health monitoring system.

Several aspects deserve further research:

1. **Segment-length-aware calibration:** Investigate how variable observation counts affect residual quantiles and anomaly thresholds.

2. **Alternative forecasting models:** Explore additional statistical and machine learning approaches for capturing nonlinear and changing telemetry behaviour.

3. **Multichannel analysis:** Extend the investigation to multiple telemetry channels and explore whether correlations between channels improve anomaly detection.

4. **Temporal dependence and calibration:** Investigate calibration strategies that better account for temporal dependence and changes in operating conditions.

5. **Uncertainty quantification:** Explore more robust uncertainty-aware prediction and anomaly scoring methods.

6. **Digital twin integration:** Investigate how telemetry-based monitoring could complement simulation models and digital twins, supporting anomaly diagnosis and prediction of subsystem behaviour.

## Scope

This project is an independent educational and research-oriented investigation using a publicly available spacecraft telemetry dataset. It does not represent an operational ESA monitoring system and has not been validated for real-time spacecraft operations.

---

**Author:** Aimar Murua Poza  
**MSc Mathematics in Data Science — Technical University of Munich**
