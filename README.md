# SVB Fragility Detection: Unsupervised Anomaly Detection on SEC Filing Data

An unsupervised learning pipeline that detects balance-sheet fragility signals for Silicon Valley Bank (SVB) using only publicly filed SEC data — no labels, no hindsight bias baked into the model. The pipeline flags the exact quarters that later proved catastrophic (2022–2023) using features available in real time.

## Motivation

SVB's collapse in March 2023 was driven by a well-known combination of factors: heavy concentration in held-to-maturity (HTM) securities, large unrealized losses as rates rose, and a deposit base vulnerable to runoff. This project asks: could an anomaly detection model, trained only on historical balance-sheet ratios, have flagged SVB's fragility *before* the failure — using nothing but data that was already public in SEC filings?

## Data

- **Source:** SEC EDGAR `companyfacts` API (XBRL), pulled directly for SVB Financial Group (CIK `0000719739`).
- **Filings used:** 10-K and 10-Q filings, spanning roughly 2014–2023.
- **Raw facts extracted:** cash and equivalents, total deposits, AFS securities, HTM securities, loans, equity, and unrealized gain/loss on AFS and HTM portfolios (with fallback tag candidates for each, since XBRL tagging varies across filing years).
- **Processing:** facts are normalized, deduplicated, and collapsed per period (`sum` for loss/unrealized tags, `max` for balance tags), then merged into a single quarterly panel.

## Feature Engineering

From the raw XBRL facts, eight liquidity and solvency ratios are constructed per quarter:

| Feature | Captures |
|---|---|
| `cash_to_deposits` | Liquidity buffer relative to funding base |
| `securities_to_deposits` | Securities portfolio relative to deposits |
| `liquid_assets_to_deposits` | Combined liquid asset coverage |
| `equity_to_assets` | Capital adequacy / leverage |
| `htm_to_equity` | HTM concentration relative to capital |
| `securities_to_assets` | Overall securities concentration |
| `afs_unrealized_to_equity` | AFS mark-to-market risk relative to capital |
| `htm_unrealized_to_equity` | Hidden (unrecognized) HTM losses relative to capital |

## Modeling Approach

1. **Standardization** — all features scaled with `StandardScaler`.
2. **KMeans clustering** — groups quarters into a "normal" regime vs. non-normal regimes based on the feature geometry (PCA-projected below for visualization).
3. **One-Class SVM** — trained on the normal regime to learn a boundary around "typical" bank behavior; produces a continuous anomaly score (`decision_function`) per quarter, with anomalies flagged below the 5th-percentile threshold.
4. **SHAP (KernelExplainer)** — decomposes the One-Class SVM's decision function to identify which ratios drive anomaly scores, adding interpretability to an otherwise black-box boundary.
5. **Stress testing** — the fitted scaler and OC-SVM are reused to score three synthetic shock scenarios applied to the feature set:
   - **Deposit Runoff 25%** — cash-to-deposits scaled down
   - **AFS Loss 50%** — AFS unrealized losses amplified
   - **HTM Loss 10%** — HTM unrealized losses amplified

## Results

### 1. KMeans Clustering (PCA-projected)

![KMeans clustering of quarterly features](k-means.png)

The non-normal cluster (blue) is concentrated almost entirely in **2021 Q2 through 2023 Q4** — i.e., the ratio structure of SVB's balance sheet was already geometrically distinct from its historical norm well before the March 2023 failure, driven by the bank's rapid deposit growth and HTM buildup during the low-rate period.

### 2. One-Class SVM Anomaly Score Over Time

![OCSVM anomaly detection over time](kmeans + svm.png)

The anomaly score stays in a stable band through 2021, then falls off a cliff starting **2021 Q3–Q4**, bottoming out and crossing the 5%-quantile anomaly threshold by **2022**, more than a year ahead of the actual failure. Scores remain below threshold through the flagged 2023 quarters.

### 3. SHAP Feature Importance

![SHAP summary plot](shap-analysis.png)

`htm_to_equity` is by far the dominant driver of the anomaly score, consistent with the known mechanism of SVB's failure: an outsized held-to-maturity portfolio relative to capital. `liquid_assets_to_deposits`, `securities_to_deposits`, and `cash_to_deposits` follow — all liquidity-side signals — with the unrealized-loss ratios (`afs_unrealized_to_equity`, `htm_unrealized_to_equity`) contributing but ranked lower than the raw concentration measures.

### 4. Stress Testing

![Stress test scenario scores](stress-test.png)

Applying deposit-runoff and mark-to-market shocks to the historical feature panel and re-scoring with the frozen OC-SVM shows all three stress scenarios tracking closely together and reproducing the same two fragility episodes as the unstressed model: a sharp dip around **2019** and a severe, sustained breakdown from **2022 onward** — with the 2019 Q1 and 2020 Q2 points also crossing into anomalous territory under stress, suggesting the model is picking up on liquidity fragility patterns that recur across multiple periods, not just the terminal one.

## Key Takeaways

- A fully unsupervised pipeline — with **no knowledge of SVB's eventual failure** — flags fragility starting in **2021–2022**, well ahead of the March 2023 collapse.
- The dominant driver of the anomaly signal is HTM concentration relative to equity, which matches the actual root cause reported in post-mortems of the failure.
- Stress testing confirms the flagged anomalies are not an artifact of a single feature or scenario; shocking deposits, AFS losses, and HTM losses independently reproduces the same fragile periods.

## Tech Stack

`pandas`, `numpy`, `requests`, `scikit-learn` (KMeans, OneClassSVM, StandardScaler, PCA), `shap`, `matplotlib`

## Possible Extensions

- Extend the same pipeline to a peer group of regional banks to test for false positives / specificity.
- Backtest a simple early-warning rule (e.g., "flag if anomaly score crosses threshold for 2 consecutive quarters") against actual bank failure dates across a larger panel.
- Replace One-Class SVM with an Isolation Forest or autoencoder reconstruction-error approach as a robustness check.
