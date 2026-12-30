# ChurnSense Feature Drift Monitoring Report

- **Monitoring Timestamp (UTC):** `2026-12-30T20:20:17.422933+00:00`
- **Reference Dataset:** Original Training Split (X_train) (`4507` records)
- **Monitored Dataset:** Held-out Validation Split (X_val - simulated incoming batch) (`1127` records)
- **Features Monitored:** `19`
- **Thresholds:** Warning PSI >= `0.1`, Critical PSI >= `0.25`
- **Overall PSI (Mean):** `0.003359`
- **Overall Drift Status:** **OK**

> **Interpretation Note:** Feature drift measures covariate distribution shift between the reference training data and incoming records. It serves as an early-warning signal and **does not by itself prove model performance degradation**; labelled ground-truth outcomes are required to confirm changes in predictive performance.

## Features Exceeding Thresholds

- **Critical (`>= 0.25`):** None
- **Warning (`>= 0.1`):** None

## Per-Feature Drift Statistics

| Feature | Type | PSI | TVD | Missing (Ref / Cur) | Unseen Categories | Status |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| `gender` | categorical | `0.000109` | `0.005214` | `0.0000 / 0.0000` | None | `ok` |
| `SeniorCitizen` | numeric | `0.000000` | `—` | `1.0000 / 1.0000` | None | `ok` |
| `Partner` | categorical | `0.000248` | `0.007879` | `0.0000 / 0.0000` | None | `ok` |
| `Dependents` | categorical | `0.000365` | `0.008718` | `0.0000 / 0.0000` | None | `ok` |
| `tenure` | numeric | `0.015559` | `—` | `0.0000 / 0.0000` | None | `ok` |
| `PhoneService` | categorical | `0.004114` | `0.018656` | `0.0000 / 0.0000` | None | `ok` |
| `MultipleLines` | categorical | `0.004651` | `0.019871` | `0.0000 / 0.0000` | None | `ok` |
| `InternetService` | categorical | `0.002827` | `0.023813` | `0.0000 / 0.0000` | None | `ok` |
| `OnlineSecurity` | categorical | `0.000061` | `0.003881` | `0.0000 / 0.0000` | None | `ok` |
| `OnlineBackup` | categorical | `0.000159` | `0.006086` | `0.0000 / 0.0000` | None | `ok` |
| `DeviceProtection` | categorical | `0.003038` | `0.024943` | `0.0000 / 0.0000` | None | `ok` |
| `TechSupport` | categorical | `0.000622` | `0.011423` | `0.0000 / 0.0000` | None | `ok` |
| `StreamingTV` | categorical | `0.000677` | `0.012066` | `0.0000 / 0.0000` | None | `ok` |
| `StreamingMovies` | categorical | `0.000756` | `0.012732` | `0.0000 / 0.0000` | None | `ok` |
| `Contract` | categorical | `0.003166` | `0.022581` | `0.0000 / 0.0000` | None | `ok` |
| `PaperlessBilling` | categorical | `0.002302` | `0.023646` | `0.0000 / 0.0000` | None | `ok` |
| `PaymentMethod` | categorical | `0.001664` | `0.015801` | `0.0000 / 0.0000` | None | `ok` |
| `MonthlyCharges` | numeric | `0.013252` | `—` | `0.0000 / 0.0000` | None | `ok` |
| `TotalCharges` | numeric | `0.010243` | `—` | `0.0016 / 0.0009` | None | `ok` |
