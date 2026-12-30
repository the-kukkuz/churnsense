# ChurnSense Validation Model Comparison & Selection

**Dataset Split:** Validation (`1,127` rows; held-out test set untouched)  
**Positive Class:** `1` (Churn)  
**Random Seed:** `42`  
**Sources:** `reports/validation_evaluation.json` and `artifacts/model_config.pkl`

---

## 1. Model Comparison Table

> **Note on Available Metrics:** During Phase 4 training, only the winning pipeline (`gradient_boosting`) was persisted to `artifacts/model.pkl`. Full validation metrics and confusion matrices from `reports/validation_evaluation.json` are therefore available for `gradient_boosting`, while `logistic_regression` and `random_forest` are compared using their recorded Phase 4 5-fold CV ROC-AUC, Validation ROC-AUC, and Validation Churn F1 from `artifacts/model_config.pkl` (no models were retrained).

| Model | 5-Fold CV ROC-AUC | Val ROC-AUC | Precision (Churn) | Recall (Churn) | F1 (Churn) | Macro F1 | Weighted F1 | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting** | `0.8438` | **`0.8522`** | `0.7150` | `0.4950` | `0.5850` | `0.7324` | `0.8016` | `0.8137` |
| **Logistic Regression** | `0.8437` | `0.8484` | N/A *(not persisted)* | N/A *(not persisted)* | **`0.6229`** | N/A *(not persisted)* | N/A *(not persisted)* | N/A *(not persisted)* |
| **Random Forest** | `0.8438` | `0.8477` | N/A *(not persisted)* | N/A *(not persisted)* | `0.4935` | N/A *(not persisted)* | N/A *(not persisted)* | N/A *(not persisted)* |

### Key Metric Observations
- **ROC-AUC:** `gradient_boosting` achieved the highest Validation ROC-AUC (`0.8522`) and tied/edged out the highest 5-fold CV ROC-AUC (`0.8438`), indicating the strongest overall probability ranking between churners and non-churners across all classification thresholds.
- **Precision vs. Recall (`gradient_boosting`):** At the default `0.5` threshold, precision on churners is solid (`0.7150`), while recall is moderate (`0.4950`), meaning roughly half of actual churners are flagged.
- **F1 Metrics:** `gradient_boosting` records `0.5850` Churn F1, `0.7324` Macro F1, and `0.8016` Weighted F1. At the default threshold, `logistic_regression` achieved a higher Churn F1 (`0.6229`), whereas `random_forest` trailed (`0.4935`).

---

## 2. False-Positive & False-Negative Trade-Offs

For `gradient_boosting` on the `1,127` validation records (`299` actual churners, `828` non-churners):

| | Predicted: No Churn (`0`) | Predicted: Churn (`1`) |
| :--- | :---: | :---: |
| **Actual: No Churn (`0`)** | `769` (True Negative) | `59` (False Positive) |
| **Actual: Churn (`1`)** | `151` (False Negative) | `148` (True Positive) |

- **False Positives (`59` customers, `7.1%` of non-churners):** Customers predicted to churn who would have stayed. Business impact is the **cost of unnecessary retention outreach** (e.g., discounts, promotional credits, or support calls). Because precision is `0.7150`, most flagged customers are genuinely at risk.
- **False Negatives (`151` customers, `50.5%` of actual churners):** Customers who actually churned but were missed by the model. Business impact is **lost recurring revenue and customer lifetime value**, plus higher future acquisition cost to replace them.
- **Business Trade-Off:** In telecom churn, missing a churner (FN) is typically more costly than sending a low-cost retention offer to a loyal customer (FP). Because `gradient_boosting` has the highest ROC-AUC (`0.8522`), its predicted probabilities provide the best ranking; in a later threshold-tuning step, the decision threshold can be lowered below `0.5` to trade some precision for higher recall.

---

## 3. Model Selection & Reasoning

**Selected Model:** `gradient_boosting`

### Selection Criteria (Not Accuracy Alone)
1. **Best Discrimination (`ROC-AUC`):** `gradient_boosting` leads on Validation ROC-AUC (`0.8522` vs. `0.8484` for Logistic Regression and `0.8477` for Random Forest) and 5-fold CV ROC-AUC (`0.8438`). ROC-AUC measures ranking quality across all thresholds, which is critical for imbalanced churn (`26.54%` positive) and threshold-based retention targeting.
2. **Balanced Class Performance:** Macro F1 (`0.7324`) and Precision (`0.7150`) show reliable separation without excessive false alarms (`59` FPs out of `828` non-churners).
3. **Production Readiness:** The complete preprocessing + model pipeline is already serialized and verified, supporting probability-based scoring (`churn_probability`) for flexible retention campaigns.

*(Note: If the business strictly requires a `0.5` threshold without threshold tuning and prioritizes default-threshold Churn F1 over ROC-AUC, `logistic_regression` with `0.6229` F1 is a strong runner-up worth persisting in future training runs.)*

---

## 4. Selected Model Information

- **Model Name:** `gradient_boosting` (`GradientBoostingClassifier`)
- **Selected Hyperparameters:**
  - `classifier__learning_rate`: `0.05`
  - `classifier__max_depth`: `3`
  - `classifier__n_estimators`: `100`
- **Primary Selection Metric:** Validation `roc_auc` = `0.8522` (5-fold CV `roc_auc` = `0.8438`)
- **Persisted Artifacts:**
  - Full Preprocessing + Model Pipeline: `artifacts/model.pkl`
  - Best Estimator: `artifacts/best_estimator.pkl`
  - Model Configuration: `artifacts/model_config.pkl`
  - Selected Hyperparameters: `artifacts/selected_hyperparameters.pkl`
  - Validation Evaluation Report: `reports/validation_evaluation.json`

---

## 5. Final Held-Out Test Evaluation

> **Protocol:** Evaluated **once** on the untouched held-out test split (`1,409` rows, `20%` stratified) using the already-persisted `gradient_boosting` pipeline (`artifacts/model.pkl`). No retraining, hyperparameter tuning, or model selection changes were performed.

**Source:** `reports/final_test_evaluation.json`

### Test Performance Metrics (`gradient_boosting`)
| Metric | Test Value | Validation Value *(for reference)* |
| :--- | :---: | :---: |
| Accuracy | `0.7991` | `0.8137` |
| Precision (Churn) | `0.6655` | `0.7150` |
| Recall (Churn) | `0.4893` | `0.4950` |
| F1 (Churn) | `0.5639` | `0.5850` |
| Macro F1 | `0.7167` | `0.7324` |
| Weighted F1 | `0.7884` | `0.8016` |
| ROC-AUC | `0.8444` | `0.8522` |
| PRC-AUC | `0.6587` | `0.6696` |

### Test Confusion Matrix (`1,409` rows: `1,035` No Churn, `374` Churn)
| | Predicted: No Churn (`0`) | Predicted: Churn (`1`) |
| :--- | :---: | :---: |
| **Actual: No Churn (`0`)** | `943` (TN) | `92` (FP) |
| **Actual: Churn (`1`)** | `191` (FN) | `183` (TP) |

### Inference Latency & Model Size
- **Saved Pipeline Size (`artifacts/model.pkl`):** `149,549` bytes (`146.04 KB`)
- **Single-Customer Inference Latency (`100` runs):**
  - Mean: `16.50 ms`
  - Median (p50): `17.53 ms`
  - p95: `21.03 ms`
- **Batch Inference Latency (`10` runs, batch size = `1,409` rows):**
  - Mean: `41.56 ms` (`0.0295 ms` per customer)
  - Median (p50): `41.22 ms`
  - p95: `44.12 ms`

### Measurement Methodology
1. **Test Split Isolation:** `split_train_val_test` (`random_state=42`, `test_size=0.2`, stratified on `Churn`) carved out the `1,409`-row test set before any training/validation work; `evaluate_final_test()` in `src/models/evaluate.py` loaded `artifacts/model.pkl` via `joblib` and scored `X_test`, `y_test` without refitting.
2. **Latency Benchmarking:** Executed via `time.perf_counter()` on the complete preprocessing + classifier pipeline (`predict_proba` + `predict`) after `5` single-row warm-up calls and `1` full-batch warm-up call.
3. **Model Size:** Measured directly from filesystem size (`Path.stat().st_size`) of `artifacts/model.pkl`.

