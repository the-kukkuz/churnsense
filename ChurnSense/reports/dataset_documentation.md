# ChurnSense Dataset Documentation

## Original Dataset Source

**Dataset:** IBM Telco Customer Churn Dataset  
**Source:** Kaggle  
**Original Source:** IBM Customer Analytics Data Bowl 2020  
**License:** Please refer to Kaggle's dataset terms for licensing information.

**Download Date:** Dataset acquired for ChurnSense project analysis

---

## Target Variable

**`churn`**
- **Type:** Categorical
- **Values:** "Yes" or "No"
- **Description:** Indicates whether the customer terminated their service with the company
- **Class distribution:** Typically imbalanced (more non-churners than churners)

---

## Data Types

Column data types:
- `customer_id`: string/object
- `gender`: string/object
- `senior_citizen`: int64 (binary: 0/1)
- `partner`: string/object
- `dependents`: string/object
- `tenure`: float64
- `phone_service`: string/object
- `multiple_lines`: string/object
- `internet_service`: string/object
- `online_security`: string/object
- `online_backup`: string/object
- `device_protection`: string/object
- `tech_support`: string/object
- `streaming_tv`: string/object
- `streaming_movies`: string/object
- `contract`: string/object
- `paperless_billing`: string/object
- `payment_method`: string/object
- `monthly_charges`: float64
- `total_charges`: float64
- `churn`: string/object

---

## Missing Values

**Known issue:** The `total_charges` column contains missing values (empty strings) for some rows. This is because:
- New customers may not have accumulated total charges yet
- The column was originally designed without a NaN placeholder

**Handling approach:**
- Missing values in `total_charges` should be investigated
- Typically imputed using median or filled with "0" with appropriate flagging
- Should NOT be silently removed without documentation

---

## Data Quality Issues

1. **`total_charges` missing values:** Empty strings need to be converted to NaN and handled appropriately
2. **`multiple_lines` column:** Contains "No phone service" as a valid category (not a missing value)
3. **`internet_service` column:** Affects which other columns have "No internet service" as a valid category
4. **`senior_citizen`:** Binary numeric variable (0/1), ensure proper interpretation

---

## Known Limitations

1. **Dataset age:** May not reflect current telecom market conditions
2. **Feature engineering required:** Many categorical variables need encoding for ML models
3. **Imbalanced classes:** Churn rate is typically lower than non-churn, requiring careful handling
4. **No geographic information:** Location data not included
5. **No customer feedback:** Qualitative feedback not included
6. **Monthly charges may have outliers:** Some customers have very high monthly charges

---

## Next Steps - Preprocessing Actions

Before model training, the following actions are required:

1. Handle missing values in `total_charges` column
2. Encode categorical variables using one-hot encoding or label encoding
3. Create feature engineering (tenure categories, charge ratios, etc.)
4. Remove or transform identifier columns (`customer_id`) - not useful as predictive features
5. Handle "No internet service" and "No phone service" categories appropriately
6. Check for and handle outliers in `monthly_charges` and `total_charges`
7. Balance classes if using algorithms sensitive to imbalance (SMOTE, class weights) - to be done in next stage

- **Number of rows:** 7,032
- **Number of columns:** 21
- **Format:** CSV

---

## Feature Descriptions

| Column Name | Description | Type |
|-------------|-------------|------|
| `customer_id` | Unique customer identifier | Identifier |
| `gender` | Customer gender | Categorical |
| `senior_citizen` | Whether customer is a senior citizen (0/1) | Numerical (binary) |
| `partner` | Whether customer has a partner (Yes/No) | Categorical |
| `dependents` | Whether customer has dependents (Yes/No) | Categorical |
| `tenure` | Number of months the customer has stayed with the company | Numerical |
| `phone_service` | Whether the customer has phone service (Yes/No) | Categorical |
| `multiple_lines` | Whether the customer has multiple lines (Yes/No/No phone service) | Categorical |
| `internet_service` | Type of internet service (DSL, Fiber optic, No) | Categorical |
| `online_security` | Whether the customer has online security (Yes/No/No internet service) | Categorical |
| `online_backup` | Whether the customer has online backup (Yes/No/No internet service) | Categorical |
| `device_protection` | Whether the customer has device protection (Yes/No/No internet service) | Categorical |
| `tech_support` | Whether the customer has tech support (Yes/No/No internet service) | Categorical |
| `streaming_tv` | Whether the customer has streaming TV (Yes/No/No internet service) | Categorical |
| `streaming_movies` | Whether the customer has streaming movies (Yes/No/No internet service) | Categorical |
| `contract` | Contract type (Month-to-month, One year, Two year) | Categorical |
| `paperless_billing` | Whether the customer has paperless billing (Yes/No) | Categorical |
| `payment_method` | Payment method (Electronic check, Mailed check, Bank transfer, Credit card) | Categorical |
| `monthly_charges` | The amount charged to the customer monthly (numeric) | Numerical |
| `total_charges` | The total amount charged to the customer (numeric) | Numerical |
| `churn` | Whether the customer churned (Yes/No) | Categorical (Target) |