# Data provenance

**File:** `raw/Telco-Customer-Churn.csv` (7,043 rows x 21 columns, 970,457 bytes)

**Source:** IBM sample dataset "Telco Customer Churn", distributed in the public repository
<https://github.com/IBM/telco-customer-churn-on-icp4d> (file `data/Telco-Customer-Churn.csv`,
retrieved from commit `d5371f5d83a446ad5673cbcca3b814b926491f8a`).
It describes customers of a fictional telecommunications company and whether they left in the last month.

**License:** the source repository is released under the Apache License 2.0.

**SHA-256:** `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`

`python scripts/download_data.py` re-downloads the file and verifies this checksum.

| Column group | Columns |
|---|---|
| Identifier | `customerID` (not used as a feature) |
| Demographics | `gender` (excluded from modelling), `SeniorCitizen`, `Partner`, `Dependents` |
| Account | `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |
| Services | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| Target | `Churn` (Yes/No -> 1/0) |

Known quality issues (handled in `src/churn/data.py`): 11 blank `TotalCharges` values, all customers with `tenure = 0`;
no duplicates; no other missing values.
