# Lending Club Application Scorecard (Consumer PD Model)

🔗 **[Live Interactive Dashboard](https://lending-clubcredit-7vv7e7xbtwymfffiqhg5jn.streamlit.app/)**

An interpretable, bank-grade **Probability of Default (PD) Application Scorecard** built on **618,584 matured 36-month Lending Club consumer loans (2007–2015)**. Designed around regulatory model-risk standards (SR 11-7), the pipeline combines **DuckDB SQL** cohort filtering, manual monotonic **Weight of Evidence (WoE)** binning, **Statsmodels** logistic regression, **PDO points scaling**, **Out-of-Time (OOT) validation**, an **Excel approval cut-off policy**, and a **live Streamlit scoring application**.

---

## Executive Summary & Key Results

| Project Dimension | Methodology & Verified Result |
| :--- | :--- |
| **Data Universe & Target** | **618,584** matured 36-month loans (2007–2015) filtered from 2.26M raw records (`Bad = Charged Off / Default`, `Good = Fully Paid`) |
| **Chronological OOT Split** | **DEV (2007–2013):** 172,988 loans (12.43% bad rate) \| **OOT (2014–2015):** 445,596 loans (14.46% bad rate) |
| **Feature Selection** | 19 candidates binned via Manual Monotonic WoE (cross-checked with `optbinning`); 11 passed `IV >= 0.02`; 1 dropped for multicollinearity (`closed_acc`, `VIF = 3.59`) $\rightarrow$ **10 final variables** |
| **Model & Diagnostics** | `Statsmodels` Logit on WoE (`p < 0.005` for all features, all `VIF < 2.4`, strictly negative $\beta$ signs confirming monotonic risk) |
| **Points Scaling Rule** | Target Score = **600** at 50:1 Good/Bad odds, **PDO = 20** (`Factor = 28.85`, `Offset = 487.12`, `Base Points = 544`) |
| **Discrimination Power** | **DEV:** AUC `0.6645`, Gini `0.3289`, KS `23.90%` \| **OOT:** AUC `0.6724`, Gini `0.3448` (Points Gini `0.3436`), KS `25.10%` |
| **Population Stability** | **Score PSI (DEV vs. OOT):** `0.0205` (Green / Stable `< 0.10`); **Top Feature CSI:** `int_rate = 0.1361` (Amber / Monitor) |
| **Credit Policy Cut-Off** | **Approve `Score >= 535`:** **79.95%** approval rate; lowers OOT portfolio bad rate from **14.46% to 11.59%** (**-2.88 pp**, avoiding **35.96%** of defaults) |

---

## Methodology & Pipeline Architecture

### 1. Data Hygiene, Right-Censoring Guard & Leakage Prevention (`DuckDB SQL`)
* **Eliminating Right-Censoring:** Loans originated after 2015 had not completed their 36-month maturity window by the dataset cutoff (end of 2018). Restricting the universe to 2007–2015 36-month loans prevents unseasoned `Current` loans from artificially depressing default rates.
* **Zero Post-Origination Leakage:** Stripped all post-disbursement variables (`total_pymnt`, `recoveries`, `out_prncp`, `last_fico_range_*`, `hardship_*`) so the scorecard relies strictly on point-of-application inputs.
* **Schema-Change Drift Control:** Profiled non-null rates across DEV vs. OOT to exclude bureau fields introduced mid-2012 or late-2015, avoiding artificial Population Stability Index (PSI) drift.

### 2. Monotonic WoE Binning & Feature Selection
Every candidate feature was transformed using a custom fine-to-coarse monotonic binning engine (handling missing values separately and merging adjacent quantile bins until default rates moved strictly monotonically), then benchmarked against the `optbinning` constraint-programming solver.

| Final Feature | Manual Bins | Manual IV | OptBinning IV | Logit $\beta$ | $p$-Value | VIF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `int_rate` | 8 | 0.2423 | 0.2557 | -0.6503 | `< 1e-170` | 2.33 |
| `fico_mid` | 8 | 0.1367 | 0.1432 | -0.2750 | `2.08e-19` | 2.36 |
| `annual_inc` | 8 | 0.0883 | 0.0924 | -0.6212 | `< 1e-100` | 1.34 |
| `loan_to_income` | 8 | 0.0444 | 0.0461 | -0.6068 | `9.33e-59` | 1.20 |
| `dti` | 8 | 0.0383 | 0.0398 | -0.4109 | `5.61e-25` | 1.13 |
| `revol_util` | 9 | 0.0376 | 0.0396 | -0.1332 | `4.83e-03` | 1.54 |
| `inq_last_6mths` | 4 | 0.0311 | 0.0311 | -0.7693 | `1.44e-66` | 1.14 |
| `home_ownership_clean` | 3 | 0.0294 | 0.0294 | -0.2426 | `2.21e-07` | 1.16 |
| `purpose` | 5 | 0.0290 | 0.0272 | -0.7983 | `6.22e-71` | 1.05 |
| `open_to_total_acc` | 6 | 0.0214 | 0.0227 | -0.3415 | `5.16e-11` | 1.09 |

> **Borrower-Only Ablation Check:** Removing Lending Club's assigned `int_rate` (9 pure borrower/bureau features) yields a DEV Gini of `0.3078` and OOT Gini of `0.2963`, confirming strong standalone borrower discrimination with zero leakage.

### 3. Points Scaling & Credit Policy Cut-Offs (`MS Excel`)
Log-odds from the logistic regression were mapped linearly to a production points table ($\text{Base} = 544$, $\text{PDO} = 20$) where every **+20 points cuts default odds in half**:

| Score Cut-Off (`>=`) | Approved Loans | Approval Rate | Approved Bad Rate | Rejected Bad Rate | Bad Rate Reduction | Defaults Avoided |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **525** | 411,602 | 92.37% | 13.18% | 30.01% | -1.28 pp | 15.83% |
| **530** | 388,037 | 87.08% | 12.47% | 27.92% | -2.00 pp | 24.94% |
| **535 (Recommended)** | **356,261** | **79.95%** | **11.59%** | **25.94%** | **-2.88 pp** | **35.96%** |
| **540 (Conservative)** | 318,228 | 71.42% | 10.62% | 24.05% | -3.84 pp | 47.54% |
| **545** | 275,455 | 61.82% | 9.59% | 22.35% | -4.87 pp | 59.02% |

---

## Validation & Governance Findings (SR 11-7 Mindset)

1. **Out-of-Time Rank Ordering:** Discrimination improved slightly on unseen 2014–2015 vintages (`OOT Gini = 0.3448`, `KS = 25.10%`), with integer points rounding preserving 99.6% of model Gini (`0.3436`).
2. **Decile Calibration & Intercept Recalibration:** OOT actual default rates decrease monotonically from **29.06%** in Decile 1 down to **3.77%** in Decile 10. Because macro baseline defaults rose from 12.43% (DEV) to 14.46% (OOT), predicted PDs sat 1–4 pp below actuals in riskier deciles—indicating that an **intercept recalibration** (rather than full redevelopment) is sufficient in production.
3. **Stability Monitoring (PSI & CSI):** Overall Score PSI (`0.0205`) remained well within the green threshold (`< 0.10`), while variable-level Characteristic Stability Index (CSI) isolated `int_rate` (`0.1361`) as the primary driver of shift due to Lending Club pricing adjustments in 2014–2015.

---

## Interactive Scorecard Dashboard

Explore the **[Live Interactive Dashboard](https://lending-clubcredit-7vv7e7xbtwymfffiqhg5jn.streamlit.app/)** directly in your browser to input borrower application attributes (FICO score, annual income, loan amount, DTI, interest rate, revolving utilization, inquiries, and loan purpose) and inspect real-time attribute-wise credit score points, default probability (PD), model validation metrics, and automated approval cut-off decisions (`Score >= 535`).

### Run Locally
```bash
# 1. Clone the repository
git clone [https://github.com/anacondalang05/lending-club_credit.git](https://github.com/anacondalang05/lending-club_credit.git)
cd lending-club_credit

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit app
streamlit run app.py
