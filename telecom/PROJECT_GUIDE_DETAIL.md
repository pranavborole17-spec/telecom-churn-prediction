# Telecom Churn Prediction & Retention Proposal: Full Project Guide

> **Audience:** new contributors and anyone preparing to explain this project in an interview.
> **Rule for this document:** every number comes from the notebook's real output (`notebooks/notebook.ipynb`). Where the original slides disagree, that is called out in [Section 9](#9-known-issues-and-corrections).

---

## 1. What is this project?

A **proof-of-concept (PoC)** for a fictional telecom company, "Company A". It started as the GCI World final assignment: act as a junior consultant, explore a 100,000-customer dataset, build a machine-learning model, and turn the findings into a **business proposal with a quantified impact**.

| Item | Answer |
| --- | --- |
| Domain | Telecommunications, customer analytics |
| ML field | Supervised learning, binary classification, tabular data |
| Using or developing ML? | **Applying** existing ML (XGBoost) to a business problem. No new algorithm was invented. |
| Business question | Which high-value customers are about to leave, and is a retention offer worth the cost? |
| Output | (1) Churn probability per customer, (2) a targeting rule, (3) a projected ROI under stated assumptions |

**One-line description:** A telecom churn-prediction proof-of-concept that uses an XGBoost classifier on 100,000 customer records to identify high-value customers at risk of leaving and proposes a targeted retention program with a projected ROI.

## 2. Why does it exist? (the motivation)

- **Churn** = a customer cancels the service. In this dataset, `churn = 1` means the customer left **31–60 days after the observation date**.
- Winning a new customer typically costs several times more than keeping one, and telecom is a mature market with little organic growth.
- A retention offer costs money, so it should go to customers who are (a) likely to leave and (b) valuable. That is the role of the model.

**Analogy:** a hospital triage nurse. Customers are patients, equipment age and tenure are vital signs, the retention offer is the treatment. Treatment is expensive, so you don't give it to everyone.

## 3. Foundations you need (explained from zero)

### 3.1 Supervised learning

You show the model past examples **with known outcomes** and it learns a pattern, then predicts outcomes for new examples.

- **Features (X):** the input columns (tenure, equipment age, minutes used, ...).
- **Label / target (y):** what we predict (`churn`: 0 = stayed, 1 = left).
- **Classification:** the answer is a category. Ours is binary (stay / leave).

### 3.2 Train / test split

Keep part of the data hidden while training, then grade the model on it. This simulates "new customers". We used **70% train / 30% test** (70,000 / 30,000), `random_state=42` for reproducibility and `stratify=y` so both parts keep the same churn ratio.

### 3.3 Decision trees → boosting → XGBoost

- A **decision tree** asks yes/no questions ("equipment older than 400 days?") and ends in a prediction.
- **Boosting** builds many small trees one after another; each new tree focuses on the mistakes of the previous ones.
- **XGBoost** is a fast, well-regularised implementation of gradient-boosted trees. Reasons it fits here: handles mixed numeric data, needs no scaling, tolerates missing values and outliers, gives feature importances, and is a standard strong baseline for tabular data.
- **Hyperparameters we set:** `n_estimators=300` (trees), `learning_rate=0.05` (how much each tree contributes), `max_depth=6` (tree complexity), `eval_metric='logloss'`.
- **Loss function:** log-loss measures how far predicted probabilities are from the truth (confident wrong answers are punished hard). The optimiser (gradient descent on the loss) adds trees that reduce it.

### 3.4 Overfitting vs underfitting

- **Overfitting:** memorises training data, does badly on new data (train score ≫ test score).
- **Underfitting:** too simple to capture the pattern.
- We did **not** report training accuracy or use cross-validation, so we cannot show how much overfitting there is. That is a gap (see Section 10).

### 3.5 Metrics (with a toy example)

Say a model predicts on 100 customers: 40 actual churners, 60 stayers. It flags 50 as churn, of which 30 are right.

| Term | Meaning | Toy value |
| --- | --- | --- |
| TP | flagged churn, really churned | 30 |
| FP | flagged churn, actually stayed | 20 |
| FN | missed churner | 10 |
| TN | correctly said stay | 40 |
| **Accuracy** | (TP+TN)/all | 70% |
| **Precision** | TP/(TP+FP): of those flagged, how many were real | 60% |
| **Recall** | TP/(TP+FN): of real churners, how many we caught | 75% |
| **F1** | harmonic mean of precision and recall | 66.7% |
| **AUC-ROC** | chance that a random churner is ranked above a random stayer. 0.5 = coin flip, 1.0 = perfect | n/a |

**Business meaning:** low precision → wasted offers; low recall → customers lost that we never contacted.
**Why accuracy is OK *here*:** classes are ~50/50, so guessing scores ~50%. In real telecom (5–10% churn) accuracy would be misleading.

### 3.6 Feature importance (gain)

Shows how much each feature improved the trees' splits on average. It says what the model *used*, not what *causes* churn.

## 4. Dataset

Two files (not included in this repo, the course data is private):

| File | Shape | Contents |
| --- | --- | --- |
| `Client.csv` | 100,000 × 50 | tenure, handset/equipment, demographics, credit class, lifetime totals |
| `Record.csv` | 100,000 × 51 | recent mean usage, revenue, call quality, customer-care calls, **`churn`** |
| merged on `Customer_ID` | **100,000 × 100** | 69 float, 10 int, 21 text columns |

Key facts measured in the notebook:

- **Class balance:** 50,438 stayed (50.4%), 49,562 churned (49.6%). Unusually balanced; the tutorial itself notes real telecom churn is typically 5–10%, so the data was likely sampled to balance it.
- **Equipment age (`eqpdays`):** mean 363.3 days for stayers vs 421.1 days for churners.
- **High-value segment:** top 25% by `rev_Mean` (≥ **$70.75**/month) = 24,913 customers. Their churn rate is **48.6%** vs **49.9%** for everyone else, so high-value customers do **not** churn more here; they matter because each is worth more.
- **Missing values:** present in several columns (the notebook plots the top 20). They were left as is, because XGBoost handles NaN natively.
- **Column dictionary:** see `ENG_Company__A__Dataset_Overview.docx` (e.g. `custcare_Mean` = mean customer-care calls, `eqpdays` = handset age in days, `months` = months in service, `rev_Mean` = mean monthly revenue).

## 5. Architecture / pipeline

```text
Client.csv ─┐
            ├─ merge on Customer_ID ─► EDA ─► feature engineering ─► encode text columns
Record.csv ─┘                                                              │
                                                                           ▼
 business case ◄─ target top-risk HV customers ◄─ churn probability ◄─ XGBoost ◄─ 70/30 stratified split
```

## 6. Code walkthrough (`notebooks/notebook.ipynb`)

| Step | What it does | Why | If removed |
| --- | --- | --- | --- |
| Imports + `warnings.filterwarnings('ignore')` | load libraries, hide warnings | cleaner output | harmless, but hides real warnings; avoid in production |
| `find_data_folder()` | searches Drive / cwd for both CSVs | works on Colab and locally | file-not-found errors |
| `record.merge(client, on='Customer_ID')` | joins the two tables 1:1 | features are split over two files | only half the features |
| EDA cell | missing values, churn balance, `eqpdays` histogram, high-value churn | find where the problem is | no evidence for the proposal |
| Feature engineering | `equipment_age_ratio = eqpdays/(months*30+1)`, `revenue_per_month = rev_Mean/(months+1)`, `care_intensity = custcare_Mean/(months+1)` | relative measures can carry more signal than raw ones | model has only raw columns |
| `drop_Mean` handling | the code looked for a `drop_Mean` column, found `None`, and **silently skipped** the drop-rate feature | (bug, see §9) | n/a |
| Drop `Customer_ID` | an ID has no predictive meaning | avoid noise/leakage-like memorisation | model could learn IDs |
| `LabelEncoder` on 21 text columns | text → integers | XGBoost needs numbers | crash on strings |
| `train_test_split(test_size=0.3, stratify=y, random_state=42)` | 70k train / 30k test | honest evaluation | no way to measure generalisation |
| `XGBClassifier(...).fit` | trains 300 trees | the model | n/a |
| `predict` / `predict_proba` | class (threshold 0.5) / probability | probabilities enable ranking | no ranking for targeting |
| Metrics cell | accuracy, AUC, classification report, confusion matrix | measure quality | no evidence |
| High-value metrics | metrics on test customers with `rev_Mean ≥ $70.75` | the proposal targets this segment | can't judge segment performance |
| Business-impact cell | arithmetic projection from assumptions | turns model into dollars | no business case |

## 7. Real results (from the notebook output)

| Metric (test set, 30,000 customers) | Value |
| --- | --- |
| Model | XGBoost Classifier |
| **Accuracy** | **0.6379** (baseline guess ≈ 0.50) |
| **AUC-ROC** | **0.6937** |
| Churned class precision / recall / F1 | 0.63 / 0.65 / 0.64 |
| High-value subset (7,483 customers): churn rate | 48.78% |
| High-value precision / recall | **61.27% / 59.12%** |

**Top features (gain):** `eqpdays` 0.056, `months` 0.037, `refurb_new` 0.028, `mou_Mean` 0.020, `hnd_price` 0.019, `infobase` 0.016, `uniqsubs` 0.016, `totmrc_Mean` 0.015, `change_mou` 0.015, `asl_flag` 0.015.

## Honest interpretation

- The model beats random guessing by ~14 points. It has **real but modest** signal.
- Importances are small and flat, which is consistent with a weak model. No single feature dominates.
- Equipment age is the most useful actionable lever (a company can offer upgrades). Tenure and demographics are not actionable.

## 8. The business case

Projection in the notebook (assumptions, **not** measurements): target 3,750 high-risk high-value customers; 60% of at-risk ones accept; 50% of acceptors are saved; $85/month revenue; $300 retention cost; $50 outreach cost.

With the notebook's hard-coded 77% precision → 866 customers saved → net benefit ≈ **$436K**, ROI ≈ **97.5%**.

**This number is fragile.** See the corrections below.

## 9. Known issues and corrections

Compare the original slide deck (`report.pdf`) with the notebook outputs:

| # | Issue | Slides said | Reality |
| --- | --- | --- | --- |
| 1 | Accuracy | 79.2% | **63.79%** (notebook) |
| 2 | AUC-ROC | 0.85 | **0.694** |
| 3 | High-value churn rate | 52.3% | **48.6%** |
| 4 | Confusion matrix | 12,450 / 3,050 / 2,680 / 11,820 → implies 80.9% accuracy, not even 79.2% | internally inconsistent and not from the notebook |
| 5 | Tenure < 12 months churn | 71% | ≈47% in `churn_drivers.png` |
| 6 | 4+ care calls churn | 68% | the chart shows churn *falling* slightly with more calls (≈51% → 44%) |
| 7 | Top features | `care_Mean` #3, `credit_Mean`, `hnd_webcap` | `refurb_new`, `mou_Mean`, `hnd_price` etc. |
| 8 | Executive summary | $2.1M savings, 340% ROI | the business slide says $436K / 97.5%; the $2.1M and 340% appear nowhere in the code |
| 9 | Precision in the ROI model | 77% | hard-coded; the model's measured high-value precision was 61.3% |
| 10 | "Baseline churn 75%" | listed as assumption | never used in any calculation |
| 11 | `drop_intensity` feature | listed on slide | never created (`drop_Mean` doesn't exist; real columns are `drop_vce_Mean`, `drop_dat_Mean`, `drop_blk_Mean`) |
| 12 | "12 categorical columns" | slide | 21 were encoded |
| 13 | "Phones older than 2 years are 48% more likely to churn" | slide | not computed anywhere |
| 14 | Retention cost counted only for *saved* customers | model | the credit is paid to everyone who **accepts**, not only to those who end up saved |

**Corrected business case.** Using the notebook's own assumptions but fixing issues 9 and 14:

- With measured precision 61.27%: saved ≈ 689, revenue saved ≈ $703K; credits only for saved customers → net ≈ $309K (ROI ≈ 78%).
- If credits are paid to all at-risk acceptors (1,379 × $300): net ≈ $102K, ROI ≈ 17% (and lower still because some accepting customers would never have left).
- Run `src/churn_pipeline.py` for exact numbers; it computes both versions from measured precision on the top-15% highest-risk high-value customers.

**What to say if asked:** "The first deck had figures that didn't match the notebook. I re-ran the pipeline, corrected the numbers, and the honest result is a modest model (AUC ≈ 0.69) whose ROI case depends on assumptions an A/B pilot must validate."

## 10. Limitations and improvements

| Limitation | Improvement |
| --- | --- |
| No baseline other than guessing | Added in `src/churn_pipeline.py`: majority-class + logistic regression |
| Single split, no CV | 5-fold stratified cross-validation, report mean ± std |
| Default hyperparameters | `RandomizedSearchCV` / Optuna on a validation set |
| LabelEncoder imposes fake order on nominal columns | one-hot, target encoding, or XGBoost `enable_categorical=True` |
| 0.5 probability threshold | choose threshold from the cost of FP vs FN (precision-recall curve) |
| Probabilities may be uncalibrated | `CalibratedClassifierCV`, reliability curve |
| Predicts *who leaves*, not *who responds to an offer* | **uplift modelling** + randomised A/B pilot |
| Balanced data ≠ real world | re-weight to realistic churn prior, use precision@k and PR-AUC |
| Feature importance ≠ causation | SHAP values, partial dependence, controlled experiments |
| Redundant features (`avg3mou`, `avg6mou`, `mou_Mean`...) | correlation analysis, feature selection |
| No time-based split | train on earlier months, test on later (the real deployment condition) |

## 11. How to run

```bash
git clone <your-repo-url> && cd telecom-churn-retention
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put Client.csv and Record.csv in data/telecom/  (not committed)
python src/churn_pipeline.py --data-dir data/telecom --out-dir reports
```

Outputs: `reports/metrics.json`, `confusion_matrix.png`, `feature_importance.png`, `feature_importance_top15.csv`.

## Common errors

- `FileNotFoundError: .../telecom/Client.csv` → wrong folder; pass the right `--data-dir`. In Colab, mount Drive and use the Drive path, because `os.getcwd()` is `/content`.
- `KeyError: 'care_Mean'` → the real column is `custcare_Mean`. Always check `df.columns` against the data dictionary.
- `ModuleNotFoundError: xgboost` → `pip install xgboost`.

## 12. Glossary

**ARPU**: average revenue per user · **AUC**: area under the ROC curve · **Churn**: customer leaving · **Confusion matrix**: table of TP/FP/FN/TN · **EDA**: exploratory data analysis · **Feature**: input column · **Gain**: average loss reduction from a feature's splits · **Hyperparameter**: setting chosen before training · **Label**: the answer being predicted · **Leakage**: using information at training time that wouldn't exist at prediction time · **MVNO**: mobile virtual network operator · **PoC**: proof of concept · **Precision / Recall**: see §3.5 · **Stratified split**: split preserving class ratio · **Uplift**: the change in outcome caused by an action.

## 13. The 10 things to remember

1. This is **applied** ML: classification with XGBoost on tabular churn data.
2. `churn=1` = left 31–60 days after the observation date.
3. Data: 2 tables × 100,000 rows merged to 100 columns; 50/50 classes (probably sampled).
4. Real result: **accuracy 63.8%, AUC 0.69**. Modest signal, better than guessing.
5. High-value segment = top 25% revenue (≥ $70.75); it churns about as much as others.
6. Top drivers: equipment age, tenure, refurbished handset.
7. The ROI is a **projection from assumptions**, not a measured saving.
8. The model predicts risk, not who would respond to an offer; that needs an A/B test.
9. The original slides had numbers that do not match the notebook; this repo uses the notebook's.
10. Be able to say what you'd improve: baselines, CV, tuning, calibration, SHAP, uplift, time-based validation.

## 14. For new contributors

1. Read this guide, then `README.md`.
2. Get the data from the course source (never commit it) and run the pipeline.
3. Reproduce the metrics in §7 before changing anything.
4. Work on a branch; one improvement per PR; record before/after metrics in the PR description.
5. Never hard-code a metric into a business calculation. Compute it.
