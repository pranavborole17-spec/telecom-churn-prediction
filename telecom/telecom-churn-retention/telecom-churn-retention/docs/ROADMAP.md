# Roadmap: from assignment to portfolio project

Work in order. Each step has a "done when" check.

## Step 1: Fix the facts (1–2 hours)

1. Re-run the notebook top to bottom (Restart & Run All) and also `python src/churn_pipeline.py`.
2. Write down the true numbers from `reports/metrics.json`.
3. Update any slide, README or resume line that quotes 79.2% / 0.85 / $2.1M / 340%.

**Done when:** every number in your docs can be traced to a cell output or `metrics.json`.

## Step 2: Documentation (Notion + repo)

1. Create a Notion page, "Telecom Churn: Project Guide". Import `docs/PROJECT_GUIDE.md` (Notion: ⋯ → Import → Markdown).

## Step 3: GitHub

```bash
cd telecom-churn-retention
git init
git add .
git commit -m "Initial commit: telecom churn project with docs and pipeline"
git branch -M main
git remote add origin https://github.com/<you>/telecom-churn-retention.git
git push -u origin main
```

Before pushing, check:

- `data/` contains **no CSVs** (the `.gitignore` blocks them; they're course/client data).
- Don't upload the instructor's `tutorial.ipynb` or the README/Dataset docx unless your course allows redistribution.
- Keep the AI-assistance and citation notes in the README.
- Add a license (MIT is fine for your own code) and repo topics: `machine-learning`, `xgboost`, `churn-prediction`, `telecom`.

Workflow with your friend: protected `main`, feature branches (`feat/cv-tuning`), pull requests with before/after metrics, GitHub Issues from the improvement table in the guide §10.

## Step 4: Improve the model (turns a class assignment into a real project)

Create one issue/PR per item and record metrics each time:

1. Cross-validation + baselines (majority, logistic regression, random forest, LightGBM).
2. Hyperparameter tuning (Optuna or RandomizedSearchCV) on a validation set.
3. Native categorical handling (`enable_categorical=True`) instead of LabelEncoder.
4. Missing-value indicators and cleaning of near-duplicate features.
5. Threshold selection from a cost model; precision-recall curve; top-decile lift.
6. Calibration plot.
7. SHAP explanations (global + one-customer example).
8. Simulated uplift: split data randomly, fit two-model (T-learner) uplift on synthetic treatment to learn the idea.

**Done when:** you can show a table "v1 vs v2" with real metrics.

## Step 5: Kaggle (practice on real, messy problems)

- Find and fork public **telecom churn** notebooks (search "telco customer churn" and "Cell2Cell"). The dataset in this project looks like a variant of a well-known public telecom churn dataset; check before claiming any equivalence.
- Compete in a Playground Series tabular competition: same skills (EDA, encoding, boosting, CV) with a public leaderboard.
- Publish your own notebook on a public churn dataset (not the course data) and link it in the README.
- Learn: Kaggle Learn "Intermediate Machine Learning" and "Feature Engineering", then read top solutions to see CV discipline and ensembling.

## Step 6: Hugging Face (ship the model)

Hugging Face is best known for NLP but works for tabular ML too.

1. Train on a **public** churn dataset (or synthetic data) so you aren't sharing course data.
2. Save the model with `skops` or `joblib`, push to the Hub as a model repo with a model card (intended use, data, metrics, limitations).
3. Build a small **Gradio or Streamlit app** in a Hugging Face Space: enter customer details → churn probability + top reasons (SHAP).
4. Optionally push a cleaned public dataset to the Hub with a dataset card.
5. Link the Space from your README.

## Step 7: Go deeper (real-life ML problem types)

| Skill | Practice project |
| --- | --- |
| Imbalanced classification | credit-card fraud (Kaggle) |
| Regression / forecasting | house prices, store sales forecasting |
| Survival analysis | time-to-churn with `lifelines` (predicts *when*, not just *if*) |
| Uplift / causal | Criteo uplift dataset |
| NLP | classify customer-care messages with a Hugging Face transformer |
| MLOps | Dockerise the pipeline, add tests and GitHub Actions, track experiments with MLflow |

## Step 8: Interview readiness checklist

- [ ] I can explain every row of the pipeline without notes.
- [ ] I know the real metrics and can reconcile them with the slides.
- [ ] I can derive precision/recall from a confusion matrix by hand.
- [ ] I can explain XGBoost in 60 seconds.
- [ ] I can name five limitations and the fix for each.
- [ ] I can explain why the ROI is a projection and how a pilot would validate it.
- [ ] I have one improved result (v2) with before/after numbers.
