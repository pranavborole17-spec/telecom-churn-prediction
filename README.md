# Telecom Churn Prediction & Retention Proposal

Predict which telecom customers are likely to leave in the next 31–60 days, and test whether a targeted retention offer for **high-value** customers is worth its cost.

> Proof-of-concept built from the GCI World 2026 final assignment (fictional "Company A", ~100,000 customers). Applied machine learning: classification with XGBoost on tabular data.

## Results (from the executed notebook)

| Metric | Value |
| --- | --- |
| Model | XGBoost Classifier (300 trees, lr 0.05, depth 6) |
| Accuracy | **0.638** (random-guess baseline ≈ 0.50) |
| AUC-ROC | **0.694** |
| High-value segment (top 25% revenue) precision / recall | 61.3% / 59.1% |
| Strongest features | equipment age (`eqpdays`), tenure (`months`), `refurb_new` |

The signal is real but modest. The projected ROI in the business case rests on **assumed** acceptance and success rates and must be validated with an A/B pilot. See [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) §9 for known corrections.

![churn drivers](reports/churn_drivers.png)

## Repo layout

```text
├── README.md
├── requirements.txt
├── notebooks/notebook.ipynb     # original analysis
├── src/churn_pipeline.py        # reproducible pipeline: baselines, XGBoost, honest business case
├── docs/
│   ├── PROJECT_GUIDE.md         # full explanation, concepts, code walkthrough, known issues
│   ├── INTERVIEW_QA.md          # 65 interview/viva questions with answers
│   └── ROADMAP.md               # documentation → GitHub → Kaggle → Hugging Face
├── reports/                     # generated figures and metrics.json
└── data/                        # put Client.csv and Record.csv here (git-ignored)
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# place Client.csv and Record.csv in data/telecom/
python src/churn_pipeline.py --data-dir data/telecom --out-dir reports
```

## Data

Course-provided telecom data (`Client.csv`, `Record.csv`, merged on `Customer_ID`). **Not included**: it is private course/client data. Column descriptions are in the course data dictionary.

## Limitations

Single train/test split, default hyperparameters, balanced (likely sampled) classes, no uplift modelling, no time-based validation. Planned improvements are listed in the guide and roadmap.

## Credits & disclosure

- Course tutorial notebook: GCI World 2026 Final Assignment Tutorial.
- XGBoost: Chen & Guestrin (2016), *XGBoost: A Scalable Tree Boosting System*, KDD.
- Market figures used in the original slides (GSMA, McKinsey, Deloitte, Bain) should be re-verified before reuse.
- Generative AI (Claude, Anthropic) assisted with code and documentation.

## License

MIT (add a `LICENSE` file).
