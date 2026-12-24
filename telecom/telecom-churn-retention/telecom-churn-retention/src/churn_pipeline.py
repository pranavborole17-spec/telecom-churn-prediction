"""
Telecom churn pipeline (reproducible, honest-metrics version).

Usage:
    python src/churn_pipeline.py --data-dir data/telecom --out-dir reports

Expects Client.csv and Record.csv in --data-dir (NOT included in the repo).
Everything printed / saved here comes from the actual run -- nothing is hard-coded
except the clearly labelled business ASSUMPTIONS at the top.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42

# ---- Business ASSUMPTIONS (not learned from data; validate with an A/B pilot) ----
ASSUMPTIONS = dict(
    n_targeted=3750,            # customers contacted
    acceptance_rate=0.60,       # share of contacted churners who accept the offer
    success_rate=0.50,          # share of acceptors who are truly retained
    avg_monthly_revenue=85,     # $ per saved customer per month
    credit_cost_per_acceptor=300,  # $25 x 12 months (device cost not included)
    outreach_cost_per_contact=50,
)


def load_data(data_dir: Path) -> pd.DataFrame:
    client = pd.read_csv(data_dir / "Client.csv")
    record = pd.read_csv(data_dir / "Record.csv")
    df = record.merge(client, on="Customer_ID", how="inner", validate="one_to_one")
    print(f"Client {client.shape} | Record {record.shape} | Merged {df.shape}")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["equipment_age_ratio"] = df["eqpdays"] / (df["months"] * 30 + 1)
    df["revenue_per_month"] = df["rev_Mean"] / (df["months"] + 1)
    df["care_intensity"] = df["custcare_Mean"] / (df["months"] + 1)
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Ordinal-encode text columns; missing values become their own code (-1)."""
    df = df.copy()
    for col in df.select_dtypes(include=["object", "string", "category"]).columns:
        df[col] = pd.factorize(df[col])[0]  # NaN -> -1
    return df


def evaluate(name, model, X_test, y_test):
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    res = dict(
        model=name,
        accuracy=accuracy_score(y_test, pred),
        auc=roc_auc_score(y_test, proba),
        precision=precision_score(y_test, pred, zero_division=0),
        recall=recall_score(y_test, pred),
        f1=f1_score(y_test, pred),
    )
    print(f"{name:<22} acc={res['accuracy']:.4f} auc={res['auc']:.4f} "
          f"prec={res['precision']:.4f} rec={res['recall']:.4f} f1={res['f1']:.4f}")
    return res, proba, pred


def business_case(precision_top, a=ASSUMPTIONS):
    """Expected value using MEASURED precision. Credits are paid to everyone who accepts."""
    truly_at_risk = a["n_targeted"] * precision_top
    acceptors_at_risk = truly_at_risk * a["acceptance_rate"]
    saved = acceptors_at_risk * a["success_rate"]
    revenue_saved = saved * a["avg_monthly_revenue"] * 12
    # optimistic: pay credit only for saved customers (what the original slides did)
    cost_optimistic = saved * a["credit_cost_per_acceptor"] + a["n_targeted"] * a["outreach_cost_per_contact"]
    # realistic: pay credit to every at-risk acceptor
    cost_realistic = acceptors_at_risk * a["credit_cost_per_acceptor"] + a["n_targeted"] * a["outreach_cost_per_contact"]
    out = {}
    for label, cost in [("optimistic_cost", cost_optimistic), ("realistic_cost", cost_realistic)]:
        net = revenue_saved - cost
        out[label] = dict(cost=cost, net_benefit=net, roi_pct=100 * net / cost)
    out.update(customers_saved=saved, revenue_saved=revenue_saved, precision_used=precision_top)
    return out


def main(data_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = add_features(load_data(Path(data_dir)))
    rev_cut = df["rev_Mean"].quantile(0.75)
    is_hv = (df["rev_Mean"] >= rev_cut).astype(int)
    print(f"Churn rate overall {df['churn'].mean():.3f} | high-value cutoff ${rev_cut:.2f} "
          f"| HV churn {df.loc[is_hv == 1, 'churn'].mean():.3f}")

    data = encode_categoricals(df.drop(columns=["Customer_ID"]))
    X, y = data.drop(columns="churn"), data["churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
    hv_te = is_hv.loc[X_te.index].values == 1

    models = {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                             LogisticRegression(max_iter=1000)),
        "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6,
                                 eval_metric="logloss", random_state=SEED),
    }
    results, store = [], {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        r, proba, pred = evaluate(name, m, X_te, y_te)
        results.append(r)
        store[name] = (proba, pred)

    proba, pred = store["XGBoost"]
    # High-value segment metrics (test set)
    hv = dict(
        n=int(hv_te.sum()),
        churn_rate=float(y_te[hv_te].mean()),
        precision=float(precision_score(y_te[hv_te], pred[hv_te])),
        recall=float(recall_score(y_te[hv_te], pred[hv_te])),
        auc=float(roc_auc_score(y_te[hv_te], proba[hv_te])),
    )
    print("High-value segment:", hv)

    # Precision measured on the top-15% highest-risk HV customers (what the campaign targets)
    hv_idx = np.where(hv_te)[0]
    k = int(0.15 * len(hv_idx))
    top = hv_idx[np.argsort(-proba[hv_idx])[:k]]
    precision_top = float(y_te.values[top].mean())
    print(f"Measured churn rate among top-15% risk HV customers: {precision_top:.3f}")

    biz = business_case(precision_top)
    print(json.dumps(biz, indent=2))

    # Confusion matrix + feature importance
    cm = confusion_matrix(y_te, pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center")
    ax.set_xticks([0, 1], ["Pred stay", "Pred churn"])
    ax.set_yticks([0, 1], ["Actual stay", "Actual churn"])
    ax.set_title("XGBoost confusion matrix (test)")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)

    imp = (pd.Series(models["XGBoost"].feature_importances_, index=X.columns)
           .sort_values(ascending=False).head(15))
    imp.to_csv(out_dir / "feature_importance_top15.csv", header=["gain_importance"])
    fig, ax = plt.subplots(figsize=(6, 5))
    imp[::-1].plot.barh(ax=ax)
    ax.set_title("Top 15 features (XGBoost gain)")
    fig.tight_layout()
    fig.savefig(out_dir / "feature_importance.png", dpi=150)

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(dict(models=results, high_value=hv, business_case=biz,
                       assumptions=ASSUMPTIONS), f, indent=2, default=float)
    print(f"Saved metrics + figures to {out_dir}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/telecom")
    ap.add_argument("--out-dir", default="reports")
    args = ap.parse_args()
    main(args.data_dir, args.out_dir)
