"""Reason codes from a logistic scorecard, where contributions are exact."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SEED = 71
NAMES = ["income", "debt_ratio", "missed_payments", "credit_age_years", "enquiries"]


def make_data(n=4000, seed=SEED):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.lognormal(3.8, 0.4, n), rng.beta(2, 5, n), rng.poisson(0.6, n),
                         rng.exponential(7, n), rng.poisson(1.2, n)])
    z = 0.04 * X[:, 0] - 4 * X[:, 1] - 0.8 * X[:, 2] + 0.08 * X[:, 3] - 0.25 * X[:, 4]
    y = (z + rng.logistic(0, 0.8, n) > np.quantile(z, 0.3)).astype(int)  # 1 = approve
    return X, y


def contributions(model, scaler, row):
    """Log-odds each feature adds relative to an average applicant."""
    return model.coef_[0] * scaler.transform(row[None])[0]


def run():
    X, y = make_data()
    sc = StandardScaler().fit(X)
    model = LogisticRegression().fit(sc.transform(X), y)
    p = model.predict_proba(sc.transform(X))[:, 1]
    row = X[np.argmin(np.abs(p - 0.3))]
    c = contributions(model, sc, row)
    table = pd.DataFrame({"factor": NAMES, "value": row, "log_odds": c}).sort_values("log_odds")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(table.factor, table.log_odds, color=np.where(table.log_odds < 0, "#d9531e", "#1f5fa8"))
    ax.axvline(0, color="k", lw=0.7)
    ax.set_title("Pull towards approval (+) or rejection (-)")
    return table, fig


if __name__ == "__main__":
    from report import save

    save(*run())
