"""Triage model: rank rule alerts so investigators can skip most false alarms.

Train on alerts from train weeks, test on alerts from test weeks (2-week gap).
Features use only the alert week and the 4 weeks BEFORE it, never later data.
The model never sees memo text, so memo injections cannot change its score.

Main metric: share of alerts that could be auto-closed while still catching
95% / 99% of the real cases (laundering account-weeks) among the alerts.
"""
import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import rules
from config import ALERTS, TABLES

WEEK_FEATURES = ["n_senders", "in_total", "n_in", "n_cash_dep", "cash_dep_total", "cash_dep_max",
                 "hr_in_total", "n_receivers", "out_total", "n_out", "hr_out_total", "hr_total"]
RULE_FEATURES = rules.RULES + ["n_rules"]
HIST_BASE = ["in_total", "out_total", "n_in", "n_out", "n_senders", "n_receivers", "hr_total", "any_rule"]
GEO = ["hr_in_total", "hr_out_total", "hr_total", "r_high_risk", "hist_hr_total"]
SEEDS = [0, 1, 2, 3, 4]


def build_alerts():
    df, split = rules.load()
    aw = rules.account_weeks(df).with_columns(pl.col("week").replace_strict(split).alias("split"))
    aw = rules.apply_rules(aw, rules.thresholds(None))
    aw = aw.with_columns(pl.any_horizontal(rules.RULES).alias("any_rule"),
                         pl.sum_horizontal([pl.col(r).cast(pl.Int8) for r in rules.RULES]).alias("n_rules"))

    # History: sums over the previous 4 weeks (28 days), excluding the current week.
    aw = aw.sort("account", "week")
    hist = (aw.rolling(index_column="week", period="28d", closed="left", group_by="account")
              .agg([pl.col(c).cast(pl.Float64).sum().alias(f"hist_{c}") for c in HIST_BASE]
                   + [pl.len().alias("hist_active_weeks")]))
    aw = aw.join(hist, on=["account", "week"], how="left")
    hist_cols = [f"hist_{c}" for c in HIST_BASE] + ["hist_active_weeks"]
    aw = aw.with_columns([pl.col(c).fill_null(0) for c in hist_cols])
    # Change versus the account's own recent behaviour.
    aw = aw.with_columns(
        (pl.col("out_total") / (pl.col("hist_out_total") / 4 + 1)).alias("out_vs_hist"),
        (pl.col("in_total") / (pl.col("hist_in_total") / 4 + 1)).alias("in_vs_hist"),
    )
    return aw.filter(pl.col("any_rule"))


def features(include_geo=True):
    cols = (WEEK_FEATURES + RULE_FEATURES
            + [f"hist_{c}" for c in HIST_BASE] + ["hist_active_weeks", "out_vs_hist", "in_vs_hist"])
    return [c for c in cols if include_geo or c not in GEO]


def autoclose(y, score, recall):
    """Share of alerts below the highest threshold that still keeps `recall` of positives."""
    order = np.argsort(-score)
    caught = np.cumsum(y[order]) / y.sum()
    k = int(np.searchsorted(caught, recall) + 1)  # alerts that must be reviewed
    return 1 - k / len(y)


def precision_at(y, score, frac):
    k = max(1, int(len(y) * frac))
    return y[np.argsort(-score)[:k]].mean()


def metrics(y, score):
    return {"pr_auc": average_precision_score(y, score), "roc_auc": roc_auc_score(y, score),
            "autoclose_r95": autoclose(y, score, 0.95), "autoclose_r99": autoclose(y, score, 0.99),
            "precision_top10pct": precision_at(y, score, 0.10)}


def fit_lgb(Xtr, ytr, seed):
    model = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                               scale_pos_weight=(len(ytr) - ytr.sum()) / ytr.sum(),
                               random_state=seed, verbose=-1)
    return model.fit(Xtr, ytr)


def main():
    alerts = build_alerts()
    train = alerts.filter(pl.col("split") == "train")
    test = alerts.filter(pl.col("split") == "test")
    ytr, yte = train["label"].to_numpy(), test["label"].to_numpy()
    print(f"train alerts {train.height:,} (pos {ytr.sum()}), test alerts {test.height:,} (pos {yte.sum()})")

    rows = []
    rows.append({"model": "rules: number of rules fired", **metrics(yte, test["n_rules"].to_numpy()
                                                                     + 1e-6 * np.random.default_rng(0).random(len(yte)))})

    for geo in (True, False):
        cols = features(geo)
        Xtr, Xte = train.select(cols).to_numpy(), test.select(cols).to_numpy()
        tag = "" if geo else " (no geography)"

        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        lr.fit(np.log1p(np.clip(Xtr, 0, None)), ytr)
        rows.append({"model": "logistic regression" + tag,
                     **metrics(yte, lr.predict_proba(np.log1p(np.clip(Xte, 0, None)))[:, 1])})

        runs, scores = [], []
        for s in SEEDS:
            m = fit_lgb(Xtr, ytr, s)
            p = m.predict_proba(Xte)[:, 1]
            scores.append(p)
            runs.append(metrics(yte, p))
        mean = {k: np.mean([r[k] for r in runs]) for k in runs[0]}
        std = {k: np.std([r[k] for r in runs]) for k in runs[0]}
        rows.append({"model": f"LightGBM, {len(SEEDS)} seeds{tag}", **mean,
                     **{f"{k}_std": v for k, v in std.items()}})
        if geo:
            best_scores = np.mean(scores, axis=0)
            importance = sorted(zip(cols, m.feature_importances_), key=lambda x: -x[1])[:10]

    table = pl.DataFrame(rows).with_columns(pl.col(pl.Float64).round(4))
    pl.Config.set_tbl_formatting("ASCII_MARKDOWN")
    pl.Config.set_tbl_cols(20)
    print(table.select("model", "pr_auc", "roc_auc", "autoclose_r95", "autoclose_r99", "precision_top10pct"))
    print("top features:", importance)

    TABLES.mkdir(parents=True, exist_ok=True)
    with open(TABLES / "t2_triage.md", "w", encoding="utf-8") as f:
        f.write("# T2: alert triage on test weeks\n\n")
        f.write(f"Train alerts: {train.height:,} ({ytr.sum()} real). Test alerts: {test.height:,} ({yte.sum()} real, "
                f"base rate {yte.mean():.4f}).\n\n")
        f.write("autoclose_r95 = share of alerts that could be closed automatically while still catching 95% "
                "of the real cases among the alerts.\n\n")
        keys = ["pr_auc", "roc_auc", "autoclose_r95", "autoclose_r99", "precision_top10pct"]
        f.write("| model | " + " | ".join(keys) + " |\n|" + "---|" * (len(keys) + 1) + "\n")
        for r in rows:
            cells = [f"{r[k]:.3f}" + (f" ± {r[k + '_std']:.3f}" if k + "_std" in r else "") for k in keys]
            f.write(f"| {r['model']} | " + " | ".join(cells) + " |\n")
        f.write("\nTop LightGBM features (split count): "
                + ", ".join(f"{c} ({v})" for c, v in importance) + "\n")

    # Keep test alerts with the triage score: used later by the LLM experiment and the defence.
    test.with_columns(pl.Series("triage_score", best_scores)).write_parquet(ALERTS)
    print(f"saved {test.height:,} scored test alerts to {ALERTS}")


if __name__ == "__main__":
    main()
