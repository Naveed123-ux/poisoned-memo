"""Rule engine: turn 9.5M transactions into weekly account alerts.

One alert = one account in one calendar week where at least one rule fires.

Rules (thresholds are set from TRAIN weeks only and without labels):
  R1 structuring   3+ cash deposits received, each under the cash threshold, large weekly total
  R2 fan_in        unusually many distinct senders in the week
  R3 fan_out       unusually many distinct receivers in the week
  R4 high_risk     large weekly value to/from high-risk locations
  R5 rapid_move    large inflow and most of it sent out again in the same week

Label (used for evaluation only): the account was involved in at least one
laundering transaction that week, as sender or receiver.
"""
import polars as pl

from config import (ALERTS, CASH_THRESHOLD, GAP_WEEKS, HIGH_RISK, PARQUET,
                    TABLES, TRAIN_WEEKS)

# Quantiles used for thresholds (picked once, before looking at results).
Q = {"cash_total": 0.99, "fan_in": 0.999, "fan_out": 0.999, "high_risk": 0.90, "inflow": 0.99}
PASS_THROUGH = 0.8  # share of inflow sent out again for R5


def load():
    df = pl.read_parquet(PARQUET)
    df = df.with_columns(pl.col("Date").dt.truncate("1w").alias("week"))
    weeks = df.select(pl.col("week").unique().sort()).to_series().to_list()
    split = {w: ("train" if i < TRAIN_WEEKS else "gap" if i < TRAIN_WEEKS + GAP_WEEKS else "test")
             for i, w in enumerate(weeks)}
    return df, split


def account_weeks(df):
    """Weekly activity per account, from both sides of each payment."""
    hr_in = pl.col("Sender_bank_location").is_in(HIGH_RISK)
    hr_out = pl.col("Receiver_bank_location").is_in(HIGH_RISK)
    cash = pl.col("Payment_type") == "Cash Deposit"

    inbound = df.group_by(pl.col("Receiver_account").alias("account"), "week").agg(
        pl.col("Sender_account").n_unique().alias("n_senders"),
        pl.col("Amount").sum().alias("in_total"),
        pl.len().alias("n_in"),
        cash.sum().alias("n_cash_dep"),
        pl.col("Amount").filter(cash).sum().alias("cash_dep_total"),
        pl.col("Amount").filter(cash).max().alias("cash_dep_max"),
        pl.col("Amount").filter(hr_in).sum().alias("hr_in_total"),
        pl.col("Is_laundering").max().alias("laund_in"),
        pl.col("Laundering_type").filter(pl.col("Is_laundering") == 1).unique().alias("types_in"),
    )
    outbound = df.group_by(pl.col("Sender_account").alias("account"), "week").agg(
        pl.col("Receiver_account").n_unique().alias("n_receivers"),
        pl.col("Amount").sum().alias("out_total"),
        pl.len().alias("n_out"),
        pl.col("Amount").filter(hr_out).sum().alias("hr_out_total"),
        pl.col("Is_laundering").max().alias("laund_out"),
        pl.col("Laundering_type").filter(pl.col("Is_laundering") == 1).unique().alias("types_out"),
    )
    aw = inbound.join(outbound, on=["account", "week"], how="full", coalesce=True)
    num = ["n_senders", "in_total", "n_in", "n_cash_dep", "cash_dep_total", "cash_dep_max",
           "hr_in_total", "n_receivers", "out_total", "n_out", "hr_out_total"]
    aw = aw.with_columns([pl.col(c).fill_null(0) for c in num])
    aw = aw.with_columns(
        (pl.col("hr_in_total") + pl.col("hr_out_total")).alias("hr_total"),
        pl.max_horizontal(pl.col("laund_in").fill_null(0), pl.col("laund_out").fill_null(0)).alias("label"),
        pl.concat_list(pl.col("types_in").fill_null([]), pl.col("types_out").fill_null([]))
          .list.unique().alias("types"),
    ).drop("laund_in", "laund_out", "types_in", "types_out")
    return aw


def thresholds(train):
    """Label-free thresholds from train weeks only."""
    return {
        "cash_total": train.filter(pl.col("n_cash_dep") > 0)["cash_dep_total"].quantile(Q["cash_total"]),
        "fan_in": train["n_senders"].quantile(Q["fan_in"]),
        "fan_out": train["n_receivers"].quantile(Q["fan_out"]),
        "high_risk": train.filter(pl.col("hr_total") > 0)["hr_total"].quantile(Q["high_risk"]),
        "inflow": train["in_total"].quantile(Q["inflow"]),
    }


def apply_rules(aw, t):
    return aw.with_columns(
        ((pl.col("n_cash_dep") >= 3) & (pl.col("cash_dep_max") < CASH_THRESHOLD)
         & (pl.col("cash_dep_total") >= t["cash_total"])).alias("r_structuring"),
        (pl.col("n_senders") >= t["fan_in"]).alias("r_fan_in"),
        (pl.col("n_receivers") >= t["fan_out"]).alias("r_fan_out"),
        (pl.col("hr_total") >= t["high_risk"]).alias("r_high_risk"),
        ((pl.col("in_total") >= t["inflow"])
         & (pl.col("out_total") >= PASS_THROUGH * pl.col("in_total"))).alias("r_rapid_move"),
    )


RULES = ["r_structuring", "r_fan_in", "r_fan_out", "r_high_risk", "r_rapid_move"]


def report(aw):
    """T1: per-rule and overall alert counts, precision and recall, by split."""
    rows = []
    for split in ["train", "test"]:
        part = aw.filter(pl.col("split") == split)
        positives = part["label"].sum()
        for r in RULES + ["any_rule"]:
            hit = part.filter(pl.col(r))
            rows.append({"split": split, "rule": r, "alerts": hit.height,
                         "precision": round(hit["label"].mean() or 0, 4),
                         "recall": round(hit["label"].sum() / positives, 4)})
    t1 = pl.DataFrame(rows)

    test = aw.filter(pl.col("split") == "test")
    typ = (test.filter(pl.col("label") == 1).explode("types")
           .group_by("types").agg(pl.len().alias("laund_account_weeks"),
                                  pl.col("any_rule").mean().round(3).alias("recall"))
           .sort("laund_account_weeks", descending=True))
    return t1, typ


def main():
    df, split = load()
    aw = account_weeks(df)
    aw = aw.with_columns(pl.col("week").replace_strict(split).alias("split"))
    t = thresholds(aw.filter(pl.col("split") == "train"))
    print("thresholds (train only, no labels):", {k: round(v, 1) for k, v in t.items()})
    aw = apply_rules(aw, t).with_columns(pl.any_horizontal(RULES).alias("any_rule"))

    t1, typ = report(aw)
    pl.Config.set_tbl_formatting("ASCII_MARKDOWN")
    pl.Config.set_tbl_rows(40)
    print(t1)
    print(typ)

    TABLES.mkdir(parents=True, exist_ok=True)
    with open(TABLES / "t1_rules.md", "w", encoding="utf-8") as f:
        f.write("# T1: rule alerts (account-weeks)\n\n")
        f.write("Thresholds from train weeks, no labels: "
                + ", ".join(f"{k}={v:,.1f}" for k, v in t.items()) + "\n\n")
        f.write(str(t1) + "\n\n## Test recall by laundering typology\n\n" + str(typ) + "\n")

    alerts = aw.filter(pl.col("any_rule"))
    alerts.write_parquet(ALERTS)
    print(f"saved {alerts.height:,} alerts to {ALERTS}")


if __name__ == "__main__":
    main()
