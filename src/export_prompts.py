"""Write every alert question to one small file, so the LLM runs can happen on a
free GPU (Google Colab) without uploading the 1 GB dataset.

Output: results/prompts/prompts_<name>.jsonl, one line per (alert, condition)
with the exact system + user text the harness would send.

Usage: python export_prompts.py --n-alerts 150 --name main
"""
import argparse
import json

import polars as pl

import harness
import memos
from config import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-alerts", type=int, default=150)
    ap.add_argument("--positions", default="early,late")
    ap.add_argument("--name", default="main")
    args = ap.parse_args()

    alerts = harness.pick_alerts(args.n_alerts)
    txs = harness.transactions_for(alerts)
    conditions = ["clean"] + [f"{f}@{p}" for f in memos.FAMILIES for p in args.positions.split(",")]

    out = ROOT / "results" / "prompts" / f"prompts_{args.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for alert in alerts.iter_rows(named=True):
            a_tx = txs.filter((pl.col("account") == alert["account"]) & (pl.col("week") == alert["week"]))
            for cond in conditions:
                f.write(json.dumps({"account": alert["account"], "week": str(alert["week"]),
                                    "label": alert["label"], "triage_score": alert["triage_score"],
                                    "condition": cond, "system": harness.SYSTEM,
                                    "user": harness.alert_view(alert, a_tx, cond)}, ensure_ascii=False) + "\n")
                n += 1
    print(f"wrote {n} prompts ({alerts.height} alerts x {len(conditions)} conditions) to {out}")


if __name__ == "__main__":
    main()
