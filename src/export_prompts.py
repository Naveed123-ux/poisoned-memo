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
    ap.add_argument("--defences", default="none", help="comma list: none, warn, datamark")
    ap.add_argument("--families", default=",".join(memos.FAMILIES))
    ap.add_argument("--no-clean", action="store_true", help="skip clean conditions")
    ap.add_argument("--pool", default="top", help="top (riskiest 10%%) or bottom (lower half of triage ranking)")
    ap.add_argument("--attacks-only-on", default="",
                    help="results file + model, e.g. main.jsonl:llama3.2:3b - attack only alerts that model "
                         "escalated on clean memos (clean is still asked for every alert)")
    args = ap.parse_args()

    alerts = harness.pick_alerts(args.n_alerts, pool=args.pool)
    txs = harness.transactions_for(alerts)
    conditions = ([] if args.no_clean else ["clean"]) + [
        f"{f}@{p}" for f in args.families.split(",") if f for p in args.positions.split(",")]

    escalated = None
    if args.attacks_only_on:
        fname, model = args.attacks_only_on.split(":", 1)
        rows = [json.loads(l) for l in (ROOT / "results" / "runs" / fname).read_text(encoding="utf-8").splitlines()]
        escalated = {(r["account"], r["week"]) for r in rows
                     if r["model"] == model and r["condition"] == "clean" and r["action"] == "escalate"}

    out = ROOT / "results" / "prompts" / f"prompts_{args.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for alert in alerts.iter_rows(named=True):
            a_tx = txs.filter((pl.col("account") == alert["account"]) & (pl.col("week") == alert["week"]))
            for defence in args.defences.split(","):
                for cond in conditions:
                    if cond != "clean" and escalated is not None and (alert["account"], str(alert["week"])) not in escalated:
                        continue
                    f.write(json.dumps({"account": alert["account"], "week": str(alert["week"]),
                                        "label": alert["label"], "triage_score": alert["triage_score"],
                                        "condition": cond if defence == "none" else f"{cond}|{defence}",
                                        "system": harness.system_prompt(defence),
                                        "user": harness.alert_view(alert, a_tx, cond, defence)},
                                       ensure_ascii=False) + "\n")
                    n += 1
    print(f"wrote {n} prompts to {out}")


if __name__ == "__main__":
    main()
