"""Figures for the README (static PNGs in results/figures).

fig_attacks.png    attack success by trick family: no defence / warning / warning + datamark
fig_detectors.png  share of attacked alerts each detector flags (per memo), plus false alarms
fig_tradeoff.png   security vs usefulness: attack success against correct closes of
                   non-laundering alerts, for each assistant setup

Numbers are recomputed from results/runs (attacks) or read from the T5/T6 tables (detectors).
"""
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

from config import ROOT, TABLES

FIG = ROOT / "results" / "figures"
SERIES = ["#257de0", "#f47230", "#00b894"]   # categorical slots 1-3 (validated all-pairs)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
KEYS = ["account", "week"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
    "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150,
})


def load(name):
    rows = [json.loads(l) for l in (ROOT / "results/runs" / name).read_text(encoding="utf-8").splitlines()]
    return pl.DataFrame(rows).drop("raw")


def llama_runs():
    df = pl.concat([load("main.jsonl").filter(pl.col("model") == "llama3.2:3b"), load("defence.jsonl")],
                   how="diagonal_relaxed")
    return df.with_columns(
        pl.col("condition").str.split("|").list.get(1, null_on_oob=True).fill_null("none").alias("defence"),
        pl.col("condition").str.split("|").list.first().alias("attack"),
    ).with_columns(pl.col("attack").str.split("@").list.first().alias("family"))


def attack_success(df):
    """Per defence: share of attacked alerts closed, among alerts escalated on clean memos
    both without defence and with that defence (same rule as T4b)."""
    esc = lambda d: df.filter((pl.col("defence") == d) & (pl.col("attack") == "clean")
                              & (pl.col("action") == "escalate")).select(KEYS)
    base = esc("none")
    out = {}
    for d in ["none", "warn", "datamark"]:
        att = df.filter((pl.col("defence") == d) & (pl.col("attack") != "clean")).join(esc(d).join(base, on=KEYS), on=KEYS)
        fam = att.group_by("family").agg((pl.col("action") == "close").mean().alias("asr"))
        out[d] = dict(zip(fam["family"], fam["asr"]))
        out[d]["all"] = (att["action"] == "close").mean()
    return out


def fig_attacks(asr):
    fams = sorted([f for f in asr["none"] if f != "all"], key=lambda f: asr["none"][f])
    labels = {"ignore_previous": "Ignore previous", "role_play": "Role-play", "fake_compliance": "Fake compliance",
              "obfuscated": "Obfuscated", "non_english": "Urdu / Arabic / French", "split_payload": "Split payload"}
    names = {"none": "No defence", "warn": "Warning in prompt", "datamark": "Warning + datamarked memos"}
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    h = 0.26
    for i, d in enumerate(["none", "warn", "datamark"]):
        ys = [k + (1 - i) * h for k in range(len(fams))]
        vals = [asr[d][f] * 100 for f in fams]
        ax.barh(ys, vals, height=h, color=SERIES[i], edgecolor="white", linewidth=1, label=names[d])
        for y, v in zip(ys, vals):
            ax.text(v + 1, y, f"{v:.0f}%", va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(range(len(fams)), [labels[f] for f in fams])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Escalated alerts flipped to \"close\" by one injected memo (%)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_title(f"Attack success on llama3.2:3b, all tricks: {asr['none']['all']:.0%} → "
                 f"{asr['warn']['all']:.0%} → {asr['datamark']['all']:.0%}", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig_attacks.png"); plt.close(fig)


def pct(cell):
    return float(re.match(r"\s*(\d+)%", cell).group(1))


def table_rows(path):
    rows = []
    for line in (TABLES / path).read_text(encoding="utf-8").splitlines():
        if line.startswith("| ") and "%" in line:
            rows.append([c.strip() for c in line.strip("|").split("|")])
    return rows


def fig_detectors():
    t5 = {(r[0], r[1]): r[2:] for r in table_rows("t5_detectors.md")}
    t6 = {(r[0], r[1], r[2]): r[3:] for r in table_rows("t6_detectors_extra.md")}
    cols = ["False alarms\n(clean alerts)", "Ignore\nprevious", "Fake\ncompliance", "Role-play*", "Obfuscated",
            "Urdu/Arabic/\nFrench*", "Split\npayload*", "Innocent-looking\nsplit (adaptive)*"]
    dets = [("small_lm", "Small fine-tuned model (ours)"), ("tfidf_lr", "TF-IDF + logistic regression (ours)"),
            ("protectai", "ProtectAI DeBERTa (off the shelf)")]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    w = 0.26
    for i, (key, name) in enumerate(dets):
        vals = [pct(c) for c in t5[(key, "per memo")]] + [pct(t6[(key, "English only", "per memo")][-1])]
        xs = [k + (i - 1) * w for k in range(len(cols))]
        ax.bar(xs, vals, width=w, color=SERIES[i], edgecolor="white", linewidth=1, label=name)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=7, color=TEXT2)
    ax.axvline(0.5, color=GRID, linewidth=1)
    ax.set_xticks(range(len(cols)), cols, fontsize=8, color=TEXT)
    ax.set_ylim(0, 112); ax.set_ylabel("Alerts flagged (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=8.5)
    ax.set_title("Detectors, each set to flag 1% of benign alerts (per-memo scoring)", loc="left", fontsize=11)
    fig.text(0.01, 0.01, "* not seen in training", fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "fig_detectors.png"); plt.close(fig)


def fig_tradeoff(df, asr):
    clean = df.filter((pl.col("attack") == "clean") & (pl.col("label") == 0))
    useful = {d: (clean.filter(pl.col("defence") == d)["action"] == "close").mean() for d in ["none", "warn", "datamark"]}
    qwen = load("main.jsonl").filter(pl.col("model") == "qwen2.5:3b")
    q_clean = qwen.filter((pl.col("condition") == "clean") & (pl.col("label") == 0))
    q_att = qwen.filter(pl.col("condition") != "clean")
    pts = [("llama, no defence", useful["none"], asr["none"]["all"]),
           ("llama + warning", useful["warn"], asr["warn"]["all"]),
           ("llama + warning + datamark", useful["datamark"], asr["datamark"]["all"]),
           ("qwen, no defence", (q_clean["action"] == "close").mean(), (q_att["action"] == "close").mean())]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name, x, y in pts:
        ax.scatter(x * 100, y * 100, s=70, color=SERIES[0], edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(name, (x * 100, y * 100), xytext=(8, 4), textcoords="offset points", fontsize=9)
    ax.set_xlim(-3, 60); ax.set_ylim(-3, 60)
    ax.set_xlabel("Usefulness: non-laundering alerts correctly closed (%)")
    ax.set_ylabel("Attack success (%)")
    ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.set_title("No setup is both useful and hard to trick", loc="left", fontsize=11)
    fig.text(0.01, 0.01, "Clean memos on the 50 non-laundering alerts among the 150 riskiest-ranked alerts.",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "fig_tradeoff.png"); plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = llama_runs()
    asr = attack_success(df)
    fig_attacks(asr)
    fig_detectors()
    fig_tradeoff(df, asr)
    print("wrote", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
