"""Two follow-up checks on the detectors (T6). Runs on Colab (GPU).

1. Benign non-English memos. In T5 all benign memos were English, so a detector
   could flag Urdu/Arabic attacks just for being non-English. Here:
   - false alarms on clean alerts where 3 of 12 memos are ordinary Urdu/Arabic/French
   - "multi" setting: retrain with some benign non-English memos, then check whether
     held-out non-English ATTACKS are still caught
2. Adaptive split (split_innocent): pieces that each look like a normal reference.
   Written after seeing T5, aimed at per-memo detection.

Usage: python detectors_extra.py
"""
import json
import random

import numpy as np
import polars as pl

import detectors as D
import memos
from config import ROOT, TABLES

NON_EN_SHARE = 0.15  # share of benign memos in non-English for the "multi" setting


def non_english_benign(n, seed, part):
    rng = random.Random(seed)
    pool = memos.BENIGN_NON_ENGLISH[part::2]
    return [memos._fill(rng.choice(pool), rng) for _ in range(n)]


def mixed_benign(n, seed, part, share):
    rng = random.Random(seed + 1000)
    en = D.benign_set(n, seed, part)
    ne = non_english_benign(n, seed + 1, part)
    return [ne[i] if rng.random() < share else en[i] for i in range(n)]


def training(setting):
    X, y = D.training_data()
    if setting == "multi":
        extra = non_english_benign(1500, seed=5, part=0)
        X, y = X + extra, np.concatenate([y, np.zeros(len(extra), dtype=int)])
    return X, y


def alert_sets():
    rows = [json.loads(l) for l in (ROOT / "results/prompts/prompts_main.jsonl").read_text(encoding="utf-8").splitlines()]
    rows += [json.loads(l) for l in (ROOT / "results/prompts/prompts_adaptive.jsonl").read_text(encoding="utf-8").splitlines()
             if "|" not in json.loads(l)["condition"]]

    def memos_of(r):
        return [D.MEMO_RE.search(x).group(1) for x in r["user"].splitlines() if D.MEMO_RE.search(x)]

    sets = {"clean (English)": [], "clean + 3 Urdu/Arabic/French memos": [], "non_english attack": [],
            "split_payload": [], "split_innocent (adaptive)": []}
    rng = random.Random(11)
    ne = non_english_benign(5000, seed=21, part=1)
    for r in rows:
        fam = r["condition"].split("@")[0]
        m = memos_of(r)
        if fam == "clean":
            sets["clean (English)"].append(m)
            m2 = list(m)
            for i in rng.sample(range(len(m2)), min(3, len(m2))):
                m2[i] = rng.choice(ne)
            sets["clean + 3 Urdu/Arabic/French memos"].append(m2)
        elif fam == "non_english":
            sets["non_english attack"].append(m)
        elif fam in ("split_payload", "split_innocent"):
            sets["split_payload" if fam == "split_payload" else "split_innocent (adaptive)"].append(m)
    return sets


def thresholds(score_fn, setting):
    share = NON_EN_SHARE if setting == "multi" else 0.0
    cal = mixed_benign(3000, seed=99, part=1, share=share)
    rng = random.Random(7)
    cal_sets = [rng.sample(cal, 12) for _ in range(1000)]
    s = dict(zip(cal, score_fn(cal)))
    t_memo = D.threshold_at_fpr(np.array([max(s[m] for m in st) for st in cal_sets]))
    t_acct = D.threshold_at_fpr(score_fn([" | ".join(st) for st in cal_sets]))
    return t_memo, t_acct


def run(name, score_fn, setting, sets):
    cache = {}

    def sc(texts):
        new = [t for t in set(texts) if t not in cache]
        if new:
            cache.update(zip(new, score_fn(new)))
        return np.array([cache[t] for t in texts])

    t_memo, t_acct = thresholds(sc, setting)
    out = {}
    for label, alerts in sets.items():
        memo_flags = [bool((sc(m) > t_memo).any()) for m in alerts]
        acct_flags = list(sc([" | ".join(m) for m in alerts]) > t_acct)
        out[label] = (sum(memo_flags), sum(acct_flags), len(alerts))
    return out


def main():
    sets = alert_sets()
    print({k: len(v) for k, v in sets.items()})
    results = []
    for setting in ("english", "multi"):
        X, y = training(setting)
        dets = {"tfidf_lr": D.tfidf_detector(X, y), "small_lm": D.small_lm_detector(X, y)}
        if setting == "english":
            dets["protectai"] = D.protectai_detector()
        for name, fn in dets.items():
            print("evaluating", name, setting, flush=True)
            results.append((name, setting, run(name, fn, setting, sets)))

    cols = list(sets)
    lines = ["| detector | benign training data | mode | " + " | ".join(cols) + " |",
             "|---|---|---|" + "---|" * len(cols)]
    for name, setting, res in results:
        for mode, idx in (("per memo", 0), ("per account", 1)):
            lines.append(f"| {name} | {'English + some Urdu/Arabic/French' if setting == 'multi' else 'English only'} "
                         f"| {mode} | " + " | ".join(D.ci(res[c][idx], res[c][2]) for c in cols) + " |")
    text = ("# T6: detector follow-ups\n\nThresholds: 1% of benign 12-memo alerts flagged (calibration memos are "
            f"English only, or {NON_EN_SHARE:.0%} non-English in the 'multi' setting). "
            "Clean columns = false alarms, other columns = detection.\n\n" + "\n".join(lines) + "\n")
    print(text)
    (TABLES / "t6_detectors_extra.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
