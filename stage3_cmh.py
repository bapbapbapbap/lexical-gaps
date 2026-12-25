"""Test E (PREREG Aim 2, H-E): shared vs unshared, odds of unlabeled, CMH by model x density quartile.

Usage: python stage3_cmh.py S1C_DIR SHARED_DIR UNSHARED_DIR
  S1C_DIR      output of leftovers-s1c (features.csv)
  SHARED_DIR   output of leftovers-s2-full (labels_0.json, labels_1.json)
  UNSHARED_DIR output of leftovers-s2-unshared (labels_0.json, labels_1.json)

Unlabeled = best bal over a feature's tries <= 0.60 (stage-2 rule, whatever cutoff 5 says).
Quartiles of held-out firing density are computed within each model on the pooled shared + unshared sample.
Reports: primary CMH (model x quartile), model-only CMH (first-written version), G6 secondary
(model x quartile x single-word, if the single-word flag is supplied), Breslow-Day, rates per stratum,
skip counts per group, wrong-label control per arm. Prints only; writes nothing.
"""
import json, sys, glob
import numpy as np, pandas as pd
from statsmodels.stats.contingency_tables import StratifiedTable

s1c, sh_dir, un_dir = sys.argv[1:4]
CAP = 500


def labels(d):
    items = sum((json.load(open(p)) for p in sorted(glob.glob(f"{d}/labels_*.json"))), [])
    rows = [{"model": it["model"], "f": it["f"], "best": max(t["bal"] for t in it["tries"]),
             "ctl": it["ctl"][0]["bal"] if it.get("ctl") else np.nan} for it in items]
    return pd.DataFrame(rows)


feat = pd.read_csv(f"{s1c}/features.csv")[["model", "f", "density"]]
sh, un = labels(sh_dir), labels(un_dir)
sh["shared"], un["shared"] = 1, 0
for name, g in (("shared", sh), ("unshared", un)):
    print(f"{name}: labeled {len(g)} of {4 * CAP} drawn (skipped {4 * CAP - len(g)}); per model:",
          g.groupby("model").size().to_dict(), "| wrong-label control %.3f" % g.ctl.mean())

d = pd.concat([sh, un]).merge(feat, on=["model", "f"], how="left")
assert d.density.notna().all(), "density missing for some features"
d["unl"] = (d.best <= 0.60).astype(int)
d["q"] = d.groupby("model").density.transform(lambda x: pd.qcut(x, 4, labels=False, duplicates="drop"))


def cmh(by, label):
    tabs, dropped = [], []
    for k, g in d.groupby(by):
        t = np.array([[((g.shared == 1) & (g.unl == 1)).sum(), ((g.shared == 1) & (g.unl == 0)).sum()],
                      [((g.shared == 0) & (g.unl == 1)).sum(), ((g.shared == 0) & (g.unl == 0)).sum()]])
        if (t.sum(1) > 0).all() and (t.sum(0) > 0).all():
            tabs.append(t)
        else:
            dropped.append(k)
    st = StratifiedTable(tabs)
    r = st.test_null_odds(correction=False)
    lo, hi = st.oddsratio_pooled_confint()
    bd = st.test_equal_odds()
    print(f"\n{label}: strata {len(tabs)} (dropped {len(dropped)}: {dropped})")
    print(f"  common OR (shared vs unshared, odds of unlabeled) = {st.oddsratio_pooled:.3f}  95% CI {lo:.3f}-{hi:.3f}"
          f"  CMH chi2 = {r.statistic:.3f}  p = {r.pvalue:.4g} (two-sided)  | Breslow-Day p = {bd.pvalue:.3g}")


cmh(["model", "q"], "PRIMARY: model x density quartile")
cmh(["model"], "Model only (as first written)")
if "single" in d:
    cmh(["model", "q", "single"], "Secondary G6: model x quartile x single-word")

print("\nRates unlabeled, per model and quartile (shared / unshared, n):")
print(d.pivot_table(index=["model", "q"], columns="shared", values="unl", aggfunc=["mean", "size"]).round(3))
