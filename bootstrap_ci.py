"""Bootstrap confidence intervals for the CV-extension results.

Input : results/test_predictions.csv  (written by train_eval_cv.py on Colab)
Output: results/bootstrap_ci.json

Rows of test_predictions.csv follow the order of data/ocr_test_L<level>_<mode>.csv, which carries the review id, so the
review of every pair is recovered by position. Two intervals are reported: resampling pairs, and resampling whole
reviews (cluster bootstrap; only 6 test reviews, so this one is coarse but honest about shared claims).
Paired differences use the same resample for both systems.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).parent
N_BOOT = 1000
rng = np.random.default_rng(13)


def auc(y, p):
    return roc_auc_score(y, p) if len(set(y)) == 2 else np.nan


def pct(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None


def main():
    pred = pd.read_csv(HERE / "results" / "test_predictions.csv")
    cols = {}
    for (lvl, mode), g in pred.groupby(["level", "mode"], sort=False):
        ref = pd.read_csv(HERE / "data" / f"ocr_test_L{lvl}_{mode}.csv")
        for model, gm in g.groupby("model", sort=False):
            assert len(gm) == len(ref), (lvl, mode, model, len(gm), len(ref))
            assert (gm.label.values == ref.label.values).all(), "row order does not match the pair file"
            cols[(int(lvl), mode, model)] = (gm.label.values, gm.p.values, ref.review.astype(str).values)
    n = len(next(iter(cols.values()))[0])
    reviews = next(iter(cols.values()))[2]
    ids = np.unique(reviews)
    pair_idx = [rng.integers(0, n, n) for _ in range(N_BOOT)]
    clus_idx = []
    for _ in range(N_BOOT):
        pick = rng.choice(ids, len(ids))
        clus_idx.append(np.concatenate([np.where(reviews == r)[0] for r in pick]))

    def boot(fn, idx_list):
        return [fn(i) for i in idx_list]

    res = {"n_boot": N_BOOT, "n_pairs": n, "n_reviews": int(len(ids)), "auc": {}, "paired_difference": {}}
    for (lvl, mode, model), (y, p, _) in cols.items():
        f = lambda i, y=y, p=p: auc(y[i], p[i])
        res["auc"][f"L{lvl}_{mode}_{model}"] = {"point": float(auc(y, p)), "ci_pairs": pct(boot(f, pair_idx)),
                                                "ci_reviews": pct(boot(f, clus_idx))}

    def diff(name, a, b):
        ya, pa, _ = cols[a]; yb, pb, _ = cols[b]
        f = lambda i: auc(ya[i], pa[i]) - auc(yb[i], pb[i])
        res["paired_difference"][name] = {"point": float(auc(ya, pa) - auc(yb, pb)), "ci_pairs": pct(boot(f, pair_idx)),
                                          "ci_reviews": pct(boot(f, clus_idx))}

    for lvl in range(4):
        diff(f"L{lvl}: CV clean-up minus raw OCR (base model)", (lvl, "preprocessed", "M0_base_clean"), (lvl, "raw", "M0_base_clean"))
        diff(f"L{lvl}: OCR-aware minus base (with clean-up)", (lvl, "preprocessed", "M1_ocr_aware"), (lvl, "preprocessed", "M0_base_clean"))
    (HERE / "results" / "bootstrap_ci.json").write_text(json.dumps(res, indent=2))
    for k, v in res["paired_difference"].items():
        print(f"{k:58s} {v['point']:+.3f}  pairs {v['ci_pairs'][0]:+.3f}..{v['ci_pairs'][1]:+.3f}  reviews {v['ci_reviews'][0]:+.3f}..{v['ci_reviews'][1]:+.3f}")


if __name__ == "__main__":
    main()
