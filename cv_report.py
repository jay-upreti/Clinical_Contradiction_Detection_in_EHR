"""Summarise the CV stage: character / word error rate and OCR confidence per degradation level, with and without
the preprocessing. Writes results/cv_ocr_summary.json and prints a table."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
g = defaultdict(list)
for ln in open(HERE / "data" / "ocr_claims.jsonl", encoding="utf-8"):
    r = json.loads(ln); g[(r["level"], r["mode"])].append(r)
out = {}
print(f"{'level':>5} {'mode':>13} {'n':>4} {'CER':>7} {'WER':>7} {'mean conf':>10}")
for (lvl, mode), rs in sorted(g.items()):
    cer, wer, conf = (float(np.mean([r[k] for r in rs])) for k in ("cer", "wer", "mean_conf"))
    out[f"L{lvl}_{mode}"] = {"n": len(rs), "cer": cer, "wer": wer, "mean_conf": conf,
                             "median_cer": float(np.median([r["cer"] for r in rs]))}
    print(f"{lvl:>5} {mode:>13} {len(rs):>4} {cer:>7.3f} {wer:>7.3f} {conf:>10.1f}")
(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / "cv_ocr_summary.json").write_text(json.dumps(out, indent=2))
