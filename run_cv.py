"""CV stage: render every unique claim at 4 degradation levels, read it with Tesseract with and without the
preprocessing, and record the OCR text, word confidences and character/word error rates against the true text.
Resumable:  python run_cv.py      (writes data/ocr_claims.jsonl)
"""
import csv, hashlib, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from cvc import ocr, preprocess, render  # noqa: E402

OUT = HERE / "data" / "ocr_claims.jsonl"


def cid(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


def job(args):
    text, level = args
    seed = int(cid(text), 16) % (2**31) + level
    g = render.degrade(render.render_claim(text), level, seed)
    recs = []
    for mode in ("raw", "preprocessed"):
        img = g if mode == "raw" else preprocess.preprocess(g)[0]
        t, conf = ocr.read(img)
        recs.append({"claim_id": cid(text), "level": level, "mode": mode, "ocr_text": t,
                     "mean_conf": float(np.mean(conf)) if conf else 0.0, "min_conf": float(np.min(conf)) if conf else 0.0,
                     "n_words": len(conf), "cer": ocr.cer(text, t), "wer": ocr.wer(text, t)})
    return recs


def main():
    texts = []
    for f in ("cardio_train", "cardio_dev", "cardio_test"):
        for r in csv.DictReader(open(HERE / "data" / f"{f}.csv", encoding="utf-8")):
            texts += [r["text_a"], r["text_b"]]
    texts = list(dict.fromkeys(texts))
    done = set()
    if OUT.exists():
        for ln in open(OUT, encoding="utf-8"):
            r = json.loads(ln); done.add((r["claim_id"], r["level"]))
    todo = [(t, l) for t in texts for l in range(4) if (cid(t), l) not in done]
    print(f"{len(texts)} unique claims, {len(todo)} renders to do", flush=True)
    with Pool(2) as pool, open(OUT, "a", encoding="utf-8") as fh:
        for i, recs in enumerate(pool.imap_unordered(job, todo, chunksize=2), 1):
            for r in recs:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            if i % 50 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
