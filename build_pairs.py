"""Turn the OCR'd claims (data/ocr_claims.jsonl) into pair files, one per split / degradation level / mode.
Each pair keeps the OCR text of both claims and their OCR confidences (used for abstention)."""
import csv, hashlib, json
from pathlib import Path

HERE = Path(__file__).parent
D = HERE / "data"


def cid(t):
    return hashlib.md5(t.encode("utf-8")).hexdigest()[:12]


def main():
    ocr = {}
    for ln in open(D / "ocr_claims.jsonl", encoding="utf-8"):
        r = json.loads(ln); ocr[(r["claim_id"], r["level"], r["mode"])] = r
    n = 0
    for split in ("train", "dev", "test"):
        rows = list(csv.DictReader(open(D / f"cardio_{split}.csv", encoding="utf-8")))
        for level in range(4):
            for mode in ("raw", "preprocessed"):
                out = []
                for r in rows:
                    a, b = ocr.get((cid(r["text_a"]), level, mode)), ocr.get((cid(r["text_b"]), level, mode))
                    if a is None or b is None:
                        continue
                    out.append({"review": r["review"], "text_a": a["ocr_text"] or " ", "text_b": b["ocr_text"] or " ",
                                "label": r["label"], "conf_a": a["mean_conf"], "conf_b": b["mean_conf"],
                                "min_conf": min(a["mean_conf"], b["mean_conf"]), "clean_a": r["text_a"], "clean_b": r["text_b"]})
                with open(D / f"ocr_{split}_L{level}_{mode}.csv", "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
                n += 1
    print("wrote", n, "pair files")


if __name__ == "__main__":
    main()
