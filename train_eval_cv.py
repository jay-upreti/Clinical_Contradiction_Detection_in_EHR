"""Base paper vs. our OCR-aware extension (run on Colab or any machine with torch + transformers).

M0  base model       : BERT Small cross-encoder trained on CLEAN claim pairs (the base paper's approach).
M1  OCR-aware model  : same model, trained on clean pairs + OCR text of the same training claims read from degraded
                       pages (levels 2-3, preprocessed). Noise-aware fine-tuning.
Both are evaluated on the OCR text of the TEST claims at every degradation level, with and without the CV
preprocessing, and with confidence-based abstention (risk-coverage).
Run:  python train_eval_cv.py       (after build_pairs.py; writes results/results_cv.json)
"""
import argparse, json, random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).parent
D = HERE / "data"
LEVELS = (0, 1, 2, 3)


def loader(df, tok, max_len, batch, shuffle):
    enc = tok(list(df.text_a.astype(str)), list(df.text_b.astype(str)), truncation=True, max_length=max_len,
              padding=True, return_tensors="pt")
    y = torch.tensor(df.label.values, dtype=torch.long)
    items = [{**{k: v[i] for k, v in enc.items()}, "labels": y[i]} for i in range(len(df))]
    return DataLoader(items, batch_size=batch, shuffle=shuffle)


@torch.no_grad()
def predict(model, dl, device):
    model.eval(); out = []
    for b in dl:
        b = {k: v.to(device) for k, v in b.items() if k != "labels"}
        out.append(torch.softmax(model(**b).logits, dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def auc(y, p):
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else None


def train(name, train_df, dev_df, args, device):
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    tl, dl = loader(train_df, tok, args.max_len, args.batch, True), loader(dev_df, tok, args.max_len, 64, False)
    best, state = -1.0, None
    for ep in range(1, args.epochs + 1):
        model.train(); tot = 0.0
        for b in tl:
            b = {k: v.to(device) for k, v in b.items()}
            loss = model(**b).loss; loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad(); tot += loss.item()
        a = auc(dev_df.label.values, predict(model, dl, device))
        print(f"[{name}] epoch {ep} loss {tot/len(tl):.3f} dev AUC {a:.3f}", flush=True)
        if a is not None and a > best:
            best, state = a, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return tok, model, best


def risk_coverage(y, p, signal, covs=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5)):
    """Accuracy on the pairs kept when the least reliable (1 - coverage) are deferred to a human."""
    order = np.argsort(-signal)
    correct = ((p >= 0.5).astype(int) == y)[order]
    return {f"{c:.1f}": float(correct[: max(1, int(round(c * len(y))))].mean()) for c in covs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/bert_uncased_L-4_H-512_A-8")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)

    clean_tr, clean_dev = pd.read_csv(D / "cardio_train.csv"), pd.read_csv(D / "cardio_dev.csv")
    cols = ["text_a", "text_b", "label"]
    ocr_tr = pd.concat([pd.read_csv(D / f"ocr_train_L{l}_preprocessed.csv")[cols] for l in (2, 3)])
    ocr_dev = pd.concat([pd.read_csv(D / f"ocr_dev_L{l}_preprocessed.csv")[cols] for l in (2, 3)])
    models = {
        "M0_base_clean": train("M0", clean_tr[cols], clean_dev[cols], a, device),
        "M1_ocr_aware": train("M1", pd.concat([clean_tr[cols], ocr_tr]), pd.concat([clean_dev[cols], ocr_dev]), a, device),
    }
    res = {"model": a.model, "seed": a.seed, "dev_auc": {k: v[2] for k, v in models.items()}, "test": {}, "abstention": {}}
    preds = []
    for lvl in LEVELS:
        for mode in ("raw", "preprocessed"):
            df = pd.read_csv(D / f"ocr_test_L{lvl}_{mode}.csv")
            y = df.label.values
            for name, (tok, model, _) in models.items():
                p = predict(model, loader(df, tok, a.max_len, 64, False), device)
                key = f"L{lvl}_{mode}"
                res["test"].setdefault(key, {})[name] = {"n": int(len(y)), "auc": auc(y, p),
                                                          "accuracy": float(accuracy_score(y, (p >= 0.5).astype(int)))}
                if mode == "preprocessed":
                    mconf = np.maximum(p, 1 - p)
                    oconf = df.min_conf.values / 100.0
                    res["abstention"].setdefault(key, {})[name] = {
                        "model_confidence_only": risk_coverage(y, p, mconf),
                        "ocr_confidence_only": risk_coverage(y, p, oconf),
                        "combined_model_x_ocr": risk_coverage(y, p, mconf * oconf)}
                preds.append(pd.DataFrame({"level": lvl, "mode": mode, "model": name, "label": y, "p": p,
                                           "min_conf": df.min_conf.values}))
                print(key, name, res["test"][key][name], flush=True)
    out = HERE / "results"; out.mkdir(exist_ok=True)
    (out / "results_cv.json").write_text(json.dumps(res, indent=2))
    pd.concat(preds).to_csv(out / "test_predictions.csv", index=False)
    print("saved", out / "results_cv.json")


if __name__ == "__main__":
    main()
