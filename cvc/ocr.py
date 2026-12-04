"""Tesseract OCR returning text plus per-word confidences, and CER/WER against the known source text."""
import re

import numpy as np
import pytesseract
from PIL import Image


def read(gray: np.ndarray, psm: int = 6):
    d = pytesseract.image_to_data(Image.fromarray(gray), lang="eng", config=f"--psm {psm}", output_type=pytesseract.Output.DICT)
    words, confs = [], []
    for t, c in zip(d["text"], d["conf"]):
        t = (t or "").strip()
        if t and float(c) >= 0:
            words.append(t); confs.append(float(c))
    return " ".join(words), confs


def _lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    ref, hyp = " ".join(ref.split()), " ".join(hyp.split())
    return _lev(ref, hyp) / max(1, len(ref))


def wer(ref: str, hyp: str) -> float:
    r, h = ref.split(), hyp.split()
    return _lev(r, h) / max(1, len(r))
