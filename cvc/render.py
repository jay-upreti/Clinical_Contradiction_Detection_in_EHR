"""Render a claim as a document-page image and degrade it at four severities (0 clean render ... 3 severe).

These images are DERIVED from text (rendered, then degraded in software). They are not scans of real documents.
"""
import textwrap

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", "DejaVuSerif.ttf", "C:/Windows/Fonts/georgia.ttf", "C:/Windows/Fonts/times.ttf"]
FONT = FONTS[0]
LEVELS = {
    0: dict(blur=0.0, noise=0.0, rot=0.0, contrast=1.0, jpeg=None, sp=0.0, shade=0.0),
    1: dict(blur=0.8, noise=8.0, rot=0.8, contrast=0.92, jpeg=70, sp=0.0, shade=0.05),
    2: dict(blur=1.1, noise=14.0, rot=1.5, contrast=0.82, jpeg=45, sp=0.002, shade=0.12),
    3: dict(blur=1.4, noise=19.0, rot=2.5, contrast=0.72, jpeg=35, sp=0.004, shade=0.2),
}


def render_claim(text: str, size: int = 24, width: int = 1300, font_path: str = FONT) -> np.ndarray:
    font = None
    for cand in [font_path] + FONTS:
        try:
            font = ImageFont.truetype(cand, size)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default(size)
    lines = textwrap.wrap(text, width=int(width / (size * 0.62)))
    h = 60 + len(lines) * int(size * 1.6)
    img = Image.new("L", (width, h), 255)
    d = ImageDraw.Draw(img)
    y = 30
    for ln in lines:
        d.text((40, y), ln, fill=20, font=font)
        y += int(size * 1.6)
    return np.asarray(img)


def degrade(gray: np.ndarray, level: int, seed: int) -> np.ndarray:
    p = LEVELS[level]
    if level == 0:
        return gray
    rng = np.random.default_rng(seed)
    a = gray.astype(np.float32)
    h, w = a.shape
    a = 255 - (255 - a) * p["contrast"]                              # faded ink
    if p["shade"]:                                                   # uneven illumination
        ramp = np.linspace(1 - p["shade"], 1.0, w)[None, :] if rng.random() < 0.5 else np.linspace(1.0, 1 - p["shade"], w)[None, :]
        a = a * ramp
    if p["blur"]:
        a = cv2.GaussianBlur(a, (0, 0), p["blur"])
    a = a + rng.normal(0, p["noise"], a.shape)
    a = np.clip(a, 0, 255)
    if p["sp"]:
        m = rng.random(a.shape)
        a[m < p["sp"] / 2] = 0
        a[m > 1 - p["sp"] / 2] = 255
    ang = float(rng.uniform(-p["rot"], p["rot"]))
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    a = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    a = a.astype(np.uint8)
    if p["jpeg"]:
        ok, buf = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, p["jpeg"]])
        a = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return a
