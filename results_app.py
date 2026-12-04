"""Results viewer for the project. Run:  streamlit run results_app.py"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
R = HERE / "results"

st.set_page_config(page_title="Clinical Contradiction Detection", page_icon=None, layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.6rem;max-width:1180px}
h1,h2,h3{letter-spacing:-.01em}
.hero{background:linear-gradient(120deg,#0f6b7a,#1d8fa3);color:#fff;border-radius:14px;padding:20px 26px;margin-bottom:14px}
.hero h2{color:#fff;margin:0 0 4px 0;font-size:1.55rem}.hero p{margin:0;opacity:.92}
.note{background:#fff7e6;border-left:4px solid #e0a100;padding:10px 14px;border-radius:6px;margin:8px 0}
.good{background:#e8f6ee;border-left:4px solid #1f9d55;padding:10px 14px;border-radius:6px;margin:8px 0}
</style>""", unsafe_allow_html=True)


def load(name):
    p = R / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


cv = load("results_cv.json")
ocr = load("cv_ocr_summary.json")
ci = load("bootstrap_ci.json")
base = load("base_paper_results.json")
samples = json.loads((HERE / "assets" / "samples.json").read_text(encoding="utf-8"))
LVL = {0: "0 clean", 1: "1 mild", 2: "2 moderate", 3: "3 severe"}
MODELS = {"M0_base_clean": "Base model (trained on clean text)", "M1_ocr_aware": "OCR-aware model (also trained on OCR text)"}


def hero(title, sub):
    st.markdown(f"<div class='hero'><h2>{title}</h2><p>{sub}</p></div>", unsafe_allow_html=True)


page = st.sidebar.radio("Pages", ["Overview", "Computer-vision stage", "Contradiction results",
                                  "Deferring uncertain pairs", "Base-paper reproduction", "Limits"], label_visibility="collapsed")

if page == "Overview":
    hero("Clinical Contradiction Detection in Electronic Health Records",
         "Base paper: Makhervaks et al., EMNLP 2023, extended with a computer-vision stage")
    c1, c2, c3 = st.columns(3)
    c1.metric("Cardio test AUC (base approach)", f"{base['test']['cardio_test']['auc']:.3f}" if base else "-")
    c2.metric("OCR error with clean-up, moderate noise", f"{ocr['L2_preprocessed']['cer']*100:.1f}%" if ocr else "-",
              f"raw {ocr['L2_raw']['cer']*100:.1f}%" if ocr else None, delta_color="off")
    if cv:
        raw, pre = cv["test"]["L2_raw"]["M0_base_clean"]["auc"], cv["test"]["L2_preprocessed"]["M0_base_clean"]["auc"]
        c3.metric("AUC at moderate noise with clean-up", f"{pre:.3f}", f"{pre - raw:+.3f} vs raw OCR")
    st.markdown("#### Pipeline")
    st.markdown("**Page image** → OpenCV clean-up (denoise, upscale, deskew, binarise) → Tesseract OCR with word confidences → "
                "**BERT cross-encoder** gives P(contradiction) for a pair of claims → optional deferral of uncertain pairs to a human.")
    st.markdown("#### What is new compared with the base paper")
    st.markdown("- The base paper works on clean text. Here the claims arrive as **page images**, so reading errors matter.\n"
                "- A **computer-vision clean-up** recovers most of the accuracy lost to image noise.\n"
                "- Two further ideas were **tried and did not help** (OCR-aware training and OCR-confidence deferral). They are reported as such.")
    st.markdown("<div class='note'><b>Data.</b> Claims come from ManConCorpus (published research abstracts). The page images are "
                "<b>derived</b>: the text is rendered and then degraded in software. They are not scans of real documents, and no patient "
                "records are used in these results.</div>", unsafe_allow_html=True)

elif page == "Computer-vision stage":
    hero("Computer-vision stage", "Rendered page, degraded, cleaned, then read by OCR")
    c1, c2 = st.columns([1, 3])
    k = c1.selectbox("Claim", list(range(len(samples))), format_func=lambda i: f"Claim {i + 1}")
    lvl = c1.select_slider("Page quality", options=[0, 1, 2, 3], value=2, format_func=lambda v: LVL[v])
    s = samples[k]["levels"][str(lvl)]
    c2.caption("True text: " + samples[k]["text"])
    a, b = st.columns(2)
    a.markdown("**Raw page**"); a.image(str(HERE / s["raw_img"]))
    a.markdown(f"OCR error rate (CER) **{s['cer_raw'] * 100:.1f}%**, mean word confidence {s['conf_raw']:.0f}")
    a.code(s["ocr_raw"] or "(nothing read)", language=None)
    b.markdown("**After clean-up**"); b.image(str(HERE / s["pre_img"]))
    b.markdown(f"OCR error rate (CER) **{s['cer_pre'] * 100:.1f}%**, mean word confidence {s['conf_pre']:.0f}")
    b.code(s["ocr_pre"] or "(nothing read)", language=None)
    st.markdown("#### OCR error over all 255 claims")
    if ocr:
        rows = [{"Page quality": LVL[l], "Raw OCR (CER)": ocr[f"L{l}_raw"]["cer"], "With clean-up (CER)": ocr[f"L{l}_preprocessed"]["cer"],
                 "Confidence with clean-up": ocr[f"L{l}_preprocessed"]["mean_conf"]} for l in range(4)]
        df = pd.DataFrame(rows).set_index("Page quality")
        st.dataframe(df.style.format({"Raw OCR (CER)": "{:.3f}", "With clean-up (CER)": "{:.3f}", "Confidence with clean-up": "{:.0f}"}))
        st.bar_chart(df[["Raw OCR (CER)", "With clean-up (CER)"]].clip(upper=1.0))
        st.caption("CER above 1 means the OCR output is mostly invented text; bars are capped at 1. Severe pages stay mostly unreadable.")

elif page == "Contradiction results":
    hero("Contradiction results", "AUC on the test claim pairs read through OCR")
    if not cv:
        st.warning("results/results_cv.json not found.")
    else:
        rows = []
        for l in range(4):
            r = {"Page quality": LVL[l]}
            for m, mn in (("M0_base_clean", "Base"), ("M1_ocr_aware", "OCR-aware")):
                r[f"{mn}, raw OCR"] = cv["test"][f"L{l}_raw"][m]["auc"]
                r[f"{mn}, with clean-up"] = cv["test"][f"L{l}_preprocessed"][m]["auc"]
            rows.append(r)
        df = pd.DataFrame(rows).set_index("Page quality")
        st.dataframe(df.style.format("{:.3f}"))
        st.line_chart(df)
        raw, pre, cl = (cv["test"]["L2_raw"]["M0_base_clean"]["auc"], cv["test"]["L2_preprocessed"]["M0_base_clean"]["auc"],
                        cv["test"]["L0_raw"]["M0_base_clean"]["auc"])
        st.markdown(f"<div class='good'><b>The clean-up helps.</b> At moderate noise the base model's AUC rises from {raw:.3f} to {pre:.3f}; "
                    f"clean text gives {cl:.3f}, so about {(pre - raw) / (cl - raw) * 100:.0f}% of the loss is recovered.</div>", unsafe_allow_html=True)
        st.markdown("<div class='note'><b>OCR-aware training did not help.</b> Its AUC is slightly lower than the base model at every level; "
                    "with 236 test pairs the two are best treated as equivalent.</div>", unsafe_allow_html=True)
        st.markdown("#### Confidence intervals")
        if ci:
            rows = [{"Comparison": k, "Difference": v["point"], "95% CI (pairs)": f"{v['ci_pairs'][0]:+.3f} to {v['ci_pairs'][1]:+.3f}",
                     "95% CI (reviews)": f"{v['ci_reviews'][0]:+.3f} to {v['ci_reviews'][1]:+.3f}"} for k, v in ci["paired_difference"].items()]
            st.dataframe(pd.DataFrame(rows).set_index("Comparison").style.format({"Difference": "{:+.3f}"}))
            st.caption("Paired AUC differences from a bootstrap. The review-level interval resamples whole reviews (only 6), so it is wide.")
        else:
            st.info("Confidence intervals have not been computed yet (run bootstrap_ci.py on the Colab predictions).")

elif page == "Deferring uncertain pairs":
    hero("Deferring uncertain pairs", "Accuracy on the pairs kept when the least reliable ones go to a human")
    if cv:
        c1, c2 = st.columns(2)
        lvl = c1.select_slider("Page quality", options=[0, 1, 2, 3], value=0, format_func=lambda v: LVL[v])
        m = c2.selectbox("Model", list(MODELS), format_func=lambda x: MODELS[x])
        d = cv["abstention"][f"L{lvl}_preprocessed"][m]
        names = {"model_confidence_only": "Model confidence", "ocr_confidence_only": "OCR confidence",
                 "combined_model_x_ocr": "Model x OCR confidence"}
        df = pd.DataFrame({names[k]: pd.Series(v) for k, v in d.items()})
        df.index = [f"{float(i) * 100:.0f}%" for i in df.index]; df.index.name = "Pairs kept"
        st.line_chart(df)
        st.dataframe(df.style.format("{:.3f}"))
        st.markdown("<div class='note'>The model's own confidence is a useful signal for deferral on readable pages. OCR confidence did "
                    "<b>not</b> improve accuracy, and combining it with the model's confidence was no better than the model alone.</div>",
                    unsafe_allow_html=True)

elif page == "Base-paper reproduction":
    hero("Base-paper reproduction", "BERT Small cross-encoder on ManConCorpus claim pairs (scaled down)")
    if base:
        t = base["test"]
        st.dataframe(pd.DataFrame([
            {"Test set": "Cardio test (236 pairs)", "AUC": t["cardio_test"]["auc"], "Accuracy": t["cardio_test"]["accuracy"]},
            {"Test set": "Hard-Cardio, negation words removed", "AUC": t["cardio_test_hard"]["auc"], "Accuracy": t["cardio_test_hard"]["accuracy"]}
        ]).set_index("Test set").style.format("{:.3f}"))
        st.markdown("With negation words removed the model falls to about chance, so it leans heavily on words such as 'no' and 'not'.")
    st.markdown("<div class='note'>This is a scaled-down reproduction: no SNOMED pretraining and our own split by review, so the numbers "
                "are not directly comparable with the paper's table.</div>", unsafe_allow_html=True)

else:
    hero("Limits", "What these results do and do not show")
    st.markdown("- The page images are **derived** (rendered text, degraded in software), not scans of real documents.\n"
                "- Claims are research findings from abstracts. **No patient records** are used in these results.\n"
                "- One training run (one seed) and 236 test pairs from 6 reviews: small differences are within noise.\n"
                "- Severe pages are nearly unreadable, so every model is close to chance there.\n"
                "- OCR-aware training and OCR-confidence deferral were tried and gave no improvement.\n"
                "- Scores are model outputs and not medical certainty.")
