CLINICAL CONTRADICTION DETECTION - BASE PAPER EXTENDED WITH A COMPUTER-VISION STAGE

Base paper : Makhervaks et al., "Clinical Contradiction Detection", EMNLP 2023 (BERT cross-encoder, AUC).
Base data  : ManConCorpus (cardiovascular claims, the paper's Cardio test source), data/corpus.xml.
Our addition (novelty):
  1. CV stage  : each claim is rendered on a document-page image, degraded at 4 severities, cleaned with an OpenCV
                 pipeline (denoise, upscale, deskew, binarise) and read with Tesseract with word confidences.
                 NOTE: these pages are DERIVED from text (rendered then degraded in software), not real scans.
  2. OCR-aware model : the BERT model is also fine-tuned on OCR text, so it tolerates reading errors.
  3. OCR-confidence abstention : pairs whose words were read with low confidence are deferred to a human.

Files
  prepare_data.py   (in ../base_paper)   builds claim pairs split by review
  run_cv.py         render + degrade + preprocess + OCR every claim   (writes data/ocr_claims.jsonl)
  cv_report.py      CER / WER / confidence per level, with and without preprocessing
  build_pairs.py    OCR text pair files per split, level and mode
  train_eval_cv.py  trains M0 (base, clean) and M1 (OCR-aware), evaluates on OCR text, risk-coverage (run on Colab)
Run order: run_cv.py -> cv_report.py -> build_pairs.py -> train_eval_cv.py

Results viewer (for the presentation):   streamlit run results_app.py
Confidence intervals (needs results/test_predictions.csv from Colab):   python bootstrap_ci.py
