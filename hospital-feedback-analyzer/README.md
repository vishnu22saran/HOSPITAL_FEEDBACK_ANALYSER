# Hospital Feedback Analyzer

> **Disclaimer:** Educational prototype. Not a medical device. Not for clinical use.

A beginner-friendly, 100% Python NLP & ML project built for college coursework.
It analyzes patient feedback locally on CPU (no GPU, no paid APIs, no internet needed after installing packages) to produce:

- **Sentiment classification** (`positive` / `neutral` / `negative`) with confidence score
- **Multi-label department detection** (`Emergency`, `Nursing`, `Doctors`, `Billing`, `Pharmacy`, `Cleanliness/Facilities`, `Food`, `Waiting Time`)
- **Urgency / patient-safety alerts** (combines recall-tuned ML with keyword safety rules)
- **Top keywords & topics** per department (TF-IDF bigrams + RAKE-style phrase extraction)
- **Summary report** with counts, trends, top 5 complaints/praises, and **exactly 3 recommended actions**
- **Streamlit web dashboard**, **CLI tool**, and **pytest unit tests**

## Folder Structure

```text
hospital-feedback-analyzer/
├── requirements.txt
├── README.md
├── config.py            # labels, departments, keywords, paths, SLA & owners
├── data_gen.py          # synthetic dataset generator (CLI)
├── preprocess.py        # cleaning, tokenization, stopwords, typo normalization
├── train.py             # trains sentiment + department + urgency models
├── analyzer.py          # HospitalFeedbackAnalyzer class (predict, predict_batch)
├── keywords.py          # TF-IDF / RAKE-style keyword and topic extraction
├── report.py            # summary report + exactly 3 recommended actions
├── cli.py               # command-line interface (argparse)
├── dashboard.py         # Streamlit dashboard
├── tests/
│   ├── test_preprocess.py
│   ├── test_analyzer.py
│   └── test_report.py
├── data/                # generated CSV
├── models/              # saved .joblib files, metrics.json, confusion_matrix.png
└── reports/             # exported CSV and Markdown reports
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate     # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> Note: `preprocess.py` uses a curated stopword list (excluding negations) and works offline without downloading NLTK data. If `nltk` English stopwords are already cached locally, it automatically reuses them. The `wordcloud` package is optional; when omitted, the dashboard shows a Plotly bar chart.

## Quick Start (Run in Order)

```bash
# 1. Generate 1,500 synthetic patient feedback records (seed=42)
python data_gen.py --samples 1500 --seed 42 --output data/feedback.csv

# 2. Train ML models and compare against VADER baseline
python train.py --data data/feedback.csv

# 3. Analyze a single feedback via CLI
python cli.py analyze "Waited 5 hours in the ER and nobody helped me"

# 4. Run batch prediction and generate a Markdown summary report
python cli.py batch data/feedback.csv --out reports/results.csv
python cli.py report data/feedback.csv --out reports/summary_report.md

# 5. Launch the interactive Streamlit web application
streamlit run test.py

# 6. Run unit tests
pytest
```

## Sample CLI Output

```text
=== Feedback Analysis ===
Text          : Waited 5 hours in the ER and nobody helped me
Sentiment     : NEGATIVE (confidence: 0.94)
Departments   : Emergency, Waiting Time
Urgent        : YES - URGENT ALERT (score: 0.96)
Priority      : urgent | Respond within: 1h
Owner         : Patient Safety Officer
Keywords      : nobody helped, waited 5 hours, er
Model Used    : ml
```

## Model Metrics (Update After Running `train.py`)

| Task | Model | Accuracy / Subset Acc | Macro-F1 | Micro-F1 | Recall (Urgent) |
|---|---|---:|---:|---:|---:|
| Sentiment | TF-IDF + Logistic Regression | _TBD_ | _TBD_ | — | — |
| Sentiment (Baseline) | VADER | _TBD_ | _TBD_ | — | — |
| Departments (Multi-label) | TF-IDF + OneVsRest LinearSVC | _TBD_ | _TBD_ | _TBD_ | — |
| Urgency (Binary) | TF-IDF + Logistic Regression (tuned threshold) | _TBD_ | — | — | _>= 0.90 target_ |

## Screenshots

- _Placeholder: `docs/dashboard_overview.png` — KPI cards, sentiment pie chart, department stacked bars_
- _Placeholder: `docs/urgent_alerts.png` — Red-highlighted urgent alert table & "Try it yourself" box_
- _Placeholder: `models/confusion_matrix.png` — Generated automatically by `train.py`_

## Limitations & Ethics

- **Synthetic Data Only:** All generated reviews are template-based and do not reflect real patient records or hospital performance.
- **Possible Bias:** Keyword lists and templates may over- or under-flag certain phrasing styles, dialects, or rare clinical events.
- **Human Review Required:** Every urgent alert and recommended action must be verified by trained hospital staff.
- **Not a Medical Device:** This software is strictly an educational prototype and must not be used for clinical triage or medical decision-making.
- **Privacy:** Although `preprocess.py` strips URLs, emails, and phone numbers, real patient data should never be processed without proper institutional ethics approval and anonymization.

## Future Work

- Train and evaluate on anonymized real-world hospital survey datasets.
- Experiment with transformer models (e.g., DistilBERT / BioClinicalBERT) for subtle phrasing and mixed sentiment.
- Add multilingual support (Hindi, Spanish, regional languages).
- Integrate secure email/Slack escalation alerts for urgent 1-hour SLA items.
- Add explainability highlighting (exact n-grams driving each urgency alert).
