Hospital Feedback Analyser

Disclaimer: Educational prototype. Not a medical device. Not for clinical use.

Hospital Feedback Analyser is a beginner-friendly, CPU-only Python NLP & analytics web application for analysing patient hospital feedback, detecting sentiment and department(s), flagging urgent safety concerns, and generating downloadable reports.

Live Public Website: https://hospital-feedback-analyzer-production-7c3e4ed7.up.railway.app
Standalone Offline HTML Edition: index.html (works directly in any browser without Python)
Features
6-Page Hospital Web Dashboard (test.py / dashboard.py):
Patient Feedback: Submit feedback with optional patient name (Anonymous by default) and automatic email/phone PII masking.
Dashboard: KPI cards, sentiment donut chart, department volume/comparison charts, weekly trends, and dynamic top complaints/praises.
Feedback Records: Searchable, filterable table backed by SQLite (data/hospital_feedback.db).
Department Analysis: Breakdown across 4 core departments (Nursing Care, Billing & Administration, Cleanliness & Facilities, Pharmacy & Diagnostics) plus honest Unclassified handling.
Reports & Downloads: Export CSV records, Markdown summaries, and formatted PDF reports (fpdf2).
About Project: Architecture, privacy protections, and limitations.
Urgency & Safety Escalation: Combines ML predictions (when trained models are present) with keyword safety rules (rule-baseline fallback).
Standalone HTML Version (index.html): Pure HTML5 + CSS3 + vanilla JavaScript + SVG charts with browser localStorage persistence.
Quick Start (Local)
