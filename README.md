# RiskLens – Smart Fraud Detection

RiskLens is an AI-based tool that helps detect suspicious or high-risk transactions in real time. Many small businesses and payment platforms struggle to catch fraudulent transactions manually, leading to financial losses. RiskLens analyzes transaction patterns (amount, hour of day, device, location) and flags unusual activity using **rule-based logic combined with a simple machine learning model (Isolation Forest)**, helping reduce fraud losses and improve trust in the payment system.

## How it works
1. **Rule-based check** – flags transactions that are obviously risky based on common-sense rules (e.g. high amount + new device + odd hour).
2. **ML-based check** – an Isolation Forest model learns what "normal" transactions look like and flags ones that don't fit the pattern (anomalies).
3. **Combined risk score** – transactions flagged by both checks are marked `HIGH RISK`, by one check `MEDIUM RISK`, otherwise `LOW RISK`.

## How to run
```bash
pip install pandas numpy scikit-learn
python risklens.py
```

This will print the flagged transactions and save full results to `risklens_results.csv`.

## Tech stack
- Python
- pandas / numpy
- scikit-learn (Isolation Forest)

## Track
Razorpay AI Builder Internship 2026 – Track 2: AI Risk Manager

## Build Challenges & Technical Obstacles
- Choosing which features (amount, device, location, time) meaningfully indicate risk without needing huge real-world datasets.
- Balancing rule-based logic (explainable but rigid) with ML-based anomaly detection (flexible but a "black box") so the tool is both accurate and easy to explain.
- Tuning the anomaly detection sensitivity (`contamination` parameter) so it flags real risks without over-flagging normal transactions.

## What issues did you face while building, and how did you solve them?
Initially the ML model alone flagged too many normal transactions as risky. I solved this by combining it with simple rule-based checks and only marking a transaction as `HIGH RISK` when both the rules and the model agreed, which reduced false positives significantly.
