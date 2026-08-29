"""
RiskLens - Smart Fraud Detection
----------------------------------
A beginner-friendly AI tool that flags suspicious transactions.

How it works:
1. We create/load transaction data (amount, hour of day, is_new_device, is_new_location)
2. RULE-BASED CHECK: simple common-sense rules flag obviously risky transactions
   (e.g. very high amount + new device + odd hour)
3. ML CHECK: a simple machine learning model (Isolation Forest) learns what
   "normal" transactions look like and flags ones that don't fit the pattern
4. We combine both checks into a final risk flag

Run this file with:  python risklens.py
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

# -----------------------------------------------------------
# STEP 1: Create sample transaction data
# (In a real project, you'd load this from a CSV of real transactions)
# -----------------------------------------------------------
def generate_sample_data(n=200, seed=42):
    rng = np.random.default_rng(seed)

    data = pd.DataFrame({
        "transaction_id": range(1, n + 1),
        "amount": rng.normal(2000, 800, n).clip(50, None).round(2),
        "hour_of_day": rng.integers(0, 24, n),
        "is_new_device": rng.choice([0, 1], n, p=[0.85, 0.15]),
        "is_new_location": rng.choice([0, 1], n, p=[0.9, 0.1]),
    })

    # Inject a handful of obviously fraudulent-looking transactions
    fraud_indices = rng.choice(n, size=8, replace=False)
    data.loc[fraud_indices, "amount"] = rng.uniform(15000, 50000, len(fraud_indices))
    data.loc[fraud_indices, "hour_of_day"] = rng.integers(1, 4, len(fraud_indices))
    data.loc[fraud_indices, "is_new_device"] = 1
    data.loc[fraud_indices, "is_new_location"] = 1

    return data


# -----------------------------------------------------------
# STEP 2: Rule-based risk check (simple, explainable logic)
# -----------------------------------------------------------
def apply_rule_based_check(df):
    df = df.copy()
    df["rule_flag"] = (
        (df["amount"] > 10000) &
        (df["is_new_device"] == 1) &
        ((df["hour_of_day"] < 6) | (df["is_new_location"] == 1))
    ).astype(int)
    return df


# -----------------------------------------------------------
# STEP 3: ML-based anomaly detection
# Isolation Forest learns what "normal" transactions look like
# and flags the ones that stand out as different (anomalies).
# -----------------------------------------------------------
def apply_ml_check(df, contamination=0.05):
    df = df.copy()
    features = df[["amount", "hour_of_day", "is_new_device", "is_new_location"]]

    model = IsolationForest(contamination=contamination, random_state=42)
    predictions = model.fit_predict(features)  # -1 = anomaly, 1 = normal

    df["ml_flag"] = (predictions == -1).astype(int)
    return df


# -----------------------------------------------------------
# STEP 4: Combine both checks into a final risk score/flag
# -----------------------------------------------------------
def combine_checks(df):
    df = df.copy()
    df["risk_score"] = df["rule_flag"] + df["ml_flag"]  # 0, 1, or 2
    df["final_flag"] = df["risk_score"].apply(
        lambda x: "HIGH RISK" if x == 2 else ("MEDIUM RISK" if x == 1 else "LOW RISK")
    )
    return df


# -----------------------------------------------------------
# MAIN
# -----------------------------------------------------------
def main():
    print("RiskLens - Smart Fraud Detection\n" + "-" * 40)

    df = generate_sample_data()
    df = apply_rule_based_check(df)
    df = apply_ml_check(df)
    df = combine_checks(df)

    flagged = df[df["final_flag"] != "LOW RISK"].sort_values("risk_score", ascending=False)

    print(f"\nTotal transactions analyzed: {len(df)}")
    print(f"Flagged as risky: {len(flagged)}\n")

    print(flagged[["transaction_id", "amount", "hour_of_day",
                    "is_new_device", "is_new_location", "final_flag"]].to_string(index=False))

    # Save results to a CSV so you can show/open it in your demo video
    df.to_csv("risklens_results.csv", index=False)
    print("\nFull results saved to risklens_results.csv")


if __name__ == "__main__":
    main()
