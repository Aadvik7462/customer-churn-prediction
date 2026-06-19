import pandas as pd

df = pd.read_csv("data/cleaned_telco_churn.csv")

# Convert target to numeric
df["Churn_Flag"] = df["Churn"].map({"Yes": 1, "No": 0})

# ---------------------------
# 1. Overall churn
# ---------------------------
print("\n=== OVERALL CHURN ===")
print(df["Churn"].value_counts())
print(df["Churn"].value_counts(normalize=True) * 100)

# ---------------------------
# 2. Churn vs Contract
# ---------------------------
print("\n=== CHURN BY CONTRACT TYPE ===")
print(df.groupby("Contract")["Churn_Flag"].mean().sort_values(ascending=False))

# ---------------------------
# 3. Churn vs Monthly Charges
# ---------------------------
print("\n=== MONTHLY CHARGES BY CHURN ===")
print(df.groupby("Churn")["MonthlyCharges"].mean())

# ---------------------------
# 4. Churn vs Tenure
# ---------------------------
print("\n=== TENURE BY CHURN ===")
print(df.groupby("Churn")["tenure"].mean())