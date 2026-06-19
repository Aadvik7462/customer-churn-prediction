import pandas as pd

# Load dataset
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Original Shape:")
print(df.shape)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

print("\nMissing Values After Conversion:")
print(df.isnull().sum())

# Remove rows with missing TotalCharges
df = df.dropna()

print("\nShape After Cleaning:")
print(df.shape)

print("\nData Types:")
print(df.dtypes)
# Save cleaned dataset
df.to_csv("data/cleaned_telco_churn.csv", index=False)

print("\nClean dataset saved successfully!")