import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

# Load model
model = joblib.load("model/churn_model.pkl")

# Load dataset (needed to rebuild feature names)
df = pd.read_csv("data/cleaned_telco_churn.csv")
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

X = df.drop("Churn", axis=1)

cat_cols = X.select_dtypes(include=["object", "string"]).columns
num_cols = X.select_dtypes(exclude=["object", "string"]).columns

# Get feature names
ohe = model.named_steps["preprocessor"].named_transformers_["cat"]
cat_feature_names = ohe.get_feature_names_out(cat_cols)

all_features = np.concatenate([num_cols, cat_feature_names])

# Get importance
coefficients = model.named_steps["classifier"].coef_[0]

feature_importance = pd.DataFrame({
    "Feature": all_features,
    "Importance": coefficients
})

feature_importance["AbsImportance"] = np.abs(feature_importance["Importance"])
feature_importance = feature_importance.sort_values("AbsImportance", ascending=False)

# Top 15 features
top_features = feature_importance.head(15).copy()
top_features = top_features.sort_values("Importance")

# Plot
plt.figure(figsize=(10, 6))
plt.barh(top_features["Feature"], top_features["Importance"])
plt.title("Top 15 Features Driving Customer Churn")
plt.xlabel("Impact on Churn")
plt.ylabel("Features")
plt.tight_layout()
plt.show()