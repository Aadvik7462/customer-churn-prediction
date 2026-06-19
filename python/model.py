import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# ----------------------------
# 1. LOAD DATA
# ----------------------------
df = pd.read_csv("data/cleaned_telco_churn.csv")
print("Dataset Loaded Successfully!\n")

# Convert target variable
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# ----------------------------
# 2. SPLIT FEATURES
# ----------------------------
X = df.drop(["customerID", "Churn"], axis=1)
y = df["Churn"]

# Identify categorical and numerical columns
cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
num_cols = X.select_dtypes(exclude=["object", "string"]).columns.tolist()

# ----------------------------
# 3. PREPROCESSING
# ----------------------------
numeric_transformer = Pipeline(steps=[
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols)
    ]
)

# ----------------------------
# 4. MODEL
# ----------------------------
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

# ----------------------------
# 5. TRAIN TEST SPLIT
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ----------------------------
# 6. TRAIN MODEL
# ----------------------------
print("Training model...\n")

model.fit(X_train, y_train)

# ----------------------------
# 7. SAVE MODEL
# ----------------------------
joblib.dump(model, "model/churn_model.pkl")
print("Model saved successfully!\n")

# ----------------------------
# 8. EVALUATE MODEL
# ----------------------------
y_pred = model.predict(X_test)

print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ----------------------------
# 9. FEATURE IMPORTANCE
# ----------------------------
feature_names = model.named_steps["preprocessor"].get_feature_names_out()

# Remove num__ and cat__ prefixes
feature_names = [
    name.replace("num__", "").replace("cat__", "")
    for name in feature_names
]
coefficients = model.named_steps["classifier"].coef_[0]

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": coefficients
})

feature_importance["AbsImportance"] = feature_importance["Importance"].abs()

feature_importance = feature_importance.sort_values(
    by="AbsImportance",
    ascending=False
)

print("\n==============================")
print("TOP 15 FEATURES DRIVING CHURN")
print("==============================\n")

print(feature_importance.head(15)[["Feature", "Importance"]])

# Optional: Save feature importance to CSV
feature_importance.to_csv(
    "model/feature_importance.csv",
    index=False
)

print("\nFeature importance saved to model/feature_importance.csv")