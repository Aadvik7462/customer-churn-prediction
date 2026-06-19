from flask import Flask, render_template, request, Response
import joblib
import pandas as pd

app = Flask(__name__)

# ===========================
# Load trained model
# ===========================
model = joblib.load("model/churn_model.pkl")

# ===========================
# Global Counters
# ===========================
total_predictions = 0
churn_count = 0
not_churn_count = 0

# Phase 7: Prediction History
prediction_history = []


def get_feature_importance():
    try:
        fi = pd.read_csv("model/feature_importance.csv")

        fi["Feature"] = fi["Feature"].str.replace("num__", "", regex=False)
        fi["Feature"] = fi["Feature"].str.replace("cat__", "", regex=False)

        if "AbsImportance" not in fi.columns:
            fi["AbsImportance"] = fi["Importance"].abs()

        top = fi.sort_values("AbsImportance", ascending=False).head(10)

        return top["Feature"].tolist(), top["AbsImportance"].round(4).tolist()

    except Exception:
        return [], []


@app.route("/")
def home():
    features, importances = get_feature_importance()

    return render_template(
        "index.html",
        total=total_predictions,
        churn=churn_count,
        notChurn=not_churn_count,
        features=features,
        importances=importances,
        history=prediction_history
    )


@app.route("/predict", methods=["POST"])
def predict():

    global total_predictions, churn_count, not_churn_count, prediction_history

    input_data = {
        "gender": request.form["gender"],
        "SeniorCitizen": int(request.form["SeniorCitizen"]),
        "Partner": request.form["Partner"],
        "Dependents": request.form["Dependents"],
        "tenure": float(request.form["tenure"]),
        "PhoneService": request.form["PhoneService"],
        "MultipleLines": request.form["MultipleLines"],
        "InternetService": request.form["InternetService"],
        "OnlineSecurity": request.form["OnlineSecurity"],
        "OnlineBackup": request.form["OnlineBackup"],
        "DeviceProtection": request.form["DeviceProtection"],
        "TechSupport": request.form["TechSupport"],
        "StreamingTV": request.form["StreamingTV"],
        "StreamingMovies": request.form["StreamingMovies"],
        "Contract": request.form["Contract"],
        "PaperlessBilling": request.form["PaperlessBilling"],
        "PaymentMethod": request.form["PaymentMethod"],
        "MonthlyCharges": float(request.form["MonthlyCharges"]),
        "TotalCharges": float(request.form["TotalCharges"])
    }

    df = pd.DataFrame([input_data])

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1] * 100

    total_predictions += 1

    if prediction == 1:
        churn_count += 1
        result = "⚠ Customer Will Churn"
        result_class = "danger"
        short_result = "Churn"
    else:
        not_churn_count += 1
        result = "✅ Customer Will Not Churn"
        result_class = "success"
        short_result = "Not Churn"

    if probability >= 60:
        risk = "🔴 High Risk"
        recommendation = "Offer discounts, loyalty rewards, or retention plans."
    elif probability >= 30:
        risk = "🟡 Medium Risk"
        recommendation = "Contact customer with offers and improve support."
    else:
        risk = "🟢 Low Risk"
        recommendation = "Customer is loyal. Maintain engagement."

    # ===========================
    # Phase 10: Business Insights
    # ===========================
    if input_data["Contract"] == "Month-to-month":
        driver = "Month-to-Month Contract"
        insight = "Customers with month-to-month contracts are more likely to churn because they can leave easily."
        action = "Offer annual or two-year contract discounts to improve retention."

    elif input_data["tenure"] < 12:
        driver = "Low Tenure"
        insight = "New customers are more likely to churn because they have not developed long-term loyalty."
        action = "Improve onboarding, provide welcome offers, and follow up regularly."

    elif input_data["TechSupport"] == "No":
        driver = "No Technical Support"
        insight = "Customers without technical support may leave when they face unresolved service issues."
        action = "Offer free or discounted tech support plans."

    elif input_data["InternetService"] == "Fiber optic":
        driver = "Fiber Optic Service"
        insight = "Fiber optic customers may have higher expectations regarding speed, price, and service quality."
        action = "Review pricing, provide service assurance, and offer loyalty benefits."

    elif input_data["PaymentMethod"] == "Electronic check":
        driver = "Electronic Check Payment"
        insight = "Customers using electronic check often show higher churn tendency in telecom churn datasets."
        action = "Encourage automatic bank transfer or credit card payment with small incentives."

    else:
        driver = "Stable Customer Profile"
        insight = "No major churn-driving factor is strongly visible from the selected customer details."
        action = "Continue regular engagement and maintain good service quality."

    prediction_history.insert(0, {
        "id": total_predictions,
        "result": short_result,
        "probability": round(probability, 2),
        "risk": risk,
        "contract": input_data["Contract"],
        "tenure": input_data["tenure"],
        "monthly": input_data["MonthlyCharges"]
    })

    prediction_history = prediction_history[:10]

    features, importances = get_feature_importance()

    return render_template(
        "index.html",
        prediction=result,
        probability=round(probability, 2),
        risk=risk,
        recommendation=recommendation,
        result_class=result_class,
        total=total_predictions,
        churn=churn_count,
        notChurn=not_churn_count,
        features=features,
        importances=importances,
        history=prediction_history,
        driver=driver,
        insight=insight,
        action=action
    )


# ===========================
# Phase 8: Download CSV Report
# ===========================
@app.route("/download")
def download_report():

    csv_data = "ID,Result,Probability,Risk,Contract,Tenure,Monthly Charges\n"

    for item in prediction_history:
        csv_data += (
            f"{item['id']},"
            f"{item['result']},"
            f"{item['probability']}%,"
            f"{item['risk']},"
            f"{item['contract']},"
            f"{item['tenure']},"
            f"{item['monthly']}\n"
        )

    return Response(
        csv_data,
        mimetype="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=prediction_history.csv"
        }
    )


if __name__ == "__main__":
    app.run(debug=True)