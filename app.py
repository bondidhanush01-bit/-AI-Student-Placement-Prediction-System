# ==========================================================
# AI Student Placement Prediction System
# Flask Web Application
# ==========================================================

from flask import Flask, render_template, request
import joblib
import pandas as pd

# ------------------------------
# Create Flask Application
# ------------------------------

app = Flask(__name__)

# ------------------------------
# Load Trained Model + Encoders
# ------------------------------

model = joblib.load("placement_model.pkl")
encoders = joblib.load("label_encoders.pkl")

# Column order must match X in train_model.py exactly
FEATURE_COLUMNS = [
    "gender",
    "ssc_p",
    "hsc_p",
    "degree_p",
    "workex",
    "specialisation",
    "mba_p",
]

print("Machine Learning Model Loaded Successfully")

# ==========================================================
# Home Page
# ==========================================================

@app.route("/")
def home():
    return render_template("index.html")

# ==========================================================
# Prediction Route
# ==========================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:
        gender = request.form["gender"]
        ssc = float(request.form["ssc"])
        hsc = float(request.form["hsc"])
        degree = float(request.form["degree"])
        workex = request.form["workex"]
        specialization = request.form["specialization"]
        mba = float(request.form["mba"])

        # ----------------------------------------
        # Encode text fields using the SAME encoders
        # that were fit during training
        # ----------------------------------------

        gender_enc = encoders["gender"].transform([gender])[0]
        workex_enc = encoders["workex"].transform([workex])[0]
        spec_enc = encoders["specialisation"].transform([specialization])[0]

        # ----------------------------------------
        # Build feature array in the exact training order
        # ----------------------------------------

        row = {
            "gender": gender_enc,
            "ssc_p": ssc,
            "hsc_p": hsc,
            "degree_p": degree,
            "workex": workex_enc,
            "specialisation": spec_enc,
            "mba_p": mba,
        }

        data = pd.DataFrame([[row[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)

        # ----------------------------------------
        # Prediction
        # ----------------------------------------

        prediction = model.predict(data)[0]
        proba = model.predict_proba(data)[0]
        confidence = round(max(proba) * 100, 1)

        status_label = encoders["status"].inverse_transform([prediction])[0]

        if status_label == "Placed":
            result = "Congratulations! You are likely to be Placed."
        else:
            result = "You are currently less likely to be Placed."

        return render_template(
            "result.html",
            prediction=result,
            status=status_label,
            confidence=confidence,
        )

    except Exception as e:
        return f"Error : {e}"

# ==========================================================
# Run Flask
# ==========================================================

if __name__ == "__main__":
    app.run(debug=True)
