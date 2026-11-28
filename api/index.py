import json
import math
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

API_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(API_DIR)
MODEL_DIR = os.path.join(PROJECT_DIR, "model")
PUBLIC_DIR = os.path.join(PROJECT_DIR, "public")

app = Flask(__name__)
CORS(app)

# Load the pipeline and its feature metadata once when the function starts.
pipeline = None
feature_columns = None
clip_bounds = None
model_load_error = None

try:
    with open(os.path.join(MODEL_DIR, "model_meta.json"), encoding="utf-8") as meta_file:
        model_meta = json.load(meta_file)
    feature_columns = model_meta["feature_columns"]
    clip_bounds = model_meta["clip_bounds"]
    pipeline = joblib.load(os.path.join(MODEL_DIR, "churn_pipeline.pkl"))
except Exception as error:
    model_load_error = str(error)

INCOME_VALUES = {
    "Less than $40K": 0,
    "$40K - $60K": 1,
    "$60K - $80K": 2,
    "$80K - $120K": 3,
    "$120K +": 4,
}
ALLOWED_VALUES = {
    "Gender": {"M", "F"},
    "Education_Level": {
        "Doctorate", "Graduate", "High School", "Post-Graduate",
        "Uneducated", "Unknown", "College",
    },
    "Marital_Status": {"Married", "Single", "Divorced", "Unknown"},
    "Income_Category": set(INCOME_VALUES),
    "Card_Category": {"Blue", "Silver", "Gold", "Platinum"},
}
INTEGER_FIELDS = {
    "Customer_Age", "Dependent_count", "Months_on_book",
    "Total_Relationship_Count", "Months_Inactive_12_mon",
    "Contacts_Count_12_mon", "Total_Trans_Ct",
}
FLOAT_FIELDS = {
    "Credit_Limit", "Total_Revolving_Bal", "Avg_Open_To_Buy",
    "Total_Amt_Chng_Q4_Q1", "Total_Trans_Amt",
    "Total_Ct_Chng_Q4_Q1", "Avg_Utilization_Ratio",
}
REQUIRED_FIELDS = INTEGER_FIELDS | FLOAT_FIELDS | set(ALLOWED_VALUES)


def validate_input(data):
    """Validate raw customer fields and return normalized numeric values."""
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object.")

    values = {}
    for field in sorted(REQUIRED_FIELDS):
        if field not in data:
            raise ValueError(f"Missing required field: {field}.")

        value = data[field]
        if field in ALLOWED_VALUES:
            if not isinstance(value, str) or value not in ALLOWED_VALUES[field]:
                options = ", ".join(sorted(ALLOWED_VALUES[field]))
                raise ValueError(f"{field} must be one of: {options}.")
            values[field] = value
        elif field in INTEGER_FIELDS:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{field} must be an integer.")
            values[field] = value
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{field} must be a number.")
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"{field} must be a finite number.")
            values[field] = number

    for field in ("Avg_Open_To_Buy", "Total_Trans_Amt"):
        if values[field] < 0:
            raise ValueError(f"{field} must be zero or greater.")

    return values


def get_clip_limits(field):
    """Read a two-value clip range from the model metadata."""
    bounds = clip_bounds.get(field)
    if isinstance(bounds, dict):
        lower = bounds.get("lower", bounds.get("min"))
        upper = bounds.get("upper", bounds.get("max"))
    elif isinstance(bounds, (list, tuple)) and len(bounds) == 2:
        lower, upper = bounds
    else:
        raise ValueError(f"Invalid or missing clip bounds for {field}.")

    if lower is None or upper is None:
        raise ValueError(f"Invalid or missing clip bounds for {field}.")
    return float(lower), float(upper)


def make_feature_row(values):
    """Apply training preprocessing and return features in model order."""
    transformed = dict(values)
    transformed["Avg_Open_To_Buy"] = math.log1p(values["Avg_Open_To_Buy"])
    transformed["Total_Trans_Amt"] = math.log1p(values["Total_Trans_Amt"])

    for field in ("Total_Amt_Chng_Q4_Q1", "Total_Ct_Chng_Q4_Q1"):
        lower, upper = get_clip_limits(field)
        transformed[field] = min(max(values[field], lower), upper)

    transformed["Income_Category"] = INCOME_VALUES[values["Income_Category"]]
    transformed["Avg_Trans_Value"] = (
        transformed["Total_Trans_Amt"] / (values["Total_Trans_Ct"] + 1)
    )
    transformed["Effective_Utilization"] = (
        values["Total_Revolving_Bal"] / (values["Credit_Limit"] + 1)
    )
    transformed["Engagement_Gap"] = (
        values["Contacts_Count_12_mon"] - values["Months_Inactive_12_mon"]
    )
    transformed["Gender_M"] = int(values["Gender"] == "M")

    # Initialize every expected model column, then populate numerical and dummy features.
    row = {column: 0 for column in feature_columns}
    for name in (
        "Customer_Age", "Dependent_count", "Months_on_book",
        "Total_Relationship_Count", "Months_Inactive_12_mon",
        "Contacts_Count_12_mon", "Credit_Limit", "Total_Revolving_Bal",
        "Avg_Open_To_Buy", "Total_Amt_Chng_Q4_Q1", "Total_Trans_Amt",
        "Total_Trans_Ct", "Total_Ct_Chng_Q4_Q1", "Avg_Utilization_Ratio",
        "Income_Category", "Avg_Trans_Value", "Effective_Utilization",
        "Engagement_Gap", "Gender_M",
    ):
        if name in row:
            row[name] = transformed[name]

    for column in feature_columns:
        for field in ("Marital_Status", "Education_Level", "Card_Category"):
            prefix = f"{field}_"
            if column.startswith(prefix):
                row[column] = int(column[len(prefix):] == values[field])
                break

    return pd.DataFrame([[row[column] for column in feature_columns]], columns=feature_columns)


@app.get("/")
def home():
    return send_from_directory(PUBLIC_DIR, "index.html")


@app.get("/<path:filename>")
def public_file(filename):
    return send_from_directory(PUBLIC_DIR, filename)


@app.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/api/predict")
def predict():
    try:
        values = validate_input(request.get_json(silent=True))
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    try:
        if pipeline is None or feature_columns is None or clip_bounds is None:
            raise RuntimeError(f"Model could not be loaded: {model_load_error}")

        probability = float(pipeline.predict_proba(make_feature_row(values))[0][1])
        churn = probability >= 0.5
        return jsonify({
            "churn": churn,
            "probability": round(probability * 100, 2),
            "label": "Likely to churn" if churn else "Likely to stay",
        })
    except Exception as error:
        return jsonify({"error": str(error)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
