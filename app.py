import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template, request
from jinja2 import ChoiceLoader, FileSystemLoader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "sym.pkl")

app = Flask(__name__)

# Look for index.html in templates/ first, then fall back to the repo root
app.jinja_loader = ChoiceLoader([
    FileSystemLoader(os.path.join(BASE_DIR, "templates")),
    FileSystemLoader(BASE_DIR),
])

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Field name -> (label, min, max, is_integer)
FIELDS = {
    "Square_Footage": ("Square Footage", 300, 10000, False),
    "Num_Bedrooms": ("Bedrooms", 1, 10, True),
    "Num_Bathrooms": ("Bathrooms", 1, 10, True),
    "Year_Built": ("Year Built", 1800, 2030, True),
    "Lot_Size": ("Lot Size (acres)", 0, 50, False),
    "Garage_Size": ("Garage Size (cars)", 0, 6, True),
    "Neighborhood_Quality": ("Neighborhood Quality (1-10)", 1, 10, True),
}
FEATURES = list(model.feature_names_in_)


def parse_inputs(data):
    values = {}
    for name in FEATURES:
        label, lo, hi, _ = FIELDS.get(name, (name, None, None, False))
        raw = data.get(name)
        if raw in (None, ""):
            raise ValueError(f"{label} is required.")
        try:
            val = float(raw)
        except ValueError:
            raise ValueError(f"{label} must be a number.")
        if lo is not None and not (lo <= val <= hi):
            raise ValueError(f"{label} must be between {lo} and {hi}.")
        values[name] = val
    return values


def predict_price(values):
    df = pd.DataFrame([values], columns=FEATURES)
    return float(model.predict(df)[0])


@app.route("/")
def index():
    return render_template("index.html", fields=FIELDS)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or request.form
    try:
        price = predict_price(parse_inputs(data))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(price=round(max(price, 0), 2), raw=round(price, 2))


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
