import math
import os
from functools import wraps

import requests
from flask import Flask, flash, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "change-me-in-production")

# Demo accounts (passwords stored hashed). A real system would use a database.
USERS = {
    "manager": generate_password_hash("stock123"),
    "staff": generate_password_hash("retail123"),
}

# Business rules (thresholds can be tuned and justified in the report)
HIGH_RISK = 0.65
MEDIUM_RISK = 0.50
CRITICAL_OUT_HOURS = 8
HORIZON_DAYS = 3

FIELDS = [  # (name, type)
    ("category", int), ("day_of_week", int), ("month", int),
    ("sale_amount", float), ("sales_lag1", float), ("sales_avg7", float),
    ("stockout_rate7", float), ("stock_hour6_22_cnt", float), ("discount", float),
    ("precpt", float), ("avg_temperature", float), ("avg_humidity", float),
    ("avg_wind_level", float), ("holiday_flag", int), ("activity_flag", int),
]


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


def recommend(probability, out_hours, avg_daily_sales):
    """Turn a model probability into a reorder recommendation."""
    demand = avg_daily_sales * HORIZON_DAYS
    if out_hours >= CRITICAL_OUT_HOURS:
        level, action, factor = "Critical", "Already out of stock for much of today. Reorder immediately.", 1.5
    elif probability >= HIGH_RISK:
        level, action, factor = "High", "Reorder now.", 1.3
    elif probability >= MEDIUM_RISK:
        level, action, factor = "Medium", "Schedule a reorder within 2 days.", 1.1
    else:
        level, action, factor = "Low", "No action needed. Keep monitoring.", 0
    return {"level": level, "action": action, "quantity": round(demand * factor, 1)}


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        if username in USERS and check_password_hash(USERS[username], password):
            session["user"] = username
            return redirect(url_for("index"))
        flash("Invalid username or password.")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/")
@login_required
def index():
    try:
        categories = requests.get(f"{API_URL}/categories", timeout=5).json()["categories"]
    except requests.RequestException:
        flash("Cannot reach the prediction service. Is the API running?")
        categories = []
    return render_template("predict.html", categories=categories)


@app.route("/predict", methods=["POST"])
@login_required
def predict():
    try:
        payload = {name: cast(request.form[name]) for name, cast in FIELDS}
    except (KeyError, ValueError):
        flash("Please fill in every field with valid numbers.")
        return redirect(url_for("index"))

    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
    except requests.RequestException:
        flash("Cannot reach the prediction service. Is the API running?")
        return redirect(url_for("index"))

    if resp.status_code != 200:
        flash("Input rejected by the model service. Check the value ranges.")
        return redirect(url_for("index"))

    probability = resp.json()["probability"]
    rec = recommend(probability, payload["stock_hour6_22_cnt"], payload["sales_avg7"])
    return render_template("result.html", probability=probability, rec=rec,
                           payload=payload, horizon=HORIZON_DAYS)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
