"""Automated checks for the web app and API.

Start the API first (uvicorn api:app --port 8000), then run from the app/ folder:  python test_app.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests

import app as webapp

API = "http://127.0.0.1:8000"
results = []


def check(name, ok):
    results.append(bool(ok))
    print(("PASS  " if ok else "FAIL  ") + name)


FORM = dict(category=5, day_of_week=3, month=6, sale_amount=1.0, sales_lag1=1.2, sales_avg7=1.1,
            stockout_rate7=0.4, stock_hour6_22_cnt=3, discount=1.0, precpt=2.0, avg_temperature=22,
            avg_humidity=74, avg_wind_level=1.6, holiday_flag=0, activity_flag=0)

# ---- Web application: authentication, validation, workflow
client = webapp.app.test_client()
check("Unauthenticated / redirects to login", client.get("/").status_code == 302)
check("Unauthenticated /predict redirects to login", client.post("/predict", data={}).status_code == 302)
check("Wrong password rejected",
      b"Invalid username or password" in client.post("/login", data={"username": "manager", "password": "nope"}).data)
check("Unknown user rejected",
      b"Invalid username or password" in client.post("/login", data={"username": "ghost", "password": "x"}).data)
check("Valid login accepted",
      client.post("/login", data={"username": "manager", "password": "stock123"}).status_code == 302)
check("Input page lists product categories from the API", b"Category 5" in client.get("/").data)
check("Valid input returns the result page",
      b"Prediction result" in client.post("/predict", data=FORM).data)
check("Out-of-range input rejected by the API",
      b"rejected" in client.post("/predict", data=dict(FORM, avg_humidity=500), follow_redirects=True).data)
check("Non-numeric input rejected",
      b"valid numbers" in client.post("/predict", data=dict(FORM, sales_avg7="abc"), follow_redirects=True).data)
check("Missing fields rejected",
      b"valid numbers" in client.post("/predict", data={"category": "5"}, follow_redirects=True).data)
client.get("/logout")
check("Logout clears the session", client.get("/").status_code == 302)

# ---- Behaviour when the model service is down
real_url = webapp.API_URL
webapp.API_URL = "http://127.0.0.1:9"
down = webapp.app.test_client()
down.post("/login", data={"username": "staff", "password": "retail123"})
check("API down: friendly message on the input page", b"Cannot reach the prediction service" in down.get("/").data)
check("API down: friendly message on prediction",
      b"Cannot reach the prediction service" in down.post("/predict", data=FORM, follow_redirects=True).data)
webapp.API_URL = real_url

# ---- Business rules
check("Business rules: Low / Medium / High / Critical",
      [webapp.recommend(p, h, 1.2)["level"] for p, h in [(.3, 0), (.55, 0), (.7, 0), (.3, 9)]]
      == ["Low", "Medium", "High", "Critical"])

# ---- API output equals the model's own output (only runs if the processed test data is present)
data_file = Path(__file__).parent.parent / "data" / "test_processed.csv"
if data_file.exists():
    base = Path(__file__).parent
    scaler, num_cols = joblib.load(base / "scaler.joblib"), joblib.load(base / "num_cols.joblib")
    features, model = joblib.load(base / "features.joblib"), joblib.load(base / "model.joblib")
    rows = pd.read_csv(data_file).sample(100, random_state=1)
    raw = pd.DataFrame(scaler.inverse_transform(rows[num_cols]), columns=num_cols, index=rows.index)
    direct = model.predict_proba(rows[features])[:, 1]
    via_api = []
    for idx, r in raw.iterrows():
        body = {k: float(r[k]) for k in num_cols}
        body["month"] = int(round(r["month"]))
        for k in ("sale_amount", "sales_lag1", "sales_avg7", "stockout_rate7", "stock_hour6_22_cnt", "precpt", "avg_wind_level"):
            body[k] = max(body[k], 0.0)
        body["stockout_rate7"] = min(body["stockout_rate7"], 1.0)
        body["discount"] = min(max(body["discount"], 0.01), 1.0)
        body["category"] = next(int(c.split("_")[-1]) for c in features
                                if c.startswith("first_category_id_") and rows.loc[idx, c] == 1)
        body["day_of_week"] = next(int(c.split("_")[-1]) for c in features
                                   if c.startswith("day_of_week_") and rows.loc[idx, c] == 1)
        body["holiday_flag"], body["activity_flag"] = int(rows.loc[idx, "holiday_flag"]), int(rows.loc[idx, "activity_flag"])
        via_api.append(requests.post(f"{API}/predict", json=body, timeout=10).json()["probability"])
    check("API predictions match the model on 100 real test rows (difference < 0.0001)",
          np.abs(np.array(via_api) - direct).max() < 1e-4)
else:
    print("SKIP  API-vs-model comparison (data/test_processed.csv not found)")

print(f"\n{sum(results)} of {len(results)} checks passed")
