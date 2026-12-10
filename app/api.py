from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE = Path(__file__).parent
model = joblib.load(BASE / "model.joblib")
features = joblib.load(BASE / "features.joblib")
scaler = joblib.load(BASE / "scaler.joblib")
num_cols = joblib.load(BASE / "num_cols.joblib")

CATEGORY_PREFIX = "first_category_id_"
categories = sorted(int(c[len(CATEGORY_PREFIX):]) for c in features if c.startswith(CATEGORY_PREFIX))

app = FastAPI(title="Stockout Prediction API")


class PredictRequest(BaseModel):
    category: int
    day_of_week: int = Field(ge=0, le=6, description="0 = Monday")
    month: int = Field(ge=1, le=12)
    sale_amount: float = Field(ge=0, description="Units sold today")
    sales_lag1: float = Field(ge=0, description="Units sold yesterday")
    sales_avg7: float = Field(ge=0, description="Average daily units, last 7 days")
    stockout_rate7: float = Field(ge=0, le=1, description="Share of last 7 days with a serious stockout")
    stock_hour6_22_cnt: float = Field(ge=0, le=16, description="Out-of-stock hours today (6am-10pm)")
    discount: float = Field(gt=0, le=1, description="Price multiplier, 1.0 = no discount")
    precpt: float = Field(ge=0)
    avg_temperature: float
    avg_humidity: float = Field(ge=0, le=100)
    avg_wind_level: float = Field(ge=0)
    holiday_flag: int = Field(ge=0, le=1)
    activity_flag: int = Field(ge=0, le=1)


@app.get("/health")
def health():
    return {"status": "ok", "n_features": len(features)}


@app.get("/categories")
def get_categories():
    return {"categories": categories}


@app.post("/predict")
def predict(req: PredictRequest):
    cat_col = f"{CATEGORY_PREFIX}{req.category}"
    if cat_col not in features:
        raise HTTPException(status_code=400, detail=f"Unknown category {req.category}")

    row = pd.DataFrame(0.0, index=[0], columns=features)
    for col in num_cols:
        row[col] = getattr(req, col)
    row[num_cols] = scaler.transform(row[num_cols])   # same scaler as training
    row["holiday_flag"] = req.holiday_flag             # not scaled in training
    row["activity_flag"] = req.activity_flag
    row[cat_col] = 1
    row[f"day_of_week_{req.day_of_week}"] = 1

    proba = float(model.predict_proba(row[features])[0, 1])
    return {"probability": round(proba, 4), "prediction": int(proba >= 0.5)}