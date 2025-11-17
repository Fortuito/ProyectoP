# uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
#http://127.0.0.1:8000/docs#/


from pathlib import Path
import json

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

# Rutas base
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

# ----- Cargar modelo de picos de demanda -----
rf_peak = joblib.load(MODELS_DIR / "rf_picos_demanda.joblib")
meta_peak = json.loads((MODELS_DIR / "rf_picos_demanda_meta.json").read_text(encoding="utf-8"))
FEATURES_PEAK = meta_peak["features"]

# ----- Cargar modelo de riesgo de vencimiento (proxy) -----
rf_venc = joblib.load(MODELS_DIR / "rf_riesgo_venc_proxy.joblib")
meta_venc = json.loads((MODELS_DIR / "rf_riesgo_venc_proxy_meta.json").read_text(encoding="utf-8"))
FEATURES_VENC = meta_venc["features"]

app = FastAPI(title="API de Predicción de Inventarios Farmacéuticos")

# --------- Esquemas de entrada ---------
class PeakInput(BaseModel):
    TOTAL: float
    DESABASTECIDOX: float
    SUBSTOCKX: float
    DISPO: float
    PROB_STOCK_PCT: float
    PROB_STOCK_PCT_lag1: float
    PROB_STOCK_PCT_diff1: float
    PROB_STOCK_PCT_ma3: float
    MES: int

class VencInput(BaseModel):
    TOTAL: float
    SOBRESTOCK_PCT: float
    PROB_STOCK_PCT: float
    DISPO: float
    PROB_STOCK_PCT_lag1: float
    PROB_STOCK_PCT_diff1: float
    PROB_STOCK_PCT_ma3: float
    MES: int

# --------- Endpoints ---------
@app.post("/predict/peak")
def predict_peak(data: PeakInput):
    df_in = pd.DataFrame([data.dict()])[FEATURES_PEAK]
    proba = rf_peak.predict_proba(df_in)[0, 1]
    pred = rf_peak.predict(df_in)[0]
    return {
        "peak_next_month_proba": float(proba),
        "peak_next_month_pred": int(pred),
    }

@app.post("/predict/risk_venc")
def predict_risk_venc(data: VencInput):
    df_in = pd.DataFrame([data.dict()])[FEATURES_VENC]
    proba = rf_venc.predict_proba(df_in)[0, 1]
    pred = rf_venc.predict(df_in)[0]
    return {
        "risk_venc_proxy_proba": float(proba),
        "risk_venc_proxy_pred": int(pred),
    }
