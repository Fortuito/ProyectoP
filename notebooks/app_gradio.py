#http://127.0.0.1:7860/
import gradio as gr
import joblib
import json
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

# ==== RUTAS Y MODELOS ====
BASE_DIR = Path(".").resolve()   # si estás en el notebook dentro de ProyectoP
MODELS_DIR = BASE_DIR / "models"

# Modelo de picos de demanda
rf_peak = joblib.load(MODELS_DIR / "rf_picos_demanda.joblib")
meta_peak = json.loads((MODELS_DIR / "rf_picos_demanda_meta.json").read_text(encoding="utf-8"))
FEATURES_PEAK = meta_peak["features"]

# Modelo de riesgo de vencimiento (proxy)
rf_venc = joblib.load(MODELS_DIR / "rf_riesgo_venc_proxy.joblib")
meta_venc = json.loads((MODELS_DIR / "rf_riesgo_venc_proxy_meta.json").read_text(encoding="utf-8"))
FEATURES_VENC = meta_venc["features"]


# ==== FUNCIÓN DE FEATURE ENGINEERING  ====
def make_features_from_raw(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Toma un DataFrame con columnas tipo dispo_clean y genera
    todas las features necesarias para los dos modelos.
    """

    df = df_raw.copy()

    # Asegurar tipos
    df["PERIODO"] = pd.to_datetime(df["PERIODO"], errors="coerce")
    df = df.dropna(subset=["PERIODO"])

    # PROB_STOCK_PCT = DESABASTECIDOX + SUBSTOCKX
    if "PROB_STOCK_PCT" not in df.columns:
        df["PROB_STOCK_PCT"] = df["DESABASTECIDOX"] + df["SUBSTOCKX"]

    # SOBRESTOCK_PCT
    df["SOBRESTOCK_PCT"] = df["SOBRESTOCK"] / df["TOTAL"] * 100

    # Mes del año
    df["MES"] = df["PERIODO"].dt.month

    # Ordenar por establecimiento y periodo
    df = df.sort_values(["CODIGO_PRE", "PERIODO"]).reset_index(drop=True)

    # Lags y promedio móvil para PROB_STOCK_PCT
    df["PROB_STOCK_PCT_lag1"] = (
        df.groupby("CODIGO_PRE")["PROB_STOCK_PCT"].shift(1)
    )
    df["PROB_STOCK_PCT_diff1"] = df["PROB_STOCK_PCT"] - df["PROB_STOCK_PCT_lag1"]
    df["PROB_STOCK_PCT_ma3"] = (
        df.groupby("CODIGO_PRE")["PROB_STOCK_PCT"]
          .rolling(window=3, min_periods=1)
          .mean()
          .reset_index(level=0, drop=True)
    )

    return df


# ==== FUNCIÓN QUE USA LOS MODELOS ====
def predict_from_excel(file):
    # Leer archivo (aceptamos CSV o Excel)
    if file.name.endswith(".csv"):
        df_raw = pd.read_csv(file.name)
    else:
        df_raw = pd.read_excel(file.name)

    # Aplicar feature engineering
    df_feat = make_features_from_raw(df_raw)

    # Eliminar filas donde falten lags importantes
    df_feat_model = df_feat.dropna(subset=["PROB_STOCK_PCT_lag1"]).copy()

    # Si no hay suficientes filas válidas:
    if df_feat_model.empty:
        return pd.DataFrame({"mensaje": ["No hay suficientes datos con meses previos para calcular lags."]}), plt.figure()

    # ====== PREDICCIONES MODELO PICO ======
    X_peak = df_feat_model[FEATURES_PEAK]
    proba_peak = rf_peak.predict_proba(X_peak)[:, 1]

    # ====== PREDICCIONES MODELO RIESGO VENC (proxy) ======
    X_venc = df_feat_model[FEATURES_VENC]
    proba_venc = rf_venc.predict_proba(X_venc)[:, 1]

    df_out = df_feat_model.copy()
    df_out["peak_next_month_proba"] = proba_peak
    df_out["risk_venc_proxy_proba"] = proba_venc

    # Para visualizar: nos quedamos con columnas clave
    cols_show = [
        "CODDISA", "NOMDISA", "CODIGO_PRE", "ESTABLEC", "PERIODO",
        "TOTAL", "DESABASTECIDOX", "SUBSTOCKX", "DISPO",
        "PROB_STOCK_PCT", "SOBRESTOCK_PCT",
        "peak_next_month_proba", "risk_venc_proxy_proba"
    ]
    cols_show = [c for c in cols_show if c in df_out.columns]

    df_result = df_out[cols_show].copy()

    # ====== Gráfico simple: promedio de probabilidades por mes ======
    df_plot = (
        df_result
        .groupby(df_result["PERIODO"].dt.to_period("M"))
        [["peak_next_month_proba", "risk_venc_proxy_proba"]]
        .mean()
    )
    df_plot.index = df_plot.index.to_timestamp()

    fig = plt.figure(figsize=(10, 4))
    plt.plot(df_plot.index, df_plot["peak_next_month_proba"], marker="o", label="Pico demanda (promedio)")
    plt.plot(df_plot.index, df_plot["risk_venc_proxy_proba"], marker="o", label="Riesgo venc (proxy, promedio)")
    plt.xticks(rotation=45)
    plt.xlabel("Mes")
    plt.ylabel("Probabilidad promedio")
    plt.title("Probabilidad de picos y riesgo de vencimiento (proxy) por mes")
    plt.legend()
    plt.tight_layout()

    return df_result, fig


# ==== INTERFAZ GRADIO ====
demo = gr.Interface(
    fn=predict_from_excel,
    inputs=[
        gr.File(label="Archivo de disponibilidad (CSV o Excel)"),
    ],
    outputs=[
        gr.Dataframe(label="Resultados con probabilidades"),
        gr.Plot(label="Probabilidades promedio por mes"),
    ],
    title="Pronóstico de picos de demanda y riesgo de vencimiento (proxy)",
    description=(
        "Sube un archivo con columnas similares a dispo_clean "
        "(CODIGO_PRE, ESTABLEC, SOBRESTOCK, DESABASTECIDOX, SUBSTOCKX, DISPO, TOTAL, PERIODO, etc.). "
        "La app reconstruye las features, aplica los dos modelos y muestra las probabilidades."
    ),
)

# Para lanzar desde el notebook:
demo.launch()
