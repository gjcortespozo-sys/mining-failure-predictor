"""
Interfaz Streamlit — Mining Equipment Failure Predictor.
Ejecutar con: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.data_processing import load_data, compute_rul, get_features_and_target, USEFUL_SENSORS
from src.model import load_model, evaluate

st.set_page_config(
    page_title="Mining Equipment Failure Predictor",
    page_icon="⛏️",
    layout="wide",
)

st.title("⛏️ Mining Equipment Failure Predictor")
st.caption("Dataset NASA CMAPSS · Random Forest · RUL Prediction")

# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.header("Configuración")
uploaded_test = st.sidebar.file_uploader(
    "Subir archivo de test (test_FD001.txt)", type=["txt"]
)

# ── Carga de modelo ───────────────────────────────────────────────────────────
try:
    model = load_model()
except FileNotFoundError:
    st.error("Modelo no encontrado. Ejecuta primero: `python train.py`")
    st.stop()

# ── Predicción sobre datos de test ────────────────────────────────────────────
if uploaded_test:
    df_test = pd.read_csv(
        uploaded_test,
        sep=r"\s+",
        header=None,
        names=(
            ["unit_id", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"]
            + [f"sensor_{i}" for i in range(1, 22)]
        ),
    )

    # Para test tomamos el último ciclo de cada motor (estado actual)
    last_cycles = df_test.groupby("unit_id").last().reset_index()
    feature_cols = ["cycle", "op_setting_1", "op_setting_2"] + USEFUL_SENSORS
    X_test = last_cycles[feature_cols]

    preds = model.predict(X_test)
    last_cycles["predicted_rul"] = preds.round(0).astype(int)

    # ── Tabla de resultados ───────────────────────────────────────────────────
    st.subheader("Predicción de vida útil restante por equipo")

    def status_color(rul):
        if rul <= 30:
            return "🔴 Crítico"
        elif rul <= 80:
            return "🟡 Atención"
        else:
            return "🟢 Normal"

    last_cycles["Estado"] = last_cycles["predicted_rul"].apply(status_color)

    st.dataframe(
        last_cycles[["unit_id", "cycle", "predicted_rul", "Estado"]].rename(
            columns={
                "unit_id": "Equipo ID",
                "cycle": "Ciclos operados",
                "predicted_rul": "RUL predicho (ciclos)",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    # ── Gráfico de barras ─────────────────────────────────────────────────────
    st.subheader("Distribución de RUL por equipo")
    fig, ax = plt.subplots(figsize=(12, 4))
    colors = [
        "#e74c3c" if r <= 30 else "#f39c12" if r <= 80 else "#2ecc71"
        for r in last_cycles["predicted_rul"]
    ]
    ax.bar(last_cycles["unit_id"], last_cycles["predicted_rul"], color=colors)
    ax.axhline(30, color="#e74c3c", linestyle="--", linewidth=1, label="Umbral crítico (30)")
    ax.axhline(80, color="#f39c12", linestyle="--", linewidth=1, label="Umbral atención (80)")
    ax.set_xlabel("Equipo ID")
    ax.set_ylabel("RUL predicho (ciclos)")
    ax.legend()
    st.pyplot(fig)

else:
    st.info("Sube el archivo `test_FD001.txt` en el panel izquierdo para ver predicciones.")

# ── Predicción manual ─────────────────────────────────────────────────────────
st.divider()
st.subheader("Predicción manual — ingresa lecturas de sensores")

with st.form("manual_prediction"):
    col1, col2, col3 = st.columns(3)
    with col1:
        cycle = st.number_input("Ciclo actual", min_value=1, value=100)
        op1 = st.number_input("Op. Setting 1", value=0.0, format="%.4f")
        op2 = st.number_input("Op. Setting 2", value=0.0, format="%.4f")

    sensor_vals = {}
    sensors_col2 = USEFUL_SENSORS[:7]
    sensors_col3 = USEFUL_SENSORS[7:]

    with col2:
        for s in sensors_col2:
            sensor_vals[s] = st.number_input(s, value=0.0, format="%.4f")
    with col3:
        for s in sensors_col3:
            sensor_vals[s] = st.number_input(s, value=0.0, format="%.4f")

    submitted = st.form_submit_button("Predecir RUL")

if submitted:
    row = {"cycle": cycle, "op_setting_1": op1, "op_setting_2": op2, **sensor_vals}
    X_manual = pd.DataFrame([row])
    rul_pred = int(model.predict(X_manual)[0])

    if rul_pred <= 30:
        st.error(f"RUL predicho: **{rul_pred} ciclos** — Estado: CRÍTICO, mantenimiento urgente")
    elif rul_pred <= 80:
        st.warning(f"RUL predicho: **{rul_pred} ciclos** — Estado: ATENCIÓN, programar mantenimiento")
    else:
        st.success(f"RUL predicho: **{rul_pred} ciclos** — Estado: NORMAL")
