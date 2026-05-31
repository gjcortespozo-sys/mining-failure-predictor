"""
Carga y preprocesamiento del dataset NASA CMAPSS.

El dataset no tiene encabezados — los definimos manualmente.
Cada fila es una lectura de un motor en un ciclo específico.
"""

import pandas as pd
import numpy as np


COLUMNS = (
    ["unit_id", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Sensores con variación útil (el resto son constantes o casi constantes)
USEFUL_SENSORS = [
    "sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_8",
    "sensor_9", "sensor_11", "sensor_12", "sensor_13", "sensor_14",
    "sensor_15", "sensor_17", "sensor_20", "sensor_21",
]


def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath, sep=r"\s+", header=None, names=COLUMNS)
    return df


def compute_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula el RUL (Remaining Useful Life) para cada fila del set de entrenamiento."""
    max_cycles = df.groupby("unit_id")["cycle"].max().rename("max_cycle")
    df = df.join(max_cycles, on="unit_id")
    df["rul"] = df["max_cycle"] - df["cycle"]
    df.drop(columns=["max_cycle"], inplace=True)
    return df


def get_features_and_target(df: pd.DataFrame):
    """Separa features (X) y variable objetivo (y)."""
    feature_cols = ["cycle", "op_setting_1", "op_setting_2"] + USEFUL_SENSORS
    X = df[feature_cols]
    y = df["rul"]
    return X, y
