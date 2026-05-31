"""
Script de entrenamiento. Ejecutar una sola vez antes de abrir la app:
    python train.py
"""

from src.data_processing import load_data, compute_rul, get_features_and_target
from src.model import train, save_model

DATA_PATH = "data/CMaps/train_FD001.txt"

print("Cargando datos...")
df = load_data(DATA_PATH)

print("Calculando RUL...")
df = compute_rul(df)

print("Entrenando modelo...")
X, y = get_features_and_target(df)
model, metrics = train(X, y)

print(f"Métricas de validación: MAE={metrics['MAE']} ciclos | RMSE={metrics['RMSE']} ciclos")

save_model(model)
print("Modelo guardado en model.joblib")
