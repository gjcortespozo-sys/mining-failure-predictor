"""
Entrenamiento, evaluación y persistencia del modelo predictivo.

Usamos Random Forest porque:
- Tolera features sin escalar
- Robusto con outliers de sensores
- Fácil de interpretar (feature importance)
"""

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split


MODEL_PATH = "model.joblib"


def train(X, y, n_estimators: int = 100, random_state: int = 42):
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    metrics = evaluate(model, X_val, y_val)
    return model, metrics


def evaluate(model, X, y) -> dict:
    preds = model.predict(X)
    mae = mean_absolute_error(y, preds)
    rmse = np.sqrt(mean_squared_error(y, preds))
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2)}


def save_model(model, path: str = MODEL_PATH):
    joblib.dump(model, path)


def load_model(path: str = MODEL_PATH):
    return joblib.load(path)
