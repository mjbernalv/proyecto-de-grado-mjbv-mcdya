"""
Métricas de error, siempre en unidades originales.
"""
from __future__ import annotations

from src.models.config import PROCESS, TARGET
import pandas as pd
import numpy as np

EPS = 1e-12

def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    """
    Error absoluto medio.
    """
    return float(np.mean(np.abs(y - yhat)))


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    """
    Error cuadrático medio (raíz).
    """
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def mape(y: np.ndarray, yhat: np.ndarray) -> float:
    """
    Error porcentual absoluto medio. Ignora las semanas en cero.
    """
    positive = np.abs(y) > EPS
    if not positive.any():
        return float("nan")
    return float(np.mean(np.abs((y[positive] - yhat[positive]) / y[positive])))


def wmape(y: np.ndarray, yhat: np.ndarray) -> float:
    """
    WMAPE (Weighted Mean Absolute Percentage Error). Definido con ceros y ponderado por volumen.
    """
    return float(np.sum(np.abs(y - yhat)) / max(np.sum(np.abs(y)), EPS))


def smape(y: np.ndarray, yhat: np.ndarray) -> float:
    """
    sMAPE (Symmetric Mean Absolute Percentage Error), acotado en [0, 2].
    """
    denominator = np.abs(y) + np.abs(yhat)
    ratio = np.where(denominator < EPS, 0.0, 2 * np.abs(y - yhat) / np.maximum(denominator, EPS))
    return float(np.mean(ratio))


def bias(y: np.ndarray, yhat: np.ndarray) -> float:
    """
    Sesgo relativo: positivo = el modelo sobrestima.
    """
    return float(np.sum(yhat - y) / max(np.sum(np.abs(y)), EPS))


METRICS = {"wmape": wmape, "mape": mape, "smape": smape, "mae": mae, "rmse": rmse, "bias": bias}


def evaluate(y, yhat) -> dict[str, float]:
    """
    Todas las métricas de un vector de predicciones.
    """
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    return {name: function(y, yhat) for name, function in METRICS.items()}


def evaluate_by_process(frame: pd.DataFrame, yhat) -> pd.DataFrame:
    """
    Evaluación por proceso: una fila agregada ('TOTAL') y una por proceso.
    """
    frame = frame.reset_index(drop=True)
    yhat = pd.Series(np.asarray(yhat, dtype=float))

    rows = [{"ambito": "TOTAL", "n": len(frame), **evaluate(frame[TARGET], yhat)}]
    for process, index in frame.groupby(PROCESS, observed=True).groups.items():
        rows.append({
            "ambito": process, "n": len(index),
            **evaluate(frame.loc[index, TARGET], yhat.loc[index]),
        })
    return pd.DataFrame(rows)
