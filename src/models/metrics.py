"""
Métricas de error, siempre en unidades originales.
"""
from __future__ import annotations

from src.models.config import PERIOD, PROCESS, SEASON, TARGET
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


def r2(y: np.ndarray, yhat: np.ndarray) -> float:
    """
    Coeficiente de determinación: 1 − SSE/SST.
    """
    y = np.asarray(y, dtype=float)
    residual = float(np.sum((y - np.asarray(yhat, dtype=float)) ** 2))
    total = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - residual / max(total, EPS)


def seasonal_naive_scale(train: pd.DataFrame, season: int = SEASON) -> float:
    """
    Error absoluto medio del naive estacional en entrenamiento: el denominador del MASE.
    """
    diferencias = (train.sort_values([PROCESS, PERIOD])
                   .groupby(PROCESS, observed=True)[TARGET]
                   .diff(season).abs())
    return float(diferencias.mean())


def mase(y: np.ndarray, yhat: np.ndarray, scale: float) -> float:
    """
    MASE: error absoluto medio en unidades del naive estacional.
    """
    return float(np.mean(np.abs(y - yhat)) / max(scale, EPS))


def _hac_test(diferencia: np.ndarray, rezagos: int) -> dict:
    """
    Contraste de media cero con varianza de largo plazo de Newey-West (pesos de Bartlett).
    """
    from scipy import stats

    n = len(diferencia)
    media = float(np.mean(diferencia))

    varianza = float(np.var(diferencia, ddof=0))
    for rezago in range(1, rezagos + 1):
        covarianza = float(np.cov(diferencia[rezago:], diferencia[:-rezago], ddof=0)[0, 1])
        varianza += 2 * (1 - rezago / (rezagos + 1)) * covarianza

    if varianza <= 0 or n < 8:
        return {"estadistico": np.nan, "p_valor": np.nan, "diferencia_media": media,
                "mejor": "a" if media < 0 else "b"}

    estadistico = media / np.sqrt(varianza / n)
    return {"estadistico": float(estadistico),
            "p_valor": float(2 * (1 - stats.norm.cdf(abs(estadistico)))),
            "diferencia_media": media,
            "mejor": "a" if media < 0 else "b"}


def diebold_mariano(y, pred_a, pred_b, power: int = 1) -> dict:
    """
    Prueba de Diebold-Mariano: ¿la diferencia entre dos pronósticos es distinguible del ruido?
    """
    y = np.asarray(y, dtype=float)
    perdida = np.abs(y - np.asarray(pred_a, dtype=float)) ** power
    perdida_b = np.abs(y - np.asarray(pred_b, dtype=float)) ** power

    diferencia = perdida - perdida_b
    return _hac_test(diferencia, int(np.floor(len(diferencia) ** (1 / 3))))


def diebold_mariano_weekly(frame_a: pd.DataFrame, frame_b: pd.DataFrame, horizon: int,
                           power: int = 1) -> dict:
    """
    Diebold-Mariano sobre la serie **semanal** de la diferencia de pérdidas, entre procesos.
    """
    llaves = [PERIOD, PROCESS]
    cruce = frame_a[[*llaves, TARGET, "pred"]].merge(
        frame_b[[*llaves, "pred"]], on=llaves, suffixes=("_a", "_b"), validate="one_to_one")
    if len(cruce) != len(frame_a):
        raise ValueError("Los dos pronósticos no cubren las mismas filas.")

    diferencia = ((cruce[TARGET] - cruce["pred_a"]).abs() ** power
                  - (cruce[TARGET] - cruce["pred_b"]).abs() ** power)
    semanal = diferencia.groupby(cruce[PERIOD]).mean().sort_index().to_numpy()
    return _hac_test(semanal, max(int(np.floor(len(semanal) ** (1 / 3))), horizon - 1))


METRICS = {"wmape": wmape, "mape": mape, "smape": smape, "mae": mae, "rmse": rmse,
           "bias": bias, "r2": r2}

SELECTION_LOSSES = {
    "wmape": wmape,
    "mae": mae,
    "r2": lambda y, yhat: 1.0 - r2(y, yhat),
}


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
