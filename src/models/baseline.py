"""
Modelo de referencia:
    - SeasonalNaive: misma semana del año anterior.
"""
from __future__ import annotations

from src.models.base import BaseForecaster
import pandas as pd
import numpy as np

class SeasonalNaive(BaseForecaster):
    """
    Misma semana del año anterior. La referencia dura del proyecto.
    """
    name = "seasonal_naive"

    def _predict(self, future: pd.DataFrame) -> np.ndarray:
        return future["lag_season"].to_numpy(dtype=float)

BASELINE = {
    "seasonal_naive": SeasonalNaive,
}


def build(name: str, horizon: int = 1, **params) -> BaseForecaster:
    """
    Instancia un baseline por nombre.
    """
    if name not in BASELINE:
        raise KeyError(f"Baseline '{name}' desconocido. Disponibles: {list(BASELINE)}.")

    model = BASELINE[name](horizon=horizon, **params)
    model.name = name  
    return model


def predict(name: str, train: pd.DataFrame, future: pd.DataFrame, horizon: int = 1) -> np.ndarray:
    """
    Atajo de `build(...).fit(train).predict(future)`.
    """
    return build(name, horizon).fit(train).predict(future)
