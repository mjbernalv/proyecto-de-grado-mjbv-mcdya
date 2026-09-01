"""
Modelos de referencia. Incluye:
    - HistoricMean: media histórica del proceso.
    - Naive: última demanda observada.
    - SeasonalNaive: misma semana del año anterior.
    - SeasonalNaiveDrift: SeasonalNaive más el cambio medio de nivel entre años
    - MovingAverage: media de las últimas `window` semanas disponibles en el origen.
"""
from __future__ import annotations

from src.models.config import MA_WINDOWS, PROCESS, TARGET
from src.models.base import BaseForecaster
from functools import partial
import pandas as pd
import numpy as np


class HistoricMean(BaseForecaster):
    """
    Media histórica del proceso. El suelo absoluto de comparación.
    """
    name = "historic_mean"

    def _predict(self, future: pd.DataFrame) -> np.ndarray:
        return self._means.reindex(future[PROCESS]).to_numpy(dtype=float)


class Naive(BaseForecaster):
    """
    Última demanda observada: la del origen del pronóstico, `t - h`.
    """
    name = "naive"

    def _predict(self, future: pd.DataFrame) -> np.ndarray:
        return future["lag_h"].to_numpy(dtype=float)


class SeasonalNaive(BaseForecaster):
    """
    Misma semana del año anterior. La referencia dura del proyecto.
    """
    name = "seasonal_naive"

    def _predict(self, future: pd.DataFrame) -> np.ndarray:
        return future["lag_season"].to_numpy(dtype=float)


class SeasonalNaiveDrift(BaseForecaster):
    """
    Naive estacional más el cambio medio de nivel entre años, estimado en `train`.
    """
    name = "seasonal_naive_drift"

    def _fit(self, train: pd.DataFrame) -> None:
        self._drift = (
            (train[TARGET] - train["lag_season"])
            .groupby(train[PROCESS], observed=True)
            .mean()
        )

    def _predict(self, future: pd.DataFrame) -> np.ndarray:
        drift = self._drift.reindex(future[PROCESS]).to_numpy(dtype=float)
        return future["lag_season"].to_numpy(dtype=float) + drift


class MovingAverage(BaseForecaster):
    """
    Media de las últimas `window` semanas disponibles en el origen.
    """

    def __init__(self, window: int, horizon: int = 1, **params):
        super().__init__(horizon=horizon, **params)
        self.window = window
        self.name = f"moving_average_{window}"

    def _predict(self, future: pd.DataFrame) -> np.ndarray:
        return future[f"moving_average_{self.window}"].to_numpy(dtype=float)


BASELINES = {
    "historic_mean": HistoricMean,
    "naive": Naive,
    **{f"moving_average_{window}": partial(MovingAverage, window=window) for window in MA_WINDOWS},
    "seasonal_naive": SeasonalNaive,
    "seasonal_naive_drift": SeasonalNaiveDrift,
}


def build(name: str, horizon: int = 1, **params) -> BaseForecaster:
    """
    Instancia un baseline por nombre.
    """
    if name not in BASELINES:
        raise KeyError(f"Baseline '{name}' desconocido. Disponibles: {list(BASELINES)}.")

    model = BASELINES[name](horizon=horizon, **params)
    model.name = name  
    return model


def predict(name: str, train: pd.DataFrame, future: pd.DataFrame, horizon: int = 1) -> np.ndarray:
    """
    Atajo de `build(...).fit(train).predict(future)`.
    """
    return build(name, horizon).fit(train).predict(future)
