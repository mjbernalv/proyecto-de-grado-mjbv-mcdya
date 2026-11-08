"""
Modelos híbridos: una parte lineal y una parte no lineal sobre lo que la primera no explicó.
Se encadenan:

1. El componente **lineal** (SARIMA, SARIMAX, SES, Holt) se ajusta sobre la serie.
2. Se calculan los **residuales dentro de muestra**, `e = y - ajustado`, que son la parte que el
   lineal no explicó.
3. El componente **no lineal** (una red, o un modelo de árboles) se ajusta sobre esa serie de
   residuales, tratándola como una serie de tiempo más.
4. El pronóstico es la **suma**: `ŷ = L̂ + N̂`.
"""
from __future__ import annotations

from src.models.config import PERIOD, PROCESS, TARGET
from src.models.base import BaseForecaster
from functools import partial
import pandas as pd
import numpy as np


class Hybrid(BaseForecaster):
    """
    Componente lineal más componente no lineal sobre sus residuales.
    """
    family = "hibrido"
    non_negative = True

    def __init__(self, linear: str = "sarima", residual: str = "lstm", horizon: int = 1,
                 **params):
        super().__init__(horizon=horizon, **params)
        self.linear = linear
        self.residual = residual
        self.name = f"hibrido_{linear}_{residual}"

    def _build(self, name: str, signed: bool):
        """
        Instancia un modelo del banco por nombre.
        """
        from src.models import run

        model = run.build(name, self.horizon, self.start)
        if signed:
            model.non_negative = False
        return model

    def _fit(self, train: pd.DataFrame) -> None:
        self._linear_model = self._build(self.linear, signed=False).fit(train)

        fitted = self._linear_model.fitted(train)
        residuals = train[TARGET].to_numpy(dtype=float) - np.asarray(fitted, dtype=float)
        residuals = np.where(np.isfinite(residuals), residuals, 0.0)

        self._residual_model = self._build(self.residual, signed=True).fit(
            train.assign(**{TARGET: residuals}))

    def _residual_frame(self, future: pd.DataFrame, linear: np.ndarray) -> pd.DataFrame:
        """
        El marco de validación con el residual observado en la columna objetivo.
        """
        residuals = future[TARGET].to_numpy(dtype=float) - np.asarray(linear, dtype=float)
        return future.assign(**{TARGET: np.where(np.isfinite(residuals), residuals, 0.0)})

    def _predict(self, future: pd.DataFrame) -> np.ndarray:
        linear = np.asarray(self._linear_model.predict(future), dtype=float)
        correction = np.asarray(
            self._residual_model.predict(self._residual_frame(future, linear)), dtype=float)
        return linear + correction

    # Diagnóstico
    def decompose(self, future: pd.DataFrame) -> pd.DataFrame:
        """
        Las dos partes por separado, para ver cuánto aporta la corrección no lineal.
        """
        linear = np.asarray(self._linear_model.predict(future), dtype=float)
        correction = np.asarray(
            self._residual_model.predict(self._residual_frame(future, linear)), dtype=float)

        return future[[PERIOD, PROCESS, TARGET]].assign(
            lineal=linear, correccion=correction,
            hibrido=np.maximum(linear + correction, 0.0),
        )

HYBRID = {
    "hibrido_sarima_lstm": partial(Hybrid, linear="sarima", residual="lstm"),
    "hibrido_sarima_gru": partial(Hybrid, linear="sarima", residual="gru"),
    "hibrido_sarimax_lstm": partial(Hybrid, linear="sarimax", residual="lstm"),
    "hibrido_ses_lstm": partial(Hybrid, linear="ses", residual="lstm"),
    "hibrido_sarima_lightgbm": partial(Hybrid, linear="sarima", residual="lightgbm"),
}


def build(name: str, horizon: int = 1, **params) -> BaseForecaster:
    """
    Instancia un híbrido por nombre, sin ajustar.
    """
    if name not in HYBRID:
        raise KeyError(f"Híbrido '{name}' desconocido. Disponibles: {list(HYBRID)}.")

    model = HYBRID[name](horizon=horizon, **params)
    model.name = name
    return model


def predict(name: str, train: pd.DataFrame, future: pd.DataFrame, horizon: int = 1) -> np.ndarray:
    """
    Atajo de `build(...).fit(train).predict(future)`.
    """
    return build(name, horizon).fit(train).predict(future)
