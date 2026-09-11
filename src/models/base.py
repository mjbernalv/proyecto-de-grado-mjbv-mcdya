"""
Contrato común a todos los modelos del banco de pruebas.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable
from src.models.config import PROCESS, TARGET
from abc import ABC, abstractmethod
import pandas as pd
import numpy as np


@runtime_checkable
class Forecaster(Protocol):
    """
    Interfaz mínima que cumple todo modelo del banco.
    """
    def fit(self, train: pd.DataFrame) -> "Forecaster": ...

    def predict(self, future: pd.DataFrame) -> np.ndarray: ...


class BaseForecaster(ABC):
    """
    Base común. Las subclases implementan `_fit` (estimar lo que haga falta) y `_predict`
    """
    name: str = "base"
    family: str = "baseline"
    non_negative: bool = False

    def __init__(self, horizon: int = 1, start: str | None = None, **params):
        self.horizon = horizon
        self.start = start   # escenario de historia: primera semana con la que se entrena
        self.params = params
        self._means: pd.Series | None = None
        self._fitted = False

    def fit(self, train: pd.DataFrame) -> "BaseForecaster":
        """
        Estima el modelo sobre `train`.
        """
        self._means = train.groupby(PROCESS, observed=True)[TARGET].mean()
        self._fit(train)
        self._fitted = True
        return self

    def predict(self, future: pd.DataFrame) -> np.ndarray:
        """
        Predicción para cada fila de `future`.
        """
        if not self._fitted:
            raise RuntimeError(f"{self.name}: hay que llamar a `fit` antes que a `predict`.")

        values = np.asarray(self._predict(future), dtype=float)
        if len(values) != len(future):
            raise ValueError(
                f"{self.name}: devolvió {len(values)} predicciones para {len(future)} filas."
            )

        backup = self._means.reindex(future[PROCESS]).to_numpy(dtype=float)
        values = np.where(np.isfinite(values), values, backup)
        return np.maximum(values, 0.0) if self.non_negative else values

    def _fit(self, train: pd.DataFrame) -> None:
        """
        Estimación propia del modelo.
        """

    @abstractmethod
    def _predict(self, future: pd.DataFrame) -> np.ndarray:
        """
        Predicción cruda, antes del respaldo y del recorte.
        """
