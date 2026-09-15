"""
Transformación del objetivo.
"""
from __future__ import annotations

from src.models.config import PROCESS, TARGET
import pandas as pd
import numpy as np

KINDS = ("identity", "log1p", "z", "robust")


class TargetTransform:
    """
    Escala el objetivo hacia el espacio de entrenamiento y de vuelta a unidades.
    """

    def __init__(self, kind: str, stats: pd.DataFrame):
        if kind not in KINDS:
            raise ValueError(f"Transformación desconocida '{kind}'. Opciones: {KINDS}.")
        self.kind = kind
        self.stats = stats.set_index(PROCESS) if PROCESS in stats.columns else stats

    @classmethod
    def fit(cls, kind: str, train: pd.DataFrame, target: str = TARGET) -> "TargetTransform":
        """
        Estima las estadísticas de escala sobre un bloque de entrenamiento.
        """
        if kind == "identity":
            # Sin estadísticas que estimar: se evita el coste y la dependencia de scipy.
            return cls(kind, pd.DataFrame(index=pd.Index([], name=PROCESS)))

        from scipy.stats import median_abs_deviation

        grouped = train.groupby(PROCESS, observed=True)[target]
        stats = grouped.agg(["mean", "std", "median"])
        stats["mad"] = grouped.apply(lambda values: median_abs_deviation(values, scale="normal"))
        return cls(kind, stats.reset_index())

    def _aligned(self, processes: pd.Series, column: str) -> np.ndarray:
        return self.stats[column].reindex(processes).to_numpy(dtype=float)

    def forward(self, y, processes: pd.Series) -> np.ndarray:
        """
        Del espacio de unidades al espacio en que entrena el modelo.
        """
        values = np.asarray(y, dtype=float)
        if self.kind == "identity":
            return values
        if self.kind == "log1p":
            return np.log1p(values)
        if self.kind == "z":
            scale = self._aligned(processes, "std")
            return (values - self._aligned(processes, "mean")) / np.where(scale == 0, np.nan, scale)

        scale = self._aligned(processes, "mad")
        return (values - self._aligned(processes, "median")) / np.where(scale == 0, np.nan, scale)

    def inverse(self, y_hat, processes: pd.Series) -> np.ndarray:
        """
        De vuelta a unidades. La demanda no puede ser negativa: recortar es parte del problema.
        """
        values = np.asarray(y_hat, dtype=float)
        if self.kind == "identity":
            restored = values
        elif self.kind == "log1p":
            restored = np.expm1(values)
        elif self.kind == "z":
            restored = values * self._aligned(processes, "std") + self._aligned(processes, "mean")
        else:
            restored = values * self._aligned(processes, "mad") + self._aligned(processes, "median")
        return np.clip(restored, 0.0, None)
