"""
Preprocesamiento de la matriz de diseño.
"""
from __future__ import annotations

from src.models.config import PROCESS
import pandas as pd
import numpy as np
import re

# Un rezago de driver es `X_lag_k` con `X` distinto del objetivo: `revenue_lag_1`,
# `n_clients_lag_13`, `avg_unit_price_lag_4`. Son 11 series x 5 rezagos.
_DRIVER_LAG = re.compile(r"^(?P<base>.+)_lag_\d+$")


class ProcessScaler:
    """
    Estandariza cada columna **dentro de cada proceso**, con estadísticas de entrenamiento.
    """

    def __init__(self, means: pd.DataFrame, stds: pd.DataFrame, columns: list[str]):
        self.means = means
        self.stds = stds
        self.columns = list(columns)

    @classmethod
    def fit(cls, train: pd.DataFrame, columns: list[str]) -> "ProcessScaler":
        """
        Media y desviación por proceso y columna, sobre el bloque de entrenamiento.
        """
        grouped = train.groupby(PROCESS, observed=True)[list(columns)]
        means = grouped.mean()
        stds = grouped.std().replace(0.0, np.nan).fillna(1.0)
        return cls(means, stds, columns)

    def transform(self, values: pd.DataFrame, processes: pd.Series) -> pd.DataFrame:
        """
        `(x - media_del_proceso) / desviación_del_proceso`, alineado fila a fila.
        """
        means = self.means.reindex(processes)[self.columns].to_numpy(dtype=float)
        stds = self.stds.reindex(processes)[self.columns].to_numpy(dtype=float)

        scaled = (values[self.columns].to_numpy(dtype=float) - means) / stds
        scaled = np.where(np.isfinite(scaled), scaled, values[self.columns].to_numpy(dtype=float))
        return pd.DataFrame(scaled, index=values.index, columns=self.columns)


class DriverCompressor:
    """
    Sustituye el bloque de rezagos de drivers por unas pocas componentes principales.
    """

    def __init__(self, pca, driver_columns: list[str], other_columns: list[str]):
        self.pca = pca
        self.driver_columns = list(driver_columns)
        self.other_columns = list(other_columns)

    @staticmethod
    def driver_columns_of(columns: list[str], target: str = "units") -> list[str]:
        """
        Rezagos de drivers presentes entre `columns`: `X_lag_k` con `X` distinto del objetivo.
        """
        found = []
        for column in columns:
            match = _DRIVER_LAG.match(column)
            if match and match.group("base") != target:
                found.append(column)
        return found

    @classmethod
    def fit(cls, values: pd.DataFrame, columns: list[str], n_components: int,
            target: str = "units", seed: int = 42) -> "DriverCompressor | None":
        """
        Ajusta el PCA sobre el bloque de drivers. Devuelve `None` si no hay nada que comprimir.
        """
        from sklearn.decomposition import PCA

        drivers = cls.driver_columns_of(columns, target)
        if n_components < 1 or len(drivers) <= n_components:
            return None

        others = [column for column in columns if column not in set(drivers)]
        pca = PCA(n_components=n_components, random_state=seed)
        pca.fit(values[drivers].to_numpy(dtype=float))
        return cls(pca, drivers, others)

    @property
    def names(self) -> list[str]:
        """
        Nombres de las columnas resultantes, en el orden en que salen de `transform`.
        """
        return self.other_columns + [f"driver_pc_{i + 1}" for i in range(self.pca.n_components_)]

    @property
    def explained_variance(self) -> float:
        """
        Fracción de la varianza del bloque de drivers que conservan las componentes.
        """
        return float(self.pca.explained_variance_ratio_.sum())

    def transform(self, values: pd.DataFrame) -> pd.DataFrame:
        """
        Las columnas ajenas al bloque, seguidas de las componentes.
        """
        components = self.pca.transform(values[self.driver_columns].to_numpy(dtype=float))
        return pd.concat([
            values[self.other_columns].reset_index(drop=True),
            pd.DataFrame(components, columns=[f"driver_pc_{i + 1}" for i in range(components.shape[1])]),
        ], axis=1).set_axis(values.index)


def decay_weights(periods: pd.Series, half_life: int) -> np.ndarray:
    """
    Pesos que decaen a la mitad cada `half_life` semanas, relativos a la más reciente.
    """
    if half_life <= 0:
        raise ValueError(f"La vida media debe ser positiva, recibió {half_life}.")

    age = (periods.max() - periods).dt.days / 7.0
    return np.power(0.5, age.to_numpy(dtype=float) / float(half_life))
