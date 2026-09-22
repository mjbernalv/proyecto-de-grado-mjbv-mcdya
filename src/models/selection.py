"""
Selección de variables sobre la matriz de características.
"""
from __future__ import annotations

from src.models.config import (
    CORRELATION_THRESHOLD, MANDATORY_GROUPS, MIN_FEATURES, TARGET, TOGGLEABLE_GROUPS,
)
from src.models import features
from src.models import metrics
import pandas as pd
import numpy as np
import re

_LAG_PATTERN = re.compile(r"_lag_(\d+)$")
_ROLL_PATTERN = re.compile(r"_(?:roll|vs_roll|roll_iqr|roll_range)\w*?_(\d+)$")


# Capa 1: prefiltro de redundancia
def correlation_filter(train: pd.DataFrame, columns: list[str] | None = None,
                       threshold: float = CORRELATION_THRESHOLD,
                       horizon: int = 1) -> tuple[list[str], pd.DataFrame]:
    """
    Descarta columnas casi colineales, estimando la correlación **solo en entrenamiento**.
    """
    columns = candidates(train, horizon) if columns is None else columns

    numeric = train[columns].select_dtypes(include="number")
    varying = [column for column in numeric.columns if numeric[column].std(skipna=True) > 0]

    correlation = numeric[varying].corr(numeric_only=True).abs()
    upper = correlation.where(np.triu(np.ones(correlation.shape, dtype=bool), k=1))

    dropped: list[dict] = []
    discarded: set[str] = set()
    for column in varying:
        if column in discarded:
            continue
        for partner in upper.index[upper[column] > threshold]:
            if partner in discarded:
                continue
            discarded.add(partner)
            dropped.append({"descartada": partner, "conservada": column,
                            "correlacion": float(correlation.loc[partner, column])})

    for column in [column for column in numeric.columns if column not in varying]:
        discarded.add(column)
        dropped.append({"descartada": column, "conservada": "-", "correlacion": np.nan})

    kept = [column for column in columns if column not in discarded]
    return kept, pd.DataFrame(dropped, columns=["descartada", "conservada", "correlacion"])


def candidates(frame: pd.DataFrame, horizon: int = 1) -> list[str]:
    """
    Columnas utilizables presentes en un marco de la matriz, en el orden del diccionario.
    """
    return [column for column in features.feature_columns(horizon, present=list(frame.columns))
            if column in frame.columns]


# Capa 2: máscaras por grupo y por rezago máximo
def by_groups(active_groups: set[str] | list[str], columns: list[str],
              horizon: int = 1) -> list[str]:
    """
    Columnas cuyo grupo está activo. Los grupos obligatorios entran siempre.
    """
    group_of = features.group_of(horizon)
    allowed = set(active_groups) | set(MANDATORY_GROUPS)
    return [column for column in columns if group_of.get(column) in allowed]


def depth_of(column: str) -> int | None:
    """
    Cuánta historia consume una columna, en períodos. `None` si no consume ninguna.
    """
    match = _LAG_PATTERN.search(column)
    if match:
        return int(match.group(1))
    match = _ROLL_PATTERN.search(column)
    return int(match.group(1)) if match else None


def max_lag_filter(columns: list[str], max_lag: int) -> list[str]:
    """
    Descarta las columnas que miran más atrás de `max_lag` períodos.
    """
    return [column for column in columns
            if depth_of(column) is None or depth_of(column) <= max_lag]


# Capa 3: recorte por importancia
def top_k_by_importance(importance: pd.Series, k: int) -> list[str]:
    """
    Las `k` columnas de mayor importancia, descartando las de importancia nula.
    """
    ranked = importance[importance > 0].sort_values(ascending=False)
    return ranked.head(k).index.tolist()


def permutation_importance(model, valid: pd.DataFrame, columns: list[str],
                           repeats: int = 5, seed: int = 42) -> pd.DataFrame:
    """
    Importancia por permutación, medida **sobre validación** y en WMAPE.
    """
    rng = np.random.default_rng(seed)
    observado = valid[TARGET].to_numpy(dtype=float)
    base = metrics.wmape(observado, model.predict(valid))

    filas = []
    for column in columns:
        perdidas = []
        for _ in range(repeats):
            alterado = valid.copy()
            alterado[column] = rng.permutation(alterado[column].to_numpy())
            perdidas.append(metrics.wmape(observado, model.predict(alterado)) - base)
        filas.append({"variable": column, "aumento_wmape": float(np.mean(perdidas)),
                      "desviacion": float(np.std(perdidas))})

    return (pd.DataFrame(filas).sort_values("aumento_wmape", ascending=False)
            .reset_index(drop=True))


def null_importance(fit_importance, train: pd.DataFrame, columns: list[str],
                    runs: int = 20, seed: int = 42) -> pd.DataFrame:
    """
    Importancia nula: contrasta la importancia real contra la que se obtiene con el objetivo permutado.
    """
    rng = np.random.default_rng(seed)
    real = fit_importance(train).reindex(columns).fillna(0.0)

    nulas = []
    for _ in range(runs):
        barajado = train.assign(**{TARGET: rng.permutation(train[TARGET].to_numpy())})
        nulas.append(fit_importance(barajado).reindex(columns).fillna(0.0))
    nulas = pd.concat(nulas, axis=1)

    umbral = nulas.quantile(0.75, axis=1)
    puntaje = np.log((1 + real) / (1 + umbral))

    return (pd.DataFrame({"variable": columns, "importancia_real": real.to_numpy(),
                          "nula_p75": umbral.to_numpy(), "puntaje": puntaje.to_numpy()})
            .sort_values("puntaje", ascending=False).reset_index(drop=True))


# Orquestación
def resolve(active_groups: set[str] | list[str], max_lag: int, columns: list[str],
            horizon: int = 1, minimum: int = MIN_FEATURES) -> list[str]:
    """
    Aplica las capas 2 y 3 y devuelve las columnas finales.
    """
    chosen = max_lag_filter(by_groups(active_groups, columns, horizon), max_lag)
    if len(chosen) >= minimum:
        return chosen

    fallback = [column for column in columns if column.startswith(f"{TARGET}_lag_")]
    return max_lag_filter(fallback, max(max_lag, 4)) or fallback[:minimum] or columns[:minimum]


def group_space(columns: list[str], horizon: int = 1) -> list[str]:
    """
    Grupos conmutables presentes de verdad entre `columns`.
    """
    group_of = features.group_of(horizon)
    present = {group_of.get(column) for column in columns}
    return [group for group in TOGGLEABLE_GROUPS if group in present]


def summarise(columns: list[str], horizon: int = 1) -> pd.DataFrame:
    """
    Conteo de columnas seleccionadas por grupo. Es la tabla interpretable del capítulo.
    """
    group_of = features.group_of(horizon)
    counts = pd.Series([group_of.get(column, "?") for column in columns]).value_counts()
    return counts.rename_axis("grupo").reset_index(name="n_variables")
