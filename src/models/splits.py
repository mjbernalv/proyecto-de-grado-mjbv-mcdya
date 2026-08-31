"""
Partición temporal y validación cruzada de origen móvil.
"""
from __future__ import annotations

from src.models.config import N_SPLITS, PERIOD, TEST_PERIODS, TRAIN_END
import pandas as pd
import numpy as np

def split(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Divide el panel en train / validation / test por fecha.
    """
    periods = np.sort(frame[PERIOD].unique())
    if len(periods) <= TEST_PERIODS:
        raise ValueError(f"Solo hay {len(periods)} semanas; no alcanzan para la prueba.")

    test_start = periods[-TEST_PERIODS]
    return {
        "train": frame[frame[PERIOD] <= TRAIN_END],
        "validation": frame[(frame[PERIOD] > TRAIN_END) & (frame[PERIOD] < test_start)],
        "test": frame[frame[PERIOD] >= test_start],
    }


def cv_folds(frame: pd.DataFrame, n_splits: int = N_SPLITS) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Pliegues de ventana expansiva: el bloque de validación se parte en `n_splits` tramos
    consecutivos y cada uno se valida entrenando con todo lo anterior.
    """
    parts = split(frame)
    blocks = np.array_split(np.sort(parts["validation"][PERIOD].unique()), n_splits)

    folds = []
    for block in blocks:
        start, end = block[0], block[-1]
        folds.append((
            frame[frame[PERIOD] < start],
            frame[frame[PERIOD].between(start, end)],
        ))
    return folds


def describe(frame: pd.DataFrame, n_splits: int = N_SPLITS) -> pd.DataFrame:
    """
    Tabla legible de la partición y de los pliegues.
    """
    rows = []
    for name, part in split(frame).items():
        rows.append({
            "bloque": name, "desde": part[PERIOD].min().date(),
            "hasta": part[PERIOD].max().date(), "semanas": part[PERIOD].nunique(),
            "filas": len(part),
        })

    for index, (train, valid) in enumerate(cv_folds(frame, n_splits), start=1):
        rows.append({
            "bloque": f"pliegue {index}",
            "desde": valid[PERIOD].min().date(), "hasta": valid[PERIOD].max().date(),
            "semanas": valid[PERIOD].nunique(), "filas": len(valid),
            "entrena_hasta": train[PERIOD].max().date(),
            "semanas_entrenamiento": train[PERIOD].nunique(),
        })
    return pd.DataFrame(rows)
