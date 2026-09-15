"""
Partición temporal y validación cruzada de origen móvil.
"""
from __future__ import annotations

from src.models.config import N_SPLITS, PERIOD, PROCESS, SPLIT_RATIOS, START_DATES
import pandas as pd
import numpy as np

MIN_WEEKS = {"train": 2, "validation": 1, "test": 1}


def trim(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Recorta cada proceso a partir de su fecha inicial.
    """
    if not START_DATES:
        return frame

    keep = pd.Series(True, index=frame.index)
    for process, start in START_DATES.items():
        is_process = frame[PROCESS] == process
        keep &= ~is_process | (frame[PERIOD] >= pd.Timestamp(start))

    return frame[keep].reset_index(drop=True)


def clip(frame: pd.DataFrame, start: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """
    Recorta el frame a las semanas desde `start`.
    """
    if start is None:
        return frame

    clipped = frame[frame[PERIOD] >= pd.Timestamp(start)].reset_index(drop=True)
    if clipped.empty:
        raise ValueError(f"No queda ninguna semana de entrenamiento desde {pd.Timestamp(start).date()}.")
    return clipped


def _cuts(periods: np.ndarray, ratios: tuple[float, float, float]) -> tuple:
    """
    Últimas fechas de entrenamiento y de validación para una serie de períodos ordenados.
    """
    total = len(periods)
    n_train = int(round(total * ratios[0]))
    n_valid = int(round(total * ratios[1]))
    n_test = total - n_train - n_valid

    sizes = {"train": n_train, "validation": n_valid, "test": n_test}
    short = {name: size for name, size in sizes.items() if size < MIN_WEEKS[name]}
    if short:
        raise ValueError(
            f"Con {total} semanas y proporciones {ratios} los bloques {short} quedan por "
            f"debajo del mínimo {MIN_WEEKS}. Adelante la fecha inicial del proceso o cambie "
            f"las proporciones."
        )
    return periods[n_train - 1], periods[n_train + n_valid - 1]


_CUTS_CACHE: dict = {}


def canonical_cuts(ratios: tuple[float, float, float] = SPLIT_RATIOS) -> tuple:
    """
    Fechas de corte de referencia, calculadas una sola vez sobre el panel a horizonte 1.
    """
    from src.models import data   # tardío: `data` importa `config`, no `splits`

    if ratios not in _CUTS_CACHE:
        _CUTS_CACHE[ratios] = _cuts(np.sort(data.build(1)[PERIOD].unique()), ratios)
    return _CUTS_CACHE[ratios]


def split(frame: pd.DataFrame, ratios: tuple[float, float, float] = SPLIT_RATIOS,
          start: str | pd.Timestamp | None = None, cuts: tuple | None = None) -> dict:
    """
    Divide el panel en train / validation / test por proporciones, dentro de cada proceso.
    """
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"Las proporciones deben sumar 1; suman {sum(ratios)}.")

    frame = trim(frame)
    blocks: dict[str, list] = {"train": [], "validation": [], "test": []}

    for _, group in frame.groupby(PROCESS, observed=True):
        periods = np.sort(group[PERIOD].unique())
        train_end, valid_end = cuts if cuts is not None else _cuts(periods, ratios)
        blocks["train"].append(clip(group[group[PERIOD] <= train_end], start))
        blocks["validation"].append(group[group[PERIOD].between(train_end, valid_end, inclusive="right")])
        blocks["test"].append(group[group[PERIOD] > valid_end])

    return {name: pd.concat(parts).sort_values([PROCESS, PERIOD]).reset_index(drop=True)
            for name, parts in blocks.items()}


def cv_folds(frame: pd.DataFrame, n_splits: int = N_SPLITS,
             ratios: tuple[float, float, float] = SPLIT_RATIOS,
             start: str | pd.Timestamp | None = None,
             cuts: tuple | None = None) -> list[tuple]:
    """
    Pliegues de ventana expansiva: la validación de cada proceso se parte en `n_splits`
    tramos consecutivos y cada uno se valida entrenando con todo lo anterior de ese proceso.
    """
    frame = trim(frame)
    validation = split(frame, ratios, cuts=cuts)["validation"]

    folds: list[tuple[list, list]] = [([], []) for _ in range(n_splits)]
    for process, group in validation.groupby(PROCESS, observed=True):
        periods = np.sort(group[PERIOD].unique())
        if len(periods) < n_splits:
            raise ValueError(
                f"{process}: {len(periods)} semanas de validación no alcanzan para "
                f"{n_splits} pliegues."
            )
        history = frame[frame[PROCESS] == process]
        for index, block in enumerate(np.array_split(periods, n_splits)):
            first, last = block[0], block[-1]
            folds[index][0].append(clip(history[history[PERIOD] < first], start))
            folds[index][1].append(history[history[PERIOD].between(first, last)])

    return [
        (pd.concat(train).sort_values([PROCESS, PERIOD]).reset_index(drop=True),
         pd.concat(valid).sort_values([PROCESS, PERIOD]).reset_index(drop=True))
        for train, valid in folds
    ]


def describe(frame: pd.DataFrame, n_splits: int = N_SPLITS,
             ratios: tuple[float, float, float] = SPLIT_RATIOS,
             start: str | pd.Timestamp | None = None,
             cuts: tuple | None = None) -> pd.DataFrame:
    """
    Tabla legible de la partición —una fila por bloque y proceso— y de los pliegues.
    """
    rows = []
    for name, part in split(frame, ratios, start, cuts).items():
        for process, group in part.groupby(PROCESS, observed=True):
            rows.append({
                "bloque": name, "proceso": process,
                "desde": group[PERIOD].min().date(), "hasta": group[PERIOD].max().date(),
                "semanas": group[PERIOD].nunique(), "filas": len(group),
            })

    for index, (train, valid) in enumerate(cv_folds(frame, n_splits, ratios, start, cuts), start=1):
        rows.append({
            "bloque": f"pliegue {index}", "proceso": "(todos)",
            "desde": valid[PERIOD].min().date(), "hasta": valid[PERIOD].max().date(),
            "semanas": valid[PERIOD].nunique(), "filas": len(valid),
            "entrena_hasta": train[PERIOD].max().date(),
            "semanas_entrenamiento": train[PERIOD].nunique(),
        })
    return pd.DataFrame(rows)
