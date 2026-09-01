"""
Carga del panel semanal y construcción de las entradas de los baselines.
"""
from __future__ import annotations

from src.models.config import (
    CLEAN_DIR, FEATURES_DIR, FREQ, MA_WINDOWS, PERIOD, 
    PROCESS, PROCESSES, SEASON, TARGET, TRAIN_END
)
import pandas as pd


def latest(directory, pattern: str):
    """
    Archivo más reciente que cumple el patrón. Nunca se fija una fecha a mano.
    """
    matches = sorted(directory.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No hay archivos '{pattern}' en {directory}.")
    return matches[-1]


def data_stamp() -> str:
    """
    Fecha de la extracción vigente, p. ej. '2026-08-04'.
    """
    return latest(CLEAN_DIR, "demand_weekly_*.csv").stem.split("_")[-1]


def load_panel() -> pd.DataFrame:
    """
    Panel semanal por proceso: Period, Proceso, units.
    """
    path = latest(CLEAN_DIR, "demand_weekly_*.csv")
    panel = pd.read_csv(path, usecols=[PERIOD, PROCESS, TARGET])
    panel[PERIOD] = pd.to_datetime(panel[PERIOD], errors="coerce")
    panel = panel[panel[PROCESS].isin(PROCESSES)]

    weeks = pd.date_range(panel[PERIOD].min(), panel[PERIOD].max(), freq=FREQ)
    grid = pd.MultiIndex.from_product([weeks, PROCESSES], names=[PERIOD, PROCESS])
    panel = panel.set_index([PERIOD, PROCESS]).reindex(grid, fill_value=0.0).reset_index()
    panel = panel.sort_values([PROCESS, PERIOD]).reset_index(drop=True)

    return panel


def build(horizon: int, panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Panel con las entradas de los baselines reexpresadas al horizonte `horizon`.

    Columnas añadidas, todas con información disponible en `t - horizon`:
      `lag_h`       demanda del origen del pronóstico
      `lag_season`  misma semana del año anterior
      `moving_average_w`  media de las `w` semanas que terminan en el origen
    """
    panel = load_panel() if panel is None else panel
    out = panel.copy()

    groups = out[PROCESS]
    origin = out.groupby(PROCESS, observed=True)[TARGET].shift(horizon)

    out["lag_h"] = origin
    out["lag_season"] = out.groupby(PROCESS, observed=True)[TARGET].shift(SEASON)
    for window in MA_WINDOWS:
        out[f"moving_average_{window}"] = origin.groupby(groups, observed=True).transform(
            lambda serie, w=window: serie.rolling(w).mean()
        )

    return out.dropna().reset_index(drop=True)
