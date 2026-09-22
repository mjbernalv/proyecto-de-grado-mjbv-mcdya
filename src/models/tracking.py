"""
Registro de experimentos en MLflow.
"""
from __future__ import annotations

from src.models.config import EXPERIMENT, MODELS_DIR, PERIOD, TRACKING_URI
from contextlib import contextmanager
from src.config import env
from pathlib import Path
import pandas as pd
import sqlite3
import mlflow

PREDICTIONS_DIR = MODELS_DIR / "predictions"

def setup(experiment: str = EXPERIMENT) -> str:
    """
    Fija el backend SQLite y el experimento activo.
    """
    env.MLFLOW_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=env.MLFLOW_ARTIFACTS_DIR.as_uri())
    mlflow.set_experiment(experiment)
    return experiment


@contextmanager
def run(name: str, *, nested: bool = False, tags: dict | None = None, params: dict | None = None):
    """
    Corrida de MLflow con las etiquetas comunes del proyecto ya puestas.
    """
    with mlflow.start_run(run_name=name, nested=nested) as active:
        mlflow.set_tags({"proyecto": "demanda-textil", "granularidad": "weekly",
                         **{key: str(value) for key, value in (tags or {}).items()}})
        if params:
            mlflow.log_params(params)
        yield active


def log_metrics(metrics: dict, prefix: str = "") -> None:
    """
    Registra métricas, descartando las no finitas (MAPE puede ser NaN).
    """
    mlflow.log_metrics({f"{prefix}{key}": float(value) for key, value in metrics.items()
                        if pd.notna(value)})


def results(experiment: str = EXPERIMENT, tracking_uri: str = TRACKING_URI) -> pd.DataFrame:
    """
    Tabla comparativa de las corridas padre, ordenada por WMAPE de validación.
    """
    mlflow.set_tracking_uri(tracking_uri)
    runs = mlflow.search_runs(experiment_names=[experiment])
    if runs.empty:
        return runs

    if "tags.mlflow.parentRunId" in runs.columns:
        runs = runs[runs["tags.mlflow.parentRunId"].isna()]
    runs = runs.dropna(subset=["metrics.cv_wmape"])

    for tag, default in (("tags.historia", "completa"), ("tags.entradas", "panel")):
        column = runs[tag] if tag in runs.columns else pd.Series(index=runs.index, dtype=object)
        runs = runs.assign(**{tag: column.fillna(default)})

    runs = (runs.sort_values("start_time", ascending=False)
                .drop_duplicates(subset=["tags.modelo", "tags.horizonte", "tags.historia",
                                         "tags.entradas"]))

    columns = ["tags.modelo", "tags.horizonte", "tags.historia", "tags.entradas", "tags.familia",
               "metrics.cv_wmape", "metrics.cv_mape", "metrics.cv_smape", "metrics.cv_mae",
               "metrics.cv_rmse", "metrics.test_wmape", "tags.data_stamp", "run_id"]
    table = runs[[column for column in columns if column in runs.columns]]
    table = table.rename(columns=lambda name: name.split(".", 1)[-1]).dropna(axis=1, how="all")
    return table.sort_values(["horizonte", "cv_wmape"]).reset_index(drop=True)


def read_export(path, experiment: str = EXPERIMENT) -> pd.DataFrame:
    """
    Lee un backend SQLite de MLflow por SQL
    """
    path = str(path)
    if path.startswith("sqlite:///"):
        path = path[len("sqlite:///"):]
    if not Path(path).exists():
        raise FileNotFoundError(f"No hay un backend de mlflow en '{path}'.")

    con = sqlite3.connect(path)
    try:
        found = pd.read_sql("select experiment_id from experiments where name = ?",
                            con, params=(experiment,))
        if found.empty:
            return pd.DataFrame()

        runs = pd.read_sql(
            "select run_uuid, start_time from runs "
            "where experiment_id = ? and lifecycle_stage = 'active'",
            con, params=(str(found.iloc[0, 0]),),
        )
        if runs.empty:
            return pd.DataFrame()

        tags = pd.read_sql("select run_uuid, key, value from tags", con)
        metrics = pd.read_sql("select run_uuid, key, value from latest_metrics", con)
    finally:
        con.close()

    tags_wide = tags.pivot(index="run_uuid", columns="key", values="value")
    metrics_wide = (metrics.pivot(index="run_uuid", columns="key", values="value")
                    .apply(pd.to_numeric, errors="coerce"))
    table = runs.set_index("run_uuid").join(tags_wide).join(metrics_wide)

    if "mlflow.parentRunId" in table.columns:
        table = table[table["mlflow.parentRunId"].isna()]
    table = table.dropna(subset=["cv_wmape"])

    for column, default in (("historia", "completa"), ("entradas", "panel")):
        if column not in table.columns:
            table[column] = default
        table[column] = table[column].fillna(default)

    table = (table.sort_values("start_time", ascending=False)
                  .drop_duplicates(subset=["modelo", "horizonte", "historia", "entradas"]))

    keep = ["modelo", "horizonte", "historia", "entradas", "familia", "cv_wmape", "cv_mape",
            "cv_smape", "cv_mae", "cv_rmse", "test_wmape", "data_stamp"]
    table = table[[column for column in keep if column in table.columns]].reset_index(drop=True)
    table["horizonte"] = pd.to_numeric(table["horizonte"], errors="coerce")
    return table.sort_values(["horizonte", "cv_wmape"]).reset_index(drop=True)


def predictions_path(name: str, horizon: int, familia: str,
                     history: str = "completa", inputs: str = "panel") -> Path:
    """
    Ruta del CSV de predicciones de validación cruzada de un modelo
    """
    return PREDICTIONS_DIR / familia / name / f"h{horizon}_{history}_{inputs}.csv"


def save_predictions(predictions: pd.DataFrame, name: str, horizon: int, familia: str,
                     history: str = "completa", inputs: str = "panel") -> Path:
    """
    Guarda las predicciones de validación cruzada de un modelo
    """
    destino = predictions_path(name, horizon, familia, history, inputs)
    destino.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(destino, index=False)
    return destino


def load_predictions(name: str, horizon: int, familia: str,
                     history: str = "completa", inputs: str = "panel") -> pd.DataFrame | None:
    """
    Lee las predicciones que dejó `save_predictions`, o `None` si esa combinación no se guardó
    """
    path = predictions_path(name, horizon, familia, history, inputs)
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=[PERIOD])
