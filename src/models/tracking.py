"""
Registro de experimentos en MLflow.
"""
from __future__ import annotations

from src.models.config import EXPERIMENT, TRACKING_URI
from contextlib import contextmanager
from src.config import env
import pandas as pd
import mlflow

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


def results(experiment: str = EXPERIMENT) -> pd.DataFrame:
    """
    Tabla comparativa de las corridas padre, ordenada por WMAPE de validación.
    """
    mlflow.set_tracking_uri(TRACKING_URI)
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
