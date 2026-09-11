"""
Orquestación del banco de modelos y CLI (`uv run models ...`).
    uv run models splits                 imprime la partición y los pliegues
    uv run models baselines              valida todos los baselines y registra en MLflow
    uv run models statistical            valida los modelos estadísticos
    uv run models ml                     valida los modelos de aprendizaje automático
    uv run models deep                   valida las redes de aprendizaje profundo
    uv run models baselines --test       añade la evaluación sobre el bloque de prueba
    uv run models statistical --history completa 2023
                                         corre el mismo banco con toda la historia y recortado
    uv run models report                 tabla comparativa leída de MLflow
"""
from __future__ import annotations

from src.models.config import (
    HISTORY_STARTS, HORIZONS, MODELS_DIR, N_SPLITS, PERIOD, PROCESS, SPLIT_RATIOS,
    START_DATES, TARGET
)
from src.models import baselines, data, deep, metrics, ml, splits, statistical, tracking
from src.models.statistical import STATISTICAL
from src.models.baselines import BASELINES
from src.models.base import BaseForecaster
from src.config.logger import logger
from src.models.deep import DEEP
from src.models.ml import ML
import pandas as pd
import argparse

MODELS = {**BASELINES, **STATISTICAL, **ML, **DEEP}


def build(name: str, horizon: int, start: str | None = None, **params) -> BaseForecaster:
    """
    Instancia el modelo que corresponda al nombre, sin ajustar.
    """
    params = {**params, "start": start}
    if name in BASELINES:
        return baselines.build(name, horizon, **params)
    if name in STATISTICAL:
        return statistical.build(name, horizon, **params)
    if name in ML:
        return ml.build(name, horizon, **params)
    if name in DEEP:
        return deep.build(name, horizon, **params)
    raise KeyError(f"Modelo '{name}' desconocido. Disponibles: {list(MODELS)}.")


def predict(name: str, train: pd.DataFrame, future: pd.DataFrame, horizon: int,
            start: str | None = None):
    """
    Ajusta el modelo sobre `train` y pronostica `future`.
    """
    return build(name, horizon, start).fit(train).predict(future)


def family(name: str) -> str:
    if name in BASELINES:
        return "baseline"
    if name in STATISTICAL:
        return "statistical"
    return "ml" if name in ML else "deep"


# Validación cruzada
def cross_validate(name: str, horizon: int, frame: pd.DataFrame | None = None,
                   n_splits: int = N_SPLITS, start: str | None = None) -> pd.DataFrame:
    """
    Predicciones de un modelo en cada pliegue: Period, Proceso, units, pred, fold.

    `start` recorta el entrenamiento de cada pliegue; los tramos de validación no se mueven.
    """
    frame = data.build(horizon) if frame is None else frame

    blocks = []
    for index, (train, valid) in enumerate(splits.cv_folds(frame, n_splits, start=start), start=1):
        blocks.append(
            valid[[PERIOD, PROCESS, TARGET]]
            .assign(pred=predict(name, train, valid, horizon, start), fold=index)
        )
    return pd.concat(blocks, ignore_index=True).assign(modelo=name, horizonte=horizon)


def test_predictions(name: str, horizon: int, frame: pd.DataFrame | None = None,
                     start: str | None = None) -> pd.DataFrame:
    """
    Reajusta sobre train + validation y pronostica el bloque de prueba (una sola vez).
    """
    frame = data.build(horizon) if frame is None else frame
    parts = splits.split(frame, start=start)
    development = pd.concat([parts["train"], parts["validation"]])

    return (
        parts["test"][[PERIOD, PROCESS, TARGET]]
        .assign(pred=predict(name, development, parts["test"], horizon, start),
                modelo=name, horizonte=horizon)
    )


def per_process_metrics(names, horizon: int, frame: pd.DataFrame | None = None,
                        n_splits: int = N_SPLITS,
                        start: str | None = None) -> tuple[dict, pd.DataFrame]:
    """
    Valida varios modelos y desglosa sus métricas por proceso.

    Devuelve las predicciones de cada modelo —para poder graficarlas después sin repetir la
    validación cruzada— y una tabla larga sin la fila agregada, que es la que permite elegir
    un ganador distinto en cada proceso.
    """
    frame = data.build(horizon) if frame is None else frame

    predictions, blocks = {}, []
    for name in names:
        predictions[name] = cross_validate(name, horizon, frame, n_splits, start)
        scores = metrics.evaluate_by_process(predictions[name], predictions[name]["pred"])
        blocks.append(scores[scores["ambito"] != "TOTAL"].assign(modelo=name))

    return predictions, pd.concat(blocks, ignore_index=True)


def best_by_process(scores: pd.DataFrame, metric: str = "wmape") -> pd.Series:
    """
    Modelo de menor error en cada proceso, a partir de la tabla de `per_process_metrics`.
    """
    return (scores.sort_values(metric)
            .groupby("ambito", observed=True)["modelo"]
            .first())


def fold_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """
    Métricas por pliegue a partir de las predicciones.
    """
    rows = [
        {"fold": int(fold), "semanas": block[PERIOD].nunique(),
         **metrics.evaluate(block[TARGET], block["pred"])}
        for fold, block in predictions.groupby("fold", observed=True)
    ]
    return pd.DataFrame(rows)


# Experimento
def history_start(history: str) -> str | None:
    """
    Primera semana de entrenamiento del escenario. `None` significa toda la historia.
    """
    if history not in HISTORY_STARTS:
        raise KeyError(f"Escenario '{history}' desconocido. Disponibles: {list(HISTORY_STARTS)}.")
    return HISTORY_STARTS[history]


def run_models(horizons=HORIZONS, models=None, *, n_splits: int = N_SPLITS,
               test: bool = False, log: bool = True,
               history: str = "completa") -> pd.DataFrame:
    """
    Valida cada modelo en cada horizonte y devuelve la tabla comparativa.

    `history` elige el escenario de historia de entrenamiento (`HISTORY_STARTS`). La partición no
    depende del escenario: solo cambia desde cuándo se entrena, así que las tablas de dos
    escenarios se comparan fila a fila.
    """
    models = list(models or BASELINES)
    start = history_start(history)
    stamp = data.data_stamp()
    if log:
        tracking.setup()

    rows = []
    for horizon in horizons:
        frame = data.build(horizon)
        for name in models:
            try:
                per_fold = fold_metrics(cross_validate(name, horizon, frame, n_splits, start))
            except Exception as error:   # un modelo que no converge no debe tumbar el banco
                logger.error("%s h=%s historia=%s falló: %s", name, horizon, history, error)
                rows.append({"modelo": name, "horizonte": horizon, "historia": history,
                             "error": str(error)})
                continue

            average = per_fold[list(metrics.METRICS)].mean().to_dict()

            scores = None
            if test:
                prediction = test_predictions(name, horizon, frame, start)
                scores = metrics.evaluate(prediction[TARGET], prediction["pred"])

            if log:
                _log(name, horizon, per_fold, average, scores, stamp, history, start)

            rows.append({"modelo": name, "horizonte": horizon, "historia": history, **average,
                         **({f"test_{key}": value for key, value in scores.items()} if scores else {})})
            logger.info("%s h=%s historia=%s  wmape=%.4f", name, horizon, history, average["wmape"])

    table = pd.DataFrame(rows)
    order = [column for column in ("horizonte", "wmape") if column in table.columns]
    return table.sort_values(order).reset_index(drop=True)


def run_histories(horizons=HORIZONS, models=None, histories=None, **options) -> pd.DataFrame:
    """
    Corre el mismo banco bajo varios escenarios de historia y apila las tablas.
    """
    histories = list(histories or HISTORY_STARTS)
    tables = [run_models(horizons, models, history=history, **options) for history in histories]
    return pd.concat(tables, ignore_index=True)


def compare_histories(table: pd.DataFrame, metric: str = "wmape") -> pd.DataFrame:
    """
    Escenarios enfrentados: una fila por modelo y horizonte, una columna por historia.
    """
    wide = (table.pivot_table(index=["modelo", "horizonte"], columns="historia", values=metric)
            .rename_axis(columns=None).reset_index())

    reference = "completa"
    others = [column for column in wide.columns if column not in ("modelo", "horizonte", reference)]
    if reference in wide.columns and len(others) == 1:
        wide["delta"] = wide[others[0]] - wide[reference]
        wide["mejora_%"] = wide["delta"] / wide[reference] * 100

    return wide.sort_values(["horizonte", reference if reference in wide.columns else "modelo"])


def _log(name: str, horizon: int, per_fold: pd.DataFrame, average: dict,
         scores: dict | None, stamp: str, history: str = "completa",
         start: str | None = None) -> None:
    """
    Una corrida padre por (modelo, horizonte, historia) y una corrida hija por pliegue.
    """
    tags = {"modelo": name, "horizonte": horizon, "familia": family(name), "data_stamp": stamp,
            "historia": history}
    params = {"modelo": name, "horizonte": horizon, "n_splits": len(per_fold),
              "split_ratios": SPLIT_RATIOS, "start_dates": START_DATES or "completa",
              "historia": history, "history_start": start or "sin recorte"}
    suffix = "" if history == "completa" else f"-{history}"

    with tracking.run(f"{name}-h{horizon}{suffix}", tags=tags, params=params):
        for fold in per_fold.to_dict("records"):
            with tracking.run(f"{name}-h{horizon}{suffix}-fold{fold['fold']}", nested=True, tags=tags):
                tracking.log_metrics({key: fold[key] for key in metrics.METRICS}, prefix="fold_")
        tracking.log_metrics(average, prefix="cv_")
        if scores:
            tracking.log_metrics(scores, prefix="test_")


# CLI
def main() -> None:
    parser = argparse.ArgumentParser(description="Banco de baselines de demanda semanal.")
    commands = parser.add_subparsers(dest="command", required=True)

    show = commands.add_parser("splits", help="Imprime la partición y los pliegues.")
    show.add_argument("--horizon", type=int, default=HORIZONS[0])
    show.add_argument("--history", choices=list(HISTORY_STARTS), default="completa",
                      help="Escenario de historia de entrenamiento.")

    for command, familia in (("baselines", BASELINES), ("statistical", STATISTICAL), ("ml", ML), ("deep", DEEP)):
        bench = commands.add_parser(command, help=f"Valida {command} y registra en MLflow.")
        bench.add_argument("--horizons", type=int, nargs="+", default=list(HORIZONS))
        bench.add_argument("--models", nargs="+", choices=list(familia), default=list(familia))
        bench.add_argument("--test", action="store_true", help="Evalúa también el bloque de prueba.")
        bench.add_argument("--no-log", action="store_true", help="No registra en MLflow.")
        bench.add_argument("--history", nargs="+", choices=list(HISTORY_STARTS),
                           default=["completa"],
                           help="Escenarios de historia de entrenamiento a correr.")

    commands.add_parser("report", help="Tabla comparativa desde MLflow.")
    args = parser.parse_args()

    if args.command == "splits":
        print(splits.describe(data.build(args.horizon),
                              start=history_start(args.history)).to_string(index=False))

    elif args.command in ("baselines", "statistical", "ml", "deep"):
        table = run_histories(args.horizons, args.models, args.history,
                              test=args.test, log=not args.no_log)
        print(table.to_string(index=False))
        if len(args.history) > 1:
            print("\nEscenarios enfrentados (WMAPE de validación):")
            print(compare_histories(table).round(4).to_string(index=False))

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        destino = MODELS_DIR / f"{args.command}_results.csv"
        table.to_csv(destino, index=False)
        logger.info("Resultados en %s", destino)

    elif args.command == "report":
        table = tracking.results()
        print("Sin corridas registradas." if table.empty else table.to_string(index=False))


if __name__ == "__main__":
    main()
