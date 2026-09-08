"""
Orquestación del banco de modelos y CLI (`uv run models ...`).
    uv run models splits                 imprime la partición y los pliegues
    uv run models baselines              valida todos los baselines y registra en MLflow
    uv run models statistical            valida los modelos estadísticos
    uv run models ml                     valida los modelos de aprendizaje automático
    uv run models baselines --test       añade la evaluación sobre el bloque de prueba
    uv run models report                 tabla comparativa leída de MLflow
"""
from __future__ import annotations

from src.models.config import HORIZONS, MODELS_DIR, N_SPLITS, PERIOD, PROCESS, SPLIT_RATIOS, START_DATES, TARGET
from src.models import baselines, data, metrics, ml, splits, statistical, tracking
from src.models.statistical import STATISTICAL
from src.models.baselines import BASELINES
from src.models.base import BaseForecaster
from src.config.logger import logger
from src.models.ml import ML
import pandas as pd
import argparse

MODELS = {**BASELINES, **STATISTICAL, **ML}


def build(name: str, horizon: int, **params) -> BaseForecaster:
    """
    Instancia el modelo que corresponda al nombre, sin ajustar.
    """
    if name in BASELINES:
        return baselines.build(name, horizon, **params)
    if name in STATISTICAL:
        return statistical.build(name, horizon, **params)
    if name in ML:
        return ml.build(name, horizon, **params)
    raise KeyError(f"Modelo '{name}' desconocido. Disponibles: {list(MODELS)}.")


def predict(name: str, train: pd.DataFrame, future: pd.DataFrame, horizon: int):
    """
    Ajusta el modelo sobre `train` y pronostica `future`.
    """
    return build(name, horizon).fit(train).predict(future)


def family(name: str) -> str:
    if name in BASELINES:
        return "baseline"
    if name in STATISTICAL:
        return "statistical"
    return "ml"


# Validación cruzada
def cross_validate(name: str, horizon: int, frame: pd.DataFrame | None = None, n_splits: int = N_SPLITS) -> pd.DataFrame:
    """
    Predicciones de un modelo en cada pliegue: Period, Proceso, units, pred, fold.
    """
    frame = data.build(horizon) if frame is None else frame

    blocks = []
    for index, (train, valid) in enumerate(splits.cv_folds(frame, n_splits), start=1):
        blocks.append(
            valid[[PERIOD, PROCESS, TARGET]]
            .assign(pred=predict(name, train, valid, horizon), fold=index)
        )
    return pd.concat(blocks, ignore_index=True).assign(modelo=name, horizonte=horizon)


def test_predictions(name: str, horizon: int, frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Reajusta sobre train + validation y pronostica el bloque de prueba (una sola vez).
    """
    frame = data.build(horizon) if frame is None else frame
    parts = splits.split(frame)
    development = pd.concat([parts["train"], parts["validation"]])

    return (
        parts["test"][[PERIOD, PROCESS, TARGET]]
        .assign(pred=predict(name, development, parts["test"], horizon),
                modelo=name, horizonte=horizon)
    )


def per_process_metrics(names, horizon: int, frame: pd.DataFrame | None = None,
                        n_splits: int = N_SPLITS) -> tuple[dict, pd.DataFrame]:
    """
    Valida varios modelos y desglosa sus métricas por proceso.

    Devuelve las predicciones de cada modelo —para poder graficarlas después sin repetir la
    validación cruzada— y una tabla larga sin la fila agregada, que es la que permite elegir
    un ganador distinto en cada proceso.
    """
    frame = data.build(horizon) if frame is None else frame

    predictions, blocks = {}, []
    for name in names:
        predictions[name] = cross_validate(name, horizon, frame, n_splits)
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
def run_models(horizons=HORIZONS, models=None, *, n_splits: int = N_SPLITS,
               test: bool = False, log: bool = True) -> pd.DataFrame:
    """
    Valida cada modelo en cada horizonte y devuelve la tabla comparativa.
    """
    models = list(models or BASELINES)
    stamp = data.data_stamp()
    if log:
        tracking.setup()

    rows = []
    for horizon in horizons:
        frame = data.build(horizon)
        for name in models:
            per_fold = fold_metrics(cross_validate(name, horizon, frame, n_splits))
            average = per_fold[list(metrics.METRICS)].mean().to_dict()

            scores = None
            if test:
                prediction = test_predictions(name, horizon, frame)
                scores = metrics.evaluate(prediction[TARGET], prediction["pred"])

            if log:
                _log(name, horizon, per_fold, average, scores, stamp)

            rows.append({"modelo": name, "horizonte": horizon, **average,
                         **({f"test_{key}": value for key, value in scores.items()} if scores else {})})
            logger.info("%s h=%s  wmape=%.4f", name, horizon, average["wmape"])

    return pd.DataFrame(rows).sort_values(["horizonte", "wmape"]).reset_index(drop=True)


def _log(name: str, horizon: int, per_fold: pd.DataFrame, average: dict,
         scores: dict | None, stamp: str) -> None:
    """
    Una corrida padre por (modelo, horizonte) y una corrida hija por pliegue.
    """
    tags = {"modelo": name, "horizonte": horizon, "familia": family(name), "data_stamp": stamp}
    params = {"modelo": name, "horizonte": horizon, "n_splits": len(per_fold),
              "split_ratios": SPLIT_RATIOS, "start_dates": START_DATES or "completa"}

    with tracking.run(f"{name}-h{horizon}", tags=tags, params=params):
        for fold in per_fold.to_dict("records"):
            with tracking.run(f"{name}-h{horizon}-fold{fold['fold']}", nested=True, tags=tags):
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

    for command, familia in (("baselines", BASELINES), ("statistical", STATISTICAL), ("ml", ML)):
        bench = commands.add_parser(command, help=f"Valida {command} y registra en MLflow.")
        bench.add_argument("--horizons", type=int, nargs="+", default=list(HORIZONS))
        bench.add_argument("--models", nargs="+", choices=list(familia), default=list(familia))
        bench.add_argument("--test", action="store_true", help="Evalúa también el bloque de prueba.")
        bench.add_argument("--no-log", action="store_true", help="No registra en MLflow.")

    commands.add_parser("report", help="Tabla comparativa desde MLflow.")
    args = parser.parse_args()

    if args.command == "splits":
        print(splits.describe(data.build(args.horizon)).to_string(index=False))

    elif args.command in ("baselines", "statistical", "ml"):
        table = run_models(args.horizons, args.models, test=args.test, log=not args.no_log)
        print(table.to_string(index=False))
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        destino = MODELS_DIR / f"{args.command}_results.csv"
        table.to_csv(destino, index=False)
        logger.info("Resultados en %s", destino)

    elif args.command == "report":
        table = tracking.results()
        print("Sin corridas registradas." if table.empty else table.to_string(index=False))


if __name__ == "__main__":
    main()
