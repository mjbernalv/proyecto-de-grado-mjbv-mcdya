"""
Orquestación del banco de modelos y CLI (`uv run models ...`).
    uv run models splits                 imprime la partición y los pliegues
    uv run models baselines              valida todos los baselines y registra en MLflow
    uv run models statistical            valida los modelos estadísticos
    uv run models ml                     valida los modelos de aprendizaje automático
    uv run models deep                   valida las redes de aprendizaje profundo
    uv run models foundation             valida los modelos fundacionales preentrenados
    uv run models hybrid                 valida los híbridos lineal + no lineal
    uv run models ensemble               valida los ensambles de varios modelos
    uv run models baselines --test       añade la evaluación sobre el bloque de prueba
    uv run models statistical --history completa 2023
                                         corre el mismo banco con toda la historia y recortado
    uv run models ml --inputs panel matriz
                                         el panel (5 variables) frente a la matriz (175)
    uv run models tune --models lightgbm --horizons 1 --inputs matriz
                                         Optuna: hiperparámetros, variables y transformación
    uv run models report                 tabla comparativa leída de MLflow

Tres ejes de experimento, todos con las mismas ventanas de evaluación:
    historia   desde cuándo se entrena     (`completa` | `2023`)
    entradas   qué ve el modelo            (`panel` | `matriz`)
    horizonte  a cuántas semanas pronostica
"""
from __future__ import annotations

from src.models.config import (
    HISTORY_STARTS, HORIZONS, INPUTS, MODELS_DIR, N_SPLITS, N_TRIALS, PERIOD, PROCESS,
    PROCESSES, SPLIT_RATIOS, START_DATES, TARGET
)
from src.models import (
    baselines, data, deep, ensemble, features, foundation, hybrid, metrics, ml, selection,
    splits, statistical, tracking
)
from src.models.statistical import STATISTICAL
from src.models.baselines import BASELINES
from src.models.ensemble import ENSEMBLES
from src.models.base import BaseForecaster
from src.config.logger import logger
from src.models.foundation import FOUNDATION
from src.models.hybrid import HYBRID
from src.models.deep import DEEP
from src.models.ml import ML
import pandas as pd
import argparse

MODELS = {**BASELINES, **STATISTICAL, **ML, **DEEP, **FOUNDATION, **HYBRID, **ENSEMBLES}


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
    if name in FOUNDATION:
        return foundation.build(name, horizon, **params)
    if name in HYBRID:
        return hybrid.build(name, horizon, **params)
    if name in ENSEMBLES:
        return ensemble.build(name, horizon, **params)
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
    if name in ML:
        return "ml"
    if name in FOUNDATION:
        return "foundation"
    if name in HYBRID:
        return "hibrido"
    if name in ENSEMBLES:
        return "ensamble"
    return "deep"


# Entradas: el panel de cinco columnas o la matriz de características
def frame_for(inputs: str, horizon: int) -> tuple[pd.DataFrame, tuple | None]:
    """
    Marco y cortes de la partición según las entradas elegidas.
    """
    if inputs == "panel":
        return data.build(horizon), None
    if inputs == "matriz":
        return features.build(horizon), splits.canonical_cuts()
    raise KeyError(f"Entradas '{inputs}' desconocidas. Disponibles: {list(INPUTS)}.")


def default_features(inputs: str, frame: pd.DataFrame, horizon: int,
                     start: str | None = None, cuts: tuple | None = None) -> dict:
    """
    Variables con las que corre un modelo tabular cuando no se le dan explícitamente.
    """
    if inputs != "matriz":
        return {}

    train_block = splits.split(frame, start=start, cuts=cuts)["train"]
    columns, dropped = selection.correlation_filter(
        train_block, selection.candidates(frame, horizon), horizon=horizon)
    logger.info("entradas=matriz h=%s: %d variables tras el prefiltro (%d descartadas por "
                "redundancia)", horizon, len(columns), len(dropped))
    return {"features": columns}


def check_inputs(names, inputs: str) -> None:
    """
    Falla si algún modelo no puede consumir esas entradas.
    """
    if inputs != "matriz":
        return

    recursive = [name for name in names if name.endswith("_recursive")]
    if recursive:
        raise ValueError(
            f"{recursive} son recursivos y reconstruyen sus entradas a mano, así que no pueden "
            "consumir la matriz. Córralos con --inputs panel, o use sus variantes directas."
        )

    unsupported = [name for name in names
                  if name not in ML and name not in DEEP and name not in FOUNDATION]
    if unsupported:
        raise ValueError(
            f"{unsupported} no consumen una matriz de diseño directamente: los baselines y los "
            "estadísticos trabajan sobre la serie, y los híbridos y ensambles resuelven las "
            "entradas de cada componente por su cuenta. Córralos con --inputs panel."
        )

    foundation_models = [name for name in names if name in FOUNDATION]
    if foundation_models:
        raise ValueError(
            f"{foundation_models} son modelos fundacionales: como Chronos-Bolt solo ve la "
            "historia del objetivo, no tendría qué hacer con las 175 columnas de la matriz. "
            "Córralos con --inputs panel."
        )

    no_exog = [name for name in names if name in DEEP and name not in deep.SUPPORTS_EXOG]
    if no_exog:
        raise ValueError(
            f"{no_exog} no admiten variables exógenas —su variante exógena sería NBEATSx— así "
            "que sobre la matriz no tendrían nada que hacer con las 175 columnas. Córralos con "
            "--inputs panel."
        )


# Validación cruzada
def cross_validate(name: str, horizon: int, frame: pd.DataFrame | None = None,
                   n_splits: int = N_SPLITS, start: str | None = None,
                   cuts: tuple | None = None, **params) -> pd.DataFrame:
    """
    Predicciones de un modelo en cada pliegue: Period, Proceso, units, pred, fold.

    `start` recorta el entrenamiento de cada pliegue; los tramos de validación no se mueven.
    `params` llega al modelo, y es como se reajusta un ganador con su configuración.
    """
    frame = data.build(horizon) if frame is None else frame

    blocks = []
    for index, (train, valid) in enumerate(
            splits.cv_folds(frame, n_splits, start=start, cuts=cuts), start=1):
        prediction = build(name, horizon, start, **params).fit(train).predict(valid)
        blocks.append(
            valid[[PERIOD, PROCESS, TARGET]].assign(pred=prediction, fold=index)
        )
    return pd.concat(blocks, ignore_index=True).assign(modelo=name, horizonte=horizon)


def test_predictions(name: str, horizon: int, frame: pd.DataFrame | None = None,
                     start: str | None = None, cuts: tuple | None = None,
                     **params) -> pd.DataFrame:
    """
    Reajusta sobre train + validation y pronostica el bloque de prueba (una sola vez).
    """
    frame = data.build(horizon) if frame is None else frame
    parts = splits.split(frame, start=start, cuts=cuts)
    development = pd.concat([parts["train"], parts["validation"]])

    prediction = build(name, horizon, start, **params).fit(development).predict(parts["test"])
    return (
        parts["test"][[PERIOD, PROCESS, TARGET]]
        .assign(pred=prediction, modelo=name, horizonte=horizon)
    )


def per_process_metrics(names, horizon: int, frame: pd.DataFrame | None = None,
                        n_splits: int = N_SPLITS, start: str | None = None,
                        cuts: tuple | None = None, **params) -> tuple[dict, pd.DataFrame]:
    """
    Valida varios modelos y desglosa sus métricas por proceso.

    Devuelve las predicciones de cada modelo —para poder graficarlas después sin repetir la
    validación cruzada— y una tabla larga sin la fila agregada, que es la que permite elegir
    un ganador distinto en cada proceso.
    """
    frame = data.build(horizon) if frame is None else frame

    predictions, blocks = {}, []
    for name in names:
        predictions[name] = cross_validate(name, horizon, frame, n_splits, start, cuts, **params)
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
               test: bool = False, log: bool = True, history: str = "completa",
               inputs: str = "panel", params: dict | None = None) -> pd.DataFrame:
    """
    Valida cada modelo en cada horizonte y devuelve la tabla comparativa.
    """
    models = list(models or BASELINES)
    check_inputs(models, inputs)
    start = history_start(history)
    params = params or {}
    stamp = data.data_stamp()
    if log:
        tracking.setup()

    rows = []
    for horizon in horizons:
        frame, cuts = frame_for(inputs, horizon)
        defaults = default_features(inputs, frame, horizon, start, cuts)

        for name in models:
            label = f"{name} h={horizon} historia={history} entradas={inputs}"
            settings = {**defaults, **params.get(name, {})}
            try:
                predictions = cross_validate(name, horizon, frame, n_splits, start, cuts,
                                             **settings)
                per_fold = fold_metrics(predictions)
            except Exception as error:   # un modelo que no converge no debe tumbar el banco
                logger.error("%s falló: %s", label, error)
                rows.append({"modelo": name, "horizonte": horizon, "historia": history,
                             "entradas": inputs, "error": str(error)})
                continue

            average = per_fold[list(metrics.METRICS)].mean().to_dict()

            scores = None
            if test:
                prediction = test_predictions(name, horizon, frame, start, cuts, **settings)
                scores = metrics.evaluate(prediction[TARGET], prediction["pred"])

            if log:
                tracking.save_predictions(predictions, name, horizon, family(name), history, inputs)
                _log(name, horizon, per_fold, average, scores, stamp, history, start, inputs)

            rows.append({"modelo": name, "horizonte": horizon, "historia": history,
                         "entradas": inputs, **average,
                         **({f"test_{key}": value for key, value in scores.items()} if scores else {})})
            logger.info("%s  wmape=%.4f", label, average["wmape"])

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


def usable_on(names, inputs: str) -> list[str]:
    """
    Los modelos de `names` que pueden consumir esas entradas.
    """
    if inputs != "matriz":
        return list(names)
    return [name for name in names
            if not name.endswith("_recursive")
            and not (name in DEEP and name not in deep.SUPPORTS_EXOG)
            and name not in FOUNDATION]


def run_inputs(horizons=HORIZONS, models=None, sources=None, **options) -> pd.DataFrame:
    """
    Corre el mismo banco con el panel y con la matriz, y apila las tablas.
    """
    sources = list(sources or INPUTS)
    models = list(models or ML)

    tables = []
    for source in sources:
        subset = usable_on(models, source)
        skipped = sorted(set(models) - set(subset))
        if skipped:
            logger.info("entradas=%s: se omiten %s", source, skipped)
        tables.append(run_models(horizons, subset, inputs=source, **options))

    return pd.concat(tables, ignore_index=True)


def compare_inputs(table: pd.DataFrame, metric: str = "wmape") -> pd.DataFrame:
    """
    Panel frente a matriz: una fila por modelo y horizonte, una columna por entrada.
    """
    wide = (table.pivot_table(index=["modelo", "horizonte"], columns="entradas", values=metric)
            .rename_axis(columns=None).reset_index())

    if {"panel", "matriz"} <= set(wide.columns):
        wide["delta"] = wide["matriz"] - wide["panel"]
        wide["mejora_%"] = wide["delta"] / wide["panel"] * 100

    return wide.sort_values(["horizonte", "panel" if "panel" in wide.columns else "modelo"])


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
         start: str | None = None, inputs: str = "panel") -> None:
    """
    Una corrida padre por (modelo, horizonte, historia, entradas) y una hija por pliegue.
    """
    tags = {"modelo": name, "horizonte": horizon, "familia": family(name), "data_stamp": stamp,
            "historia": history, "entradas": inputs}
    params = {"modelo": name, "horizonte": horizon, "n_splits": len(per_fold),
              "split_ratios": SPLIT_RATIOS, "start_dates": START_DATES or "completa",
              "historia": history, "history_start": start or "sin recorte", "entradas": inputs}
    suffix = "" if history == "completa" else f"-{history}"
    suffix += "" if inputs == "panel" else f"-{inputs}"

    with tracking.run(f"{name}-h{horizon}{suffix}", tags=tags, params=params):
        for fold in per_fold.to_dict("records"):
            with tracking.run(f"{name}-h{horizon}{suffix}-fold{fold['fold']}", nested=True, tags=tags):
                tracking.log_metrics({key: fold[key] for key in metrics.METRICS}, prefix="fold_")
        tracking.log_metrics(average, prefix="cv_")
        if scores:
            tracking.log_metrics(scores, prefix="test_")


# CLI
def main() -> None:
    parser = argparse.ArgumentParser(description="Banco de modelos de demanda semanal.")
    commands = parser.add_subparsers(dest="command", required=True)

    show = commands.add_parser("splits", help="Imprime la partición y los pliegues.")
    show.add_argument("--horizon", type=int, default=HORIZONS[0])
    show.add_argument("--history", choices=list(HISTORY_STARTS), default="completa",
                      help="Escenario de historia de entrenamiento.")
    show.add_argument("--inputs", choices=list(INPUTS), default="panel",
                      help="Panel o matriz de características.")

    for command, familia in (("baselines", BASELINES), ("statistical", STATISTICAL),
                             ("ml", ML), ("deep", DEEP), ("foundation", FOUNDATION),
                             ("hybrid", HYBRID), ("ensemble", ENSEMBLES)):
        bench = commands.add_parser(command, help=f"Valida {command} y registra en MLflow.")
        bench.add_argument("--horizons", type=int, nargs="+", default=list(HORIZONS))
        bench.add_argument("--models", nargs="+", choices=list(familia), default=list(familia))
        bench.add_argument("--test", action="store_true", help="Evalúa también el bloque de prueba.")
        bench.add_argument("--no-log", action="store_true", help="No registra en MLflow.")
        bench.add_argument("--history", nargs="+", choices=list(HISTORY_STARTS),
                           default=["completa"],
                           help="Escenarios de historia de entrenamiento a correr.")
        if command == "ml":
            bench.add_argument("--inputs", nargs="+", choices=list(INPUTS), default=["panel"],
                               help="Entradas a correr: panel, matriz o ambas.")

    tune = commands.add_parser("tune", help="Ajusta con Optuna y registra el estudio.")
    tune.add_argument("--models", nargs="+", required=True, choices=list(ML) + list(STATISTICAL) + list(DEEP))
    tune.add_argument("--horizons", type=int, nargs="+", default=[HORIZONS[0]])
    tune.add_argument("--history", nargs="+", choices=list(HISTORY_STARTS), default=["completa"])
    tune.add_argument("--inputs", nargs="+", choices=list(INPUTS), default=["panel"])
    tune.add_argument("--process", nargs="+", choices=list(PROCESSES), default=[None],
                      help="Un estudio por proceso en vez de uno compartido.")
    tune.add_argument("--metric", nargs="+", choices=list(metrics.SELECTION_LOSSES),
                      default=["wmape"],
                      help="Criterio que minimiza la búsqueda; el reporte sigue siendo WMAPE.")
    tune.add_argument("--trials", type=int, default=N_TRIALS)
    tune.add_argument("--no-log", action="store_true", help="No registra en MLflow.")

    matrix = commands.add_parser("matrix", help="Diagnóstico de la matriz de características.")
    matrix.add_argument("--horizons", type=int, nargs="+", default=list(HORIZONS))

    commands.add_parser("report", help="Tabla comparativa desde MLflow.")
    args = parser.parse_args()

    if args.command == "splits":
        frame, cuts = frame_for(args.inputs, args.horizon)
        print(splits.describe(frame, start=history_start(args.history),
                              cuts=cuts).to_string(index=False))

    elif args.command in ("baselines", "statistical", "ml", "deep", "foundation",
                         "hybrid", "ensemble"):
        sources = getattr(args, "inputs", ["panel"])
        tables = [run_histories(args.horizons, args.models, args.history,
                                test=args.test, log=not args.no_log, inputs=source)
                  for source in sources]
        table = pd.concat(tables, ignore_index=True)

        print(table.to_string(index=False))
        if len(args.history) > 1:
            print("\nEscenarios de historia enfrentados (WMAPE de validación):")
            print(compare_histories(table).round(4).to_string(index=False))
        if len(sources) > 1:
            print("\nEntradas enfrentadas (WMAPE de validación):")
            print(compare_inputs(table).round(4).to_string(index=False))

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        destino = MODELS_DIR / f"{args.command}_results.csv"
        table.to_csv(destino, index=False)
        logger.info("Resultados en %s", destino)

    elif args.command == "tune":
        from src.models import tuning   # tardío: `tuning` importa `run`

        rows = []
        for source in args.inputs:
            for history in args.history:
                for process in args.process:
                    for criterio in args.metric:
                        for horizon in args.horizons:
                            for name in args.models:
                                study = tuning.tune(name, horizon, args.trials, history=history,
                                                    inputs=source, process=process,
                                                    metric=criterio, log=not args.no_log)
                                params, columns, settings = tuning.best(study)
                                rows.append({"modelo": name, "horizonte": horizon,
                                             "historia": history, "entradas": source,
                                             "proceso": process or "(todos)",
                                             "criterio": criterio,
                                             "perdida": study.best_value,
                                             "n_variables": len(columns) if columns else 0,
                                             **settings, **params})
                                logger.info("%s: mejor pérdida=%.4f", tuning.study_name(
                                    name, horizon, history, source, process, criterio),
                                    study.best_value)

        table = pd.DataFrame(rows).sort_values(["horizonte", "perdida"]).reset_index(drop=True)
        print(table.to_string(index=False))
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        destino = MODELS_DIR / "tuning_results.csv"
        table.to_csv(destino, index=False)
        logger.info("Resultados en %s", destino)

    elif args.command == "matrix":
        features.assert_availability()
        print(f"Matriz {features.data_stamp()}: {len(features.load_matrix()[0]):,} filas, "
              f"{len(features.feature_columns()):,} variables utilizables\n")
        for horizon in args.horizons:
            frame = features.build(horizon)
            report = features.verify_horizon_shift(horizon)
            estado = "sin fuga" if report.empty else f"FALLA ({len(report)} problemas)"
            print(f"h = {horizon}: {frame[PERIOD].nunique()} semanas desde "
                  f"{frame[PERIOD].min().date()}, {len(frame.columns) - 3} variables -> {estado}")
            if not report.empty:
                print(report.to_string(index=False))
        print()
        print(features.describe(args.horizons[0]).to_string(index=False))

    elif args.command == "report":
        table = tracking.results()
        print("Sin corridas registradas." if table.empty else table.to_string(index=False))


if __name__ == "__main__":
    main()
