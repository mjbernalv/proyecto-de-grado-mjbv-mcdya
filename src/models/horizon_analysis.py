"""
Análisis profundo de LightGBM a cualquier horizonte.
"""
from __future__ import annotations

from dataclasses import dataclass
import json

import numpy as np
import pandas as pd

from src.models import business, features, metrics, ml, run, selection, splits, tracking, tuning
from src.models.config import (
    MODELS_DIR, N_SPLITS, PERIOD, PROCESS, PROCESSES, SEASON, TARGET,
)

MODEL = "lightgbm"
CRITERIA = ("wmape", "mae", "r2")

# Presupuesto: el global es el de los estudios ya corridos; por proceso, el mínimo que tuvo el
# estudio de WMAPE a `h = 1` (60 ensayos) más los 30 de cada criterio de la rejilla.
TRIALS_GLOBAL = 60
TRIALS_PROCESS = {"wmape": 60, "mae": 30, "r2": 30}

TOP_K = (10, 20, 40, 80)
VALIDATION_ROWS = 220       # 55 semanas × 4 procesos

OBJECTIVES = [
    ("l2", {}),
    ("l1", {"loss": "l1"}),
    ("poisson", {"objective": "poisson"}),
    ("tweedie (p=1.1)", {"objective": "tweedie", "tweedie_variance_power": 1.1}),
    ("tweedie (p=1.5)", {"objective": "tweedie", "tweedie_variance_power": 1.5}),
    ("tweedie (p=1.9)", {"objective": "tweedie", "tweedie_variance_power": 1.9}),
]
SETTINGS = [
    ("objetivo log1p", {"transform": "log1p"}),
    ("objetivo z", {"transform": "z"}),
    ("escalado por proceso", {"scaling": "process"}),
    ("pesos, vida media 104", {"weights": "exponencial", "half_life": 104}),
    ("pesos, vida media 208", {"weights": "exponencial", "half_life": 208}),
    ("8 componentes", {"components": 8}),
    ("16 componentes", {"components": 16}),
]
KNOBS = [
    ("referencia", {}),
    ("log1p", {"transform": "log1p"}),
    ("escalado", {"scaling": "process"}),
    ("pérdida L1", {"loss": "l1"}),
    ("poisson", {"objective": "poisson"}),
    ("pesos 208", {"weights": "exponencial", "half_life": 208}),
    ("8 componentes", {"components": 8}),
    ("16 componentes", {"components": 16}),
]


@dataclass
class Context:
    """Lo que necesita cada paso del análisis a un horizonte."""
    horizon: int
    panel: pd.DataFrame
    matrix: pd.DataFrame
    cuts: tuple
    variables: dict

    @property
    def candidates(self) -> list[str]:
        return self.variables["features"]

    def frame(self, process: str | None = None) -> pd.DataFrame:
        """La matriz completa, o restringida a un proceso."""
        if process is None:
            return self.matrix
        return self.matrix[self.matrix[PROCESS] == process].reset_index(drop=True)


def context(horizon: int) -> Context:
    panel, matrix = run.frame_for("panel", horizon)[0], features.build(horizon)
    cuts = splits.canonical_cuts()
    return Context(horizon, panel, matrix, cuts,
                   run.default_features("matriz", matrix, horizon, cuts=cuts))


def wmape(prediction: pd.DataFrame) -> float:
    return metrics.wmape(prediction[TARGET].to_numpy(float), prediction["pred"].to_numpy(float))


def validate(ctx: Context, process: str | None = None, name: str = MODEL, **settings) -> pd.DataFrame:
    """Predicciones de validación cruzada sobre la matriz, con los pliegues del banco."""
    return run.cross_validate(name, ctx.horizon, ctx.frame(process), cuts=ctx.cuts, **settings)


# Protocolo
def protocol(contexts: dict[int, Context]) -> pd.DataFrame:
    """
    Comprueba que todos los horizontes se evalúan sobre las mismas filas y que la matriz
    reexpresada no contiene ninguna columna más reciente que `t − h`. Falla si algo no cuadra.
    """
    filas, referencia = [], None
    for horizon, ctx in contexts.items():
        problemas = features.verify_horizon_shift(horizon)
        if len(problemas):
            raise AssertionError(f"h = {horizon}: reexpresión incorrecta\n{problemas}")

        pliegues = [(valid[PERIOD].min(), valid[PERIOD].max())
                    for _, valid in splits.cv_folds(ctx.matrix, N_SPLITS, cuts=ctx.cuts)]
        llaves = (splits.split(ctx.matrix, cuts=ctx.cuts)["validation"][[PERIOD, PROCESS]]
                  .sort_values([PROCESS, PERIOD]).reset_index(drop=True))
        referencia = (llaves, pliegues) if referencia is None else referencia
        if not (llaves.equals(referencia[0]) and pliegues == referencia[1]):
            raise AssertionError(f"h = {horizon}: la validación difiere del primer horizonte")

        semanas_fold = len(pd.unique(llaves[PERIOD])) / N_SPLITS
        filas.append({"h": horizon, "filas_matriz": len(ctx.matrix),
                      "candidatas": len(ctx.candidates), "filas_validacion": len(llaves),
                      "semanas_de_pliegue_con_etiquetas_tras_el_origen":
                          f"{min(horizon - 1, int(semanas_fold))} de {int(semanas_fold)}"})
    return pd.DataFrame(filas)


def starting_point(ctx: Context) -> dict:
    prediction = validate(ctx, **ctx.variables)
    return {"panel, por defecto": wmape(run.cross_validate(MODEL, ctx.horizon, ctx.panel, cuts=ctx.cuts)),
            f"matriz, {len(ctx.candidates)} variables": wmape(prediction)}


# Selección de variables
def importance_tables(ctx: Context, null_runs: int = 20, permuted: int = 30) -> dict:
    """Los cuatro criterios de la sección 3: ganancia, permutación, importancia nula y SHAP."""
    horizon, grupos = ctx.horizon, features.group_of(ctx.horizon)
    train, valid = splits.cv_folds(ctx.matrix, N_SPLITS, cuts=ctx.cuts)[0]
    model = run.build(MODEL, horizon, **ctx.variables).fit(train)

    gain = model.importance().drop(list(PROCESSES), errors="ignore").sort_values(ascending=False)
    gain_rank = pd.Series(np.arange(1, len(gain) + 1), index=gain.index)

    permutation = selection.permutation_importance(model, valid, gain.head(permuted).index.tolist())
    permutation["rango_ganancia"] = permutation["variable"].map(gain_rank)
    spearman = permutation["rango_ganancia"].corr(pd.Series(permutation.index + 1.0),
                                                  method="spearman")

    def fit_importance(frame):
        return (run.build(MODEL, horizon, **ctx.variables).fit(frame)
                .importance().drop(list(PROCESSES), errors="ignore"))

    null = selection.null_importance(fit_importance, train, ctx.candidates, runs=null_runs)
    null["grupo"] = null["variable"].map(grupos)

    names = model.column_names()
    contributions = model._models[ml.GLOBAL].predict(model._design(train), pred_contrib=True)[:, :-1]
    shap = pd.Series(np.abs(contributions).mean(axis=0), index=names).sort_values(ascending=False)

    return {"gain": gain, "permutation": permutation, "spearman": spearman, "null": null,
            "shap": shap}


def selection_curve(ctx: Context, tables: dict, top_k=TOP_K) -> pd.DataFrame:
    """WMAPE de las `k` primeras variables de cada criterio, con la configuración por defecto."""
    rankings = {
        "ganancia": tables["gain"].index.tolist(),
        "importancia nula": tables["null"]["variable"].tolist(),
        "SHAP": tables["shap"].index.tolist(),
    }
    filas = []
    for criterio, orden in rankings.items():
        orden = [variable for variable in orden if variable in ctx.candidates]
        for k in top_k:
            filas.append({"criterio": criterio, "k": k,
                          "wmape": wmape(validate(ctx, features=orden[:k]))})
    return pd.DataFrame(filas).pivot(index="k", columns="criterio", values="wmape")


def groups_with_signal(tables: dict) -> pd.Series:
    """Fracción de variables de cada grupo que supera a su propio ruido."""
    null = tables["null"]
    return (null.assign(util=null["puntaje"] > 0).groupby("grupo")["util"].mean()
            .sort_values(ascending=False))


# Estudios
def study_for(horizon: int, process: str | None = None, metric: str = "wmape"):
    trials = TRIALS_GLOBAL if process is None else TRIALS_PROCESS[metric]
    return tuning.ensure(MODEL, horizon, trials, inputs="matriz", process=process, metric=metric,
                         log_trials=False)


def config_of(study) -> dict:
    """Hiperparámetros, variables y preprocesamiento del ganador, listos para `run.build`."""
    params, chosen, settings = tuning.best(study)
    return {"features": chosen, **settings, **params}


def describe_study(study) -> dict:
    atributos = study.best_trial.user_attrs
    return {"wmape_estudio": study.best_value, "ensayos": len(study.trials),
            "n_variables": len(atributos.get("features") or []),
            "de": study.user_attrs.get("n_candidatas"),
            "max_lag": atributos.get("max_lag"),
            "grupos": ", ".join(atributos.get("grupos_activos", [])),
            **atributos.get("settings", {}), **tuning.best(study)[0]}


# Experimentos de configuración
def experiments(ctx: Context) -> pd.DataFrame:
    """Pérdidas, escala, pesos, compresión y alcance, sobre la matriz sin ajustar."""
    filas = [{"bloque": "objetivo", "configuracion": nombre,
              "wmape": wmape(validate(ctx, **ctx.variables, **extra))}
             for nombre, extra in OBJECTIVES]
    filas += [{"bloque": "preprocesamiento", "configuracion": nombre,
               "wmape": wmape(validate(ctx, **ctx.variables, **extra))}
              for nombre, extra in SETTINGS]
    filas.append({"bloque": "alcance", "configuracion": "por proceso",
                  "wmape": wmape(validate(ctx, name=f"{MODEL}_process", **ctx.variables))})
    tabla = pd.DataFrame(filas)
    tabla["cambio_%"] = (tabla["wmape"] / tabla["wmape"].iloc[0] - 1) * 100
    return tabla


def calibrate_bias(prediction: pd.DataFrame, horizon: int) -> tuple[pd.DataFrame, dict]:
    """
    Factor multiplicativo por pliegue, con lo que ya era observable en su origen.

    A diferencia de la sección 5.3, no basta con "los pliegues anteriores": la primera semana de
    un pliegue se pronostica desde `t − h`, así que las últimas `h − 1` semanas del pliegue
    previo todavía no se conocen. Solo entran las filas con `Period <= inicio − h`.
    """
    corregido, factores = prediction.copy(), {}
    for pliegue, bloque in prediction.groupby("fold"):
        limite = bloque[PERIOD].min() - pd.Timedelta(weeks=horizon)
        previas = prediction[prediction[PERIOD] <= limite]
        factor = previas[TARGET].sum() / previas["pred"].sum() if len(previas) else 1.0
        factores[int(pliegue)] = float(factor)
        corregido.loc[corregido["fold"] == pliegue, "pred"] *= factor
    return corregido, factores


# Rivales: las predicciones que el banco ya guardó
def rivals(ctx: Context) -> dict[str, dict]:
    """
    El mejor modelo de cada familia del banco a este horizonte, más el naive estacional.

    Se leen de `models/predictions/`, sin reentrenar: son exactamente las del banco. LightGBM se
    excluye de su propia familia para que el rival de `ml` sea un rival de verdad.
    """
    llaves = (splits.split(ctx.matrix, cuts=ctx.cuts)["validation"][[PERIOD, PROCESS]]
              .sort_values([PROCESS, PERIOD]).reset_index(drop=True))

    filas = []
    for archivo in sorted(tracking.PREDICTIONS_DIR.glob(f"*/*/h{ctx.horizon}_*.csv")):
        familia, modelo = archivo.parts[-3], archivo.parts[-2]
        tabla = pd.read_csv(archivo, parse_dates=[PERIOD]).sort_values([PROCESS, PERIOD])
        tabla = tabla.reset_index(drop=True)
        if len(tabla) != VALIDATION_ROWS or modelo.startswith(MODEL):
            continue
        if not tabla[[PERIOD, PROCESS]].equals(llaves):
            continue
        _, historia, entradas = archivo.stem.split("_", 2)
        filas.append({"familia": familia, "modelo": modelo, "historia": historia,
                      "entradas": entradas, "wmape": wmape(tabla), "pred": tabla})

    tabla = pd.DataFrame(filas).sort_values("wmape")
    elegidos = pd.concat([tabla.drop_duplicates("familia"),
                          tabla[(tabla["modelo"] == "seasonal_naive")
                                & (tabla["historia"] == "completa")].head(1)])
    return {fila["modelo"]: fila.to_dict() for _, fila in elegidos.drop_duplicates("modelo").iterrows()}


def versus(base: pd.DataFrame, rival: pd.DataFrame, horizon: int) -> dict:
    """Diebold-Mariano semanal (el de referencia aquí) y por filas (el del artículo)."""
    semanal = metrics.diebold_mariano_weekly(base, rival, horizon)
    a = base.sort_values([PROCESS, PERIOD]).reset_index(drop=True)
    b = rival.sort_values([PROCESS, PERIOD]).reset_index(drop=True)
    filas = metrics.diebold_mariano(a[TARGET], a["pred"], b["pred"], power=1)
    return {"p_semanal": semanal["p_valor"], "p_filas": filas["p_valor"],
            "gana": "lightgbm" if semanal["mejor"] == "a" else "rival"}


def rival_table(ctx: Context, base: pd.DataFrame, bench: dict) -> pd.DataFrame:
    escala = metrics.seasonal_naive_scale(splits.split(ctx.panel, cuts=ctx.cuts)["train"], SEASON)

    def fila(modelo, familia, entradas, prediccion):
        y, yhat = prediccion[TARGET].to_numpy(float), prediccion["pred"].to_numpy(float)
        return {"modelo": modelo, "familia": familia, "entradas": entradas,
                "wmape": metrics.wmape(y, yhat), "mase": metrics.mase(y, yhat, escala),
                "sesgo": metrics.bias(y, yhat)}

    filas = [fila("lightgbm ajustado", "ml", "matriz", base)]
    for modelo, r in bench.items():
        filas.append({**fila(modelo, r["familia"], r["entradas"], r["pred"]),
                      **versus(base, r["pred"], ctx.horizon)})
    return pd.DataFrame(filas).sort_values("wmape").reset_index(drop=True)


# Por proceso
def process_baseline(ctx: Context, global_prediction: pd.DataFrame) -> pd.DataFrame:
    """Modelo global evaluado en cada serie frente a un modelo entrenado solo con ella."""
    por_proceso = (metrics.evaluate_by_process(global_prediction, global_prediction["pred"])
                   .set_index("ambito"))
    tabla = pd.DataFrame([
        {"proceso": p, "wmape_global": por_proceso.loc[p, "wmape"],
         "wmape_individual": wmape(validate(ctx, p, **ctx.variables))}
        for p in PROCESSES
    ])
    tabla["cambio_%"] = 100 * (tabla["wmape_individual"] / tabla["wmape_global"] - 1)
    return tabla


def process_nulls(ctx: Context, runs: int = 20) -> dict:
    """Importancia nula dentro de cada serie, y cuánto se solapan las variables útiles."""
    def of(process):
        def fit_importance(frame):
            return (run.build(MODEL, ctx.horizon, **ctx.variables).fit(frame)
                    .importance().drop(list(PROCESSES), errors="ignore"))
        train = splits.split(ctx.frame(process), cuts=ctx.cuts)["train"]
        return selection.null_importance(fit_importance, train, ctx.candidates, runs=runs)

    nulas = {p: of(p) for p in PROCESSES}
    utiles = {p: set(t.loc[t["puntaje"] > 0, "variable"]) for p, t in nulas.items()}
    solape = pd.DataFrame([[len(utiles[a] & utiles[b]) for b in PROCESSES] for a in PROCESSES],
                          index=PROCESSES, columns=PROCESSES)
    return {"tablas": nulas, "solape": solape, "en_los_cuatro": len(set.intersection(*utiles.values()))}


def process_grid(ctx: Context) -> tuple[dict, pd.DataFrame]:
    """La rejilla de la sección 9.4: procesos × criterios. Todo se reporta en WMAPE apilado."""
    estudios = {(p, c): study_for(ctx.horizon, p, c) for p in PROCESSES for c in CRITERIA}
    tabla = pd.DataFrame([
        {"proceso": p, "criterio": c, "perdida_buscada": est.best_value, "ensayos": len(est.trials),
         "wmape": wmape(validate(ctx, p, **config_of(est))),
         "n_variables": len(config_of(est)["features"] or []),
         "max_lag": est.best_trial.user_attrs.get("max_lag")}
        for (p, c), est in estudios.items()
    ])
    return estudios, tabla


def process_knobs(ctx: Context) -> pd.DataFrame:
    """Cambio porcentual de cada ajuste frente a la referencia, dentro de cada serie."""
    tabla = pd.DataFrame([
        {"configuracion": nombre, "proceso": p,
         "wmape": wmape(validate(ctx, p, **ctx.variables, **extra))}
        for nombre, extra in KNOBS for p in PROCESSES
    ]).pivot(index="configuracion", columns="proceso", values="wmape")
    return ((tabla / tabla.loc["referencia"] - 1) * 100).drop(index="referencia")


def winners(estudios: dict, tabla: pd.DataFrame) -> dict:
    """En cada proceso, el estudio con mejor WMAPE, sea cual sea el criterio con que buscó."""
    ganadores = {}
    for proceso in PROCESSES:
        fila = tabla[tabla["proceso"] == proceso].sort_values("wmape").iloc[0]
        est = estudios[(proceso, fila["criterio"])]
        hiper, variables, pre = tuning.best(est)
        ganadores[proceso] = {
            "criterio": fila["criterio"], "wmape": float(fila["wmape"]), "variables": variables,
            "preprocesamiento": pre, "hiperparametros": hiper,
            "grupos": est.best_trial.user_attrs.get("grupos_activos"),
            "max_lag": est.best_trial.user_attrs.get("max_lag"),
        }
    return ganadores


def load_winners(path) -> dict:
    """Ganadores congelados en `models/lightgbm_por_proceso*.json`, con sus enteros restaurados."""
    enteros = {"n_estimators", "num_leaves", "min_child_samples"}
    ganadores = json.loads(path.read_text())["procesos"]
    for g in ganadores.values():
        g["hiperparametros"] = {k: int(v) if k in enteros else v
                                for k, v in g["hiperparametros"].items()}
    return ganadores


def winner_config(ganador: dict) -> dict:
    return {"features": ganador["variables"], **ganador["preprocesamiento"],
            **ganador["hiperparametros"]}


def composite(ctx: Context, ganadores: dict) -> pd.DataFrame:
    return pd.concat([validate(ctx, p, **winner_config(g)) for p, g in ganadores.items()],
                     ignore_index=True)


def strategy_table(strategies: dict[str, pd.DataFrame]) -> pd.DataFrame:
    columnas = ["wmape", "mae", "rmse", "bias", "r2"]
    return pd.DataFrame({nombre: metrics.evaluate(p[TARGET].to_numpy(float), p["pred"].to_numpy(float))
                         for nombre, p in strategies.items()}).T[columnas]


def save_config(ctx: Context, estudio, ganadores: dict, composite_prediction: pd.DataFrame) -> list:
    """
    Guarda el global y el compuesto del horizonte, en archivos propios.

    Nunca se escribe sobre `lightgbm_configuracion.json` ni `lightgbm_por_proceso.json`: son los
    de `h = 1` y de ellos se reconstruyen las cifras del artículo.
    """
    if ctx.horizon == 1:
        raise ValueError("Las configuraciones de h = 1 están congeladas.")

    params, variables, ajustes = tuning.best(estudio)
    destino_global = MODELS_DIR / f"lightgbm_configuracion_h{ctx.horizon}.json"
    destino_global.write_text(json.dumps(
        {"modelo": MODEL, "entradas": "matriz", "horizonte": ctx.horizon, "variables": variables,
         "preprocesamiento": ajustes, "hiperparametros": params,
         "wmape_validacion": estudio.best_value}, indent=2, ensure_ascii=False))

    destino_proceso = MODELS_DIR / f"lightgbm_por_proceso_h{ctx.horizon}.json"
    destino_proceso.write_text(json.dumps(
        {"estrategia": "compuesto por proceso", "horizonte": ctx.horizon, "entradas": "matriz",
         "wmape_validacion": wmape(composite_prediction), "procesos": ganadores},
        indent=2, ensure_ascii=False))
    return [destino_global, destino_proceso]


# Sensibilidad: las etiquetas posteriores al origen
def exact_origin(ctx: Context, name: str = MODEL, frame: pd.DataFrame | None = None,
                 **settings) -> pd.DataFrame:
    """
    Reajusta para cada semana de validación con lo que existía en su origen: `Period <= t − h`.

    Los pliegues del banco entrenan hasta la víspera del pliegue, y eso cuesta en las dos
    direcciones. A `h > 1`, las primeras `h − 1` semanas de cada pliegue se pronostican con un
    modelo que vio etiquetas posteriores a su origen (optimista); las últimas, con uno que pudo
    reajustarse y no lo hizo (pesimista). Aquí no hay ninguna de las dos cosas: cada pronóstico
    usa exactamente lo que habría estado disponible.
    """
    frame = ctx.matrix if frame is None else frame
    valid = splits.split(frame, cuts=ctx.cuts)["validation"]

    bloques = []
    for semana, filas in valid.groupby(PERIOD):
        train = frame[frame[PERIOD] <= semana - pd.Timedelta(weeks=ctx.horizon)]
        filas = filas.reset_index(drop=True)
        modelo = run.build(name, ctx.horizon, **settings).fit(train.reset_index(drop=True))
        bloques.append(filas[[PERIOD, PROCESS, TARGET]].assign(pred=modelo.predict(filas)))
    return pd.concat(bloques, ignore_index=True)


def exact_origin_table(ctx: Context, global_config: dict, ganadores: dict,
                       bench: dict, cv: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    """
    Cifra del banco frente a origen exacto: LightGBM por defecto, ajustado, compuesto y el
    mejor rival tabular. Los rivales deben medirse igual, o la comparación no dice nada.
    """
    compuesto = pd.concat(
        [exact_origin(ctx, frame=ctx.frame(p), **winner_config(g)) for p, g in ganadores.items()],
        ignore_index=True)
    exactos = {
        "lightgbm por defecto": exact_origin(ctx, **ctx.variables),
        "lightgbm ajustado": exact_origin(ctx, **global_config),
        "compuesto por proceso": compuesto,
    }

    rival = next((r for r in bench.values()
                  if r["familia"] == "ml" and r["historia"] == "completa"), None)
    if rival is not None:
        marco, ajustes = ((ctx.matrix, ctx.variables) if rival["entradas"] == "matriz"
                          else (ctx.panel, {}))
        nombre = f"rival: {rival['modelo']} ({rival['entradas']})"
        exactos[nombre] = exact_origin(ctx, rival["modelo"], marco, **ajustes)
        cv = {**cv, nombre: rival["pred"]}

    tabla = pd.DataFrame([{"modelo": nombre, "banco": wmape(cv[nombre]),
                           "origen_exacto": wmape(p)} for nombre, p in exactos.items()])
    tabla["cambio_%"] = 100 * (tabla["origen_exacto"] / tabla["banco"] - 1)
    return tabla, exactos


# Negocio
def revenue_grid() -> pd.DataFrame:
    """
    Panel de ingresos sobre la malla semanal completa.

    `business.trailing_price` desplaza filas suponiendo que no faltan semanas, pero
    `load_revenue_panel` lee el CSV tal cual y a cada proceso le faltan unas pocas.
    """
    panel = business.load_revenue_panel()
    semanas = pd.date_range(panel[PERIOD].min(), panel[PERIOD].max(), freq="7D")
    malla = pd.MultiIndex.from_product([semanas, PROCESSES], names=[PERIOD, PROCESS])
    return (panel.set_index([PERIOD, PROCESS]).reindex(malla).fillna({TARGET: 0, "revenue": 0})
            .reset_index().sort_values([PROCESS, PERIOD]).reset_index(drop=True))


def business_view(strategies: dict[str, pd.DataFrame], horizon: int,
                  panel: pd.DataFrame, budget: pd.DataFrame) -> pd.DataFrame:
    """Métricas mensuales en pesos con precio móvil a `t − h`, frente al presupuesto."""
    precio = business.trailing_price(panel, horizon)
    filas = []
    for nombre, prediccion in strategies.items():
        mensual = business.monthly_execution(prediccion, precio, budget)
        resumen = business.versus_budget(mensual)[1]
        negocio = business.business_metrics(mensual, incluir_presupuesto=True)
        if not filas:
            filas.append({"serie": "presupuesto", "h": horizon, **negocio.loc["presupuesto"].to_dict()})
        filas.append({"serie": nombre, "h": horizon, **negocio.loc["pronóstico × precio"].to_dict(),
                      **resumen.loc["pronóstico × precio",
                                    ["mejora_vs_presupuesto", "p_diebold_mariano"]].to_dict()})
    return pd.DataFrame(filas)
