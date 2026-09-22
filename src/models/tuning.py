"""
Ajuste de hiperparámetros y de variables con Optuna.
"""
from __future__ import annotations

from src.models.config import (
    COMPONENT_CHOICES, FEATURES, HALF_LIFE_CHOICES, HISTORY_STARTS, LOSSES, MAX_LAG_CHOICES,
    N_SPLITS, N_TRIALS, PROCESS, PROCESSES, SCALINGS, SEED, TARGET, TOP_K_CHOICES, TRANSFORMS,
    WEIGHTS,
)
from src.models import data, deep, metrics, ml, run, selection, splits, tracking
from src.config.logger import logger
from src.config import env
from pathlib import Path
import pandas as pd
import numpy as np
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

FAILED = 1e6

def _network(trial) -> dict:
    """Lo común a todas las redes: ventana deslizante y tasa de aprendizaje."""
    return {
        "input_size": trial.suggest_categorical("input_size", [13, 26, 52]),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
    }


def _recurrent(trial) -> dict:
    """Unidades, capas y dropout de LSTM y GRU."""
    return {
        "encoder_hidden_size": trial.suggest_categorical("encoder_hidden_size", [32, 64, 128, 256]),
        "encoder_n_layers": trial.suggest_int("encoder_n_layers", 1, 2),
        "encoder_dropout": trial.suggest_float("encoder_dropout", 0.0, 0.4),
        **_network(trial),
    }


SPACES = {
    "ridge": lambda trial: {
        "alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True),
    },
    "lasso": lambda trial: {
        "alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True),
    },
    "random_forest": lambda trial: {
        "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
        "max_depth": trial.suggest_int("max_depth", 3, 16),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        "max_features": trial.suggest_float("max_features", 0.4, 1.0),
    },
    "xgboost": lambda trial: {
        "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
    },
    "lightgbm": lambda trial: {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1200, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 4, 128, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 80),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True),
    },

    # Prophet
    "prophet": lambda trial: {
        "changepoint_prior_scale": trial.suggest_float("changepoint_prior_scale", 1e-3, 0.5, log=True),
        "seasonality_prior_scale": trial.suggest_float("seasonality_prior_scale", 1e-2, 10.0, log=True),
    },

    # Redes: unidades, tamaño de ventana y tasa de aprendizaje.
    "mlp": lambda trial: {
        "hidden_size": trial.suggest_categorical("hidden_size", [64, 128, 256]),
        "num_layers": trial.suggest_int("num_layers", 1, 3),
        **_network(trial),
    },
    "lstm": lambda trial: _recurrent(trial),
    "gru": lambda trial: _recurrent(trial),
    "nbeats": lambda trial: _network(trial),
    "nhits": lambda trial: _network(trial),
    "tft": lambda trial: {
        "hidden_size": trial.suggest_categorical("hidden_size", [32, 64, 128]),
        "n_head": trial.suggest_categorical("n_head", [2, 4]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.4),
        **_network(trial),
    },
    "transformer": lambda trial: {
        "hidden_size": trial.suggest_categorical("hidden_size", [32, 64, 128]),
        "n_head": trial.suggest_categorical("n_head", [2, 4]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.4),
        **_network(trial),
    },
    "patchtst": lambda trial: {
        "patch_len": trial.suggest_categorical("patch_len", [4, 8, 13, 26]),
        "stride": trial.suggest_categorical("stride", [2, 4, 8, 13]),
        "encoder_layers": trial.suggest_int("encoder_layers", 1, 4),
        "n_heads": trial.suggest_categorical("n_heads", [2, 4, 8]),
        "hidden_size": trial.suggest_categorical("hidden_size", [64, 128, 256]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.4),
        **_network(trial),
    },
    "hibrido_sarima_lstm": lambda trial: _recurrent(trial),
    "hibrido_sarima_gru": lambda trial: _recurrent(trial),
    "hibrido_sarimax_lstm": lambda trial: _recurrent(trial),
    "hibrido_ses_lstm": lambda trial: _recurrent(trial),
}

# Los árboles son los únicos que exponen una importancia de ganancia utilizable como ranking.
TREES = ("random_forest", "xgboost", "lightgbm")

# Modelos a los que se les busca la pérdida.
TUNE_LOSS = ("ridge", "xgboost", "lightgbm")


def _ensure_storage() -> None:
    """
    Crea el directorio del almacenamiento de Optuna si aún no existe.
    """
    if env.OPTUNA_STORAGE.startswith("sqlite:///"):
        Path(env.OPTUNA_STORAGE.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)


def base_name(name: str) -> str:
    """
    Nombre del modelo sin el sufijo de variante: `lightgbm_process` -> `lightgbm`.

    Los híbridos conservan su nombre completo: su espacio de búsqueda es el del componente no
    lineal, y cuál es depende de la combinación.
    """
    for suffix in ("_process", "_recursive"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


# Selección de variables
def _panel_features(trial) -> tuple[list[str], dict]:
    """
    Panel: un interruptor por columna. Con cinco columnas el espacio es explorable tal cual.
    """
    chosen = [column for column in FEATURES
              if trial.suggest_categorical(f"use_{column}", [True, False])]
    chosen = chosen or [FEATURES[0]]
    return chosen, {"n_variables": len(chosen)}


def _matrix_features(trial, candidates: list[str], is_tree: bool,
                     horizon: int = 1) -> tuple[list[str], dict]:
    """
    Matriz: interruptores por grupo, rezago máximo y, en árboles, recorte por importancia.
    """
    groups = selection.group_space(candidates, horizon)
    active = {group for group in groups
              if trial.suggest_categorical(f"grupo_{group}", [True, False])}
    max_lag = trial.suggest_categorical("max_lag", list(MAX_LAG_CHOICES))
    top_k = trial.suggest_categorical("top_k", list(TOP_K_CHOICES)) if is_tree else None

    chosen = selection.resolve(active, max_lag, candidates, horizon)
    record = {"grupos_activos": sorted(active | {"rezago"}), "max_lag": max_lag,
              "top_k": top_k, "n_variables": len(chosen)}
    return chosen, record


def _preprocess_space(trial, name: str, inputs: str) -> dict:
    """
    Knobs de preprocesamiento que propone un trial, según lo que el modelo y las entradas admiten. 
    """
    settings = {
        "transform": trial.suggest_categorical("transform", list(TRANSFORMS)),
        "scaling": trial.suggest_categorical("scaling", list(SCALINGS)),
        "weights": trial.suggest_categorical("weights", list(WEIGHTS)),
    }
    if settings["weights"] == "exponencial":
        settings["half_life"] = trial.suggest_categorical("half_life", list(HALF_LIFE_CHOICES))
    if base_name(name) in TUNE_LOSS:
        settings["loss"] = trial.suggest_categorical("loss", list(LOSSES))
    if inputs == "matriz":
        settings["components"] = trial.suggest_categorical("components", list(COMPONENT_CHOICES))
    return settings


def _restrict_by_importance(name: str, horizon: int, train: pd.DataFrame, columns: list[str],
                            params: dict, settings: dict, k: int) -> list[str]:
    """
    Capa 3: las `k` columnas de mayor importancia según un ajuste sobre `train`.

    El ranking se calcula **sin comprimir** aunque el trial haya pedido componentes: con
    `components > 0` el bloque de drivers se sustituye por `driver_pc_1..N`, que son columnas
    derivadas dentro de `_design` y no existen en el marco. Las dos capas se componen en orden
    —primero se eligen columnas reales, después se comprime lo que quede— en vez de competir por
    el mismo vocabulario.
    """
    if k >= len(columns):
        return columns

    sin_comprimir = {**settings, "components": 0}
    model = run.build(name, horizon, features=columns, **sin_comprimir, **params).fit(train)
    importance = model.importance().drop(list(PROCESSES), errors="ignore")

    # Red de seguridad: solo sobreviven nombres que de verdad están en el marco.
    disponibles = set(columns)
    elegidas = [c for c in selection.top_k_by_importance(importance, k) if c in disponibles]
    return elegidas or columns


# Puntuación
def score(name: str, horizon: int, params: dict, features: list[str] | None = None,
          frame: pd.DataFrame | None = None, n_splits: int = N_SPLITS, *,
          start: str | None = None, cuts: tuple | None = None,
          settings: dict | None = None, folds: list | None = None, trial=None,
          metric: str = "wmape") -> float:
    """
    Pérdida media de los pliegues de validación para una configuración concreta.

    `metric` elige el criterio de búsqueda entre los de `metrics.SELECTION_LOSSES`, siempre
    expresado como pérdida a minimizar. Con `r2` se minimiza `1 − R²`, que penaliza los errores
    grandes mucho más que WMAPE; `mae` ordena casi igual que `wmape` y difiere solo por cómo se
    promedian los pliegues.
    """
    if metric not in metrics.SELECTION_LOSSES:
        raise KeyError(f"Criterio '{metric}' desconocido. "
                       f"Disponibles: {list(metrics.SELECTION_LOSSES)}.")
    perdida = metrics.SELECTION_LOSSES[metric]
    frame = data.build(horizon) if frame is None else frame
    folds = splits.cv_folds(frame, n_splits, start=start, cuts=cuts) if folds is None else folds

    extra = {}
    if base_name(name) in ml.BUILDERS:
        extra = dict(settings or {})
        if features:
            extra["features"] = features
    elif base_name(name) in deep.BUILDERS and features:
        # Las redes reciben la misma lista plana; el reparto entre exógenas futuras e
        # históricas lo decide el diccionario dentro de `deep.exogenous_split`.
        extra = {"features": features}

    errors = []
    for index, (train, valid) in enumerate(folds, start=1):
        model = run.build(name, horizon, start, **extra, **params).fit(train)
        errors.append(perdida(valid[TARGET].to_numpy(dtype=float), model.predict(valid)))

        if trial is not None:
            trial.report(float(np.mean(errors)), step=index)
            if trial.should_prune():
                raise optuna.TrialPruned()

    return float(np.mean(errors))


# Estudio
def study_name(name: str, horizon: int, history: str, inputs: str,
               process: str | None = None, metric: str = "wmape") -> str:
    """
    Identificador del estudio, que también es su llave en el almacenamiento de Optuna.

    El criterio de búsqueda entra en el nombre: estudios que optimizan cosas distintas no son el
    mismo estudio y no deben compartir historia. `wmape` no lo añade, para no invalidar los
    estudios ya guardados.
    """
    suffix = "" if process is None else "-" + process.split(". ")[-1].lower()
    suffix += "" if metric == "wmape" else f"-{metric}"
    return f"{name}-h{horizon}-{history}-{inputs}{suffix}"


def tune(name: str, horizon: int = 1, n_trials: int = N_TRIALS,
         frame: pd.DataFrame | None = None, n_splits: int = N_SPLITS, *,
         history: str = "completa", inputs: str = "panel", process: str | None = None,
         metric: str = "wmape", log: bool = True, log_trials: bool = True,
         persist: bool = True):
    """
    Busca hiperparámetros, variables, preprocesamiento y escala. Devuelve el estudio.
    """
    if base_name(name) not in SPACES:
        raise KeyError(f"No hay espacio de búsqueda para '{name}'. Definidos: {list(SPACES)}.")
    if inputs == "matriz" and name.endswith("_recursive"):
        raise ValueError(
            f"'{name}' es recursivo y reconstruye sus entradas a mano, así que no puede "
            "consumir la matriz. Use el panel, o la variante directa del mismo modelo."
        )

    start = HISTORY_STARTS[history] if history in HISTORY_STARTS else None
    if history not in HISTORY_STARTS:
        raise KeyError(f"Escenario '{history}' desconocido. Disponibles: {list(HISTORY_STARTS)}.")

    default_frame, cuts = run.frame_for(inputs, horizon)
    frame = default_frame if frame is None else frame

    if process is not None:
        if process not in PROCESSES:
            raise KeyError(f"Proceso '{process}' desconocido. Disponibles: {list(PROCESSES)}.")
        frame = frame[frame[PROCESS] == process].reset_index(drop=True)

    # Los pliegues son los mismos en todos los trials: se calculan una vez.
    folds = splits.cv_folds(frame, n_splits, start=start, cuts=cuts)

    tabular = base_name(name) in ml.BUILDERS
    network = base_name(name) in deep.BUILDERS
    is_tree = base_name(name) in TREES

    if network and inputs == "matriz" and base_name(name) not in deep.SUPPORTS_EXOG:
        raise ValueError(
            f"'{name}' no admite variables exógenas, así que no hay nada que seleccionar sobre "
            "la matriz. Use `inputs='panel'`."
        )

    # Capa 1 de la selección: prefiltro determinista sobre el entrenamiento del escenario.
    candidates, dropped = [], pd.DataFrame()
    if (tabular or network) and inputs == "matriz":
        train_block = splits.split(frame, start=start, cuts=cuts)["train"]
        candidates, dropped = selection.correlation_filter(
            train_block, selection.candidates(frame, horizon), horizon=horizon)
        logger.info("%s: %d variables candidatas tras el prefiltro (%d descartadas)",
                    study_name(name, horizon, history, inputs), len(candidates), len(dropped))

    def objective(trial):
        params = SPACES[base_name(name)](trial)
        chosen, record, settings = None, {}, {}

        if tabular:
            # El preprocesamiento es de `_Tabular`: las redes traen el suyo (`scaler_type`).
            settings = _preprocess_space(trial, name, inputs)

        if tabular or network:
            if inputs == "matriz":
                chosen, record = _matrix_features(trial, candidates, is_tree, horizon)
                if is_tree and record["top_k"]:
                    chosen = _restrict_by_importance(name, horizon, folds[0][0], chosen,
                                                     params, settings, record["top_k"])
                    record["n_variables"] = len(chosen)
            elif tabular:
                chosen, record = _panel_features(trial)

            trial.set_user_attr("features", chosen)
            for key, value in record.items():
                trial.set_user_attr(key, value)
        trial.set_user_attr("settings", settings)

        try:
            return score(name, horizon, params, chosen, frame, n_splits,
                         start=start, cuts=cuts, settings=settings, folds=folds, trial=trial,
                         metric=metric)
        except optuna.TrialPruned:
            raise
        except Exception as error:      # un trial que revienta no debe tumbar el estudio
            logger.error("trial %s de %s falló: %s", trial.number, name, error)
            return FAILED

    identifier = study_name(name, horizon, history, inputs, process, metric)
    if persist:
        _ensure_storage()

    study = optuna.create_study(
        study_name=identifier,
        storage=env.OPTUNA_STORAGE if persist else None,
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=2),
    )
    study.set_user_attr("modelo", name)
    study.set_user_attr("horizonte", horizon)
    study.set_user_attr("historia", history)
    study.set_user_attr("entradas", inputs)
    study.set_user_attr("proceso", process or "(todos)")
    study.set_user_attr("criterio", metric)
    study.set_user_attr("n_candidatas", len(candidates))

    study.optimize(objective, n_trials=n_trials)

    if log:
        _log_study(study, name, horizon, history, inputs, log_trials, process, metric)
    return study


def _log_study(study, name: str, horizon: int, history: str, inputs: str,
               log_trials: bool, process: str | None = None, metric: str = "wmape") -> None:
    """
    Corrida padre con la mejor configuración y una hija por trial.
    """
    tracking.setup()
    params, chosen, settings = best(study)

    tags = {"modelo": name, "horizonte": horizon, "familia": run.family(name),
            "historia": history, "entradas": inputs, "tipo": "tuning",
            "proceso": process or "(todos)", "criterio": metric}
    parent = {"n_trials": len(study.trials),
              "n_variables": len(chosen) if chosen else 0,
              "grupos_activos": study.best_trial.user_attrs.get("grupos_activos", "-"),
              "max_lag": study.best_trial.user_attrs.get("max_lag", "-"),
              "top_k": study.best_trial.user_attrs.get("top_k", "-"),
              **{f"pre_{key}": value for key, value in settings.items()},
              **{f"best_{key}": value for key, value in params.items()}}

    with tracking.run(f"tune-{study_name(name, horizon, history, inputs, process, metric)}",
                      tags=tags, params=parent):
        tracking.log_metrics({"wmape": study.best_value}, prefix="cv_")
        if log_trials:
            for trial in study.trials:
                if trial.value is None:
                    continue
                with tracking.run(f"trial-{trial.number}", nested=True, tags=tags):
                    tracking.log_metrics({"wmape": trial.value}, prefix="cv_")


def clean_study(name: str, storage: str | None = None):
    """
    Reconstruye un estudio conservando solo los ensayos que no fallaron.

    Un ensayo que revienta se registra con `FAILED = 1e6` para no envenenar al muestreador con
    un infinito. Pero si los fallos se concentran en una región del espacio —por ejemplo, todos
    los que activaban una opción que estaba rota— el TPE aprende justo la lección contraria: que
    esa región es catastrófica. Tras arreglar la causa hay que quitar esas observaciones, o la
    búsqueda seguirá evitando lo que ya funciona.

    Conserva los ensayos buenos con su historia, así que no se pierde el presupuesto ya gastado.
    """
    storage = storage or env.OPTUNA_STORAGE

    antiguo = optuna.load_study(study_name=name, storage=storage)
    buenos = [trial for trial in antiguo.trials
              if trial.value is not None and trial.value < FAILED]
    atributos = dict(antiguo.user_attrs)
    descartados = len(antiguo.trials) - len(buenos)

    optuna.delete_study(study_name=name, storage=storage)
    nuevo = optuna.create_study(
        study_name=name, storage=storage, direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=2),
    )
    nuevo.add_trials(buenos)
    for clave, valor in atributos.items():
        nuevo.set_user_attr(clave, valor)

    logger.info("%s: %d ensayos conservados, %d descartados", name, len(buenos), descartados)
    return nuevo


def clean_all_studies(storage: str | None = None) -> pd.DataFrame:
    """
    Limpia todos los estudios del almacenamiento y resume qué se descartó en cada uno.
    """
    storage = storage or env.OPTUNA_STORAGE

    filas = []
    for resumen in optuna.get_all_study_summaries(storage):
        antes = len(optuna.load_study(study_name=resumen.study_name, storage=storage).trials)
        estudio = clean_study(resumen.study_name, storage)
        filas.append({"estudio": resumen.study_name, "antes": antes,
                      "conservados": len(estudio.trials), "descartados": antes - len(estudio.trials),
                      "mejor": estudio.best_value if estudio.trials else float("nan")})
    return pd.DataFrame(filas)


def best(study) -> tuple[dict, list[str] | None, dict]:
    """
    Mejor ensayo separado en hiperparámetros, variables y preprocesamiento.
    """
    reserved = {"transform", "scaling", "loss", "weights", "half_life", "components",
                "max_lag", "top_k"}
    params = {key: value for key, value in study.best_params.items()
              if key not in reserved and not key.startswith(("use_", "grupo_"))}

    attrs = study.best_trial.user_attrs
    return params, attrs.get("features"), attrs.get("settings", {})


def results(study) -> pd.DataFrame:
    """
    Los ensayos del estudio ordenados por WMAPE, para ver la búsqueda de un vistazo.
    """
    rows = [{"trial": trial.number, "wmape": trial.value,
             "n_variables": trial.user_attrs.get("n_variables"),
             **trial.params}
            for trial in study.trials if trial.value is not None]
    return pd.DataFrame(rows).sort_values("wmape").reset_index(drop=True)


def selected_groups(study) -> pd.DataFrame:
    """
    Grupos de variables del ganador, con cuántas columnas aportó cada uno.
    """
    _, chosen, _ = best(study)
    if not chosen:
        return pd.DataFrame(columns=["grupo", "n_variables"])
    return selection.summarise(chosen, study.user_attrs.get("horizonte", 1))
