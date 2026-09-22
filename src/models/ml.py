"""
Modelos de aprendizaje automático sobre la matriz tabular. Incluye:
    - Ridge y Lasso: regresión regularizada, el baseline lineal interpretable.
    - RandomForest, XGBoost y LightGBM: modelos de árboles.
"""
from __future__ import annotations

from src.models.config import (
    FEATURES, LOSSES, MA_WINDOWS, PERIOD, PROCESS, PROCESSES, SCALINGS, SEED, TARGET, WEIGHTS,
)
from src.models.preprocess import DriverCompressor, ProcessScaler, decay_weights
from src.models.transform import TargetTransform
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from src.models.base import BaseForecaster
from sklearn.pipeline import make_pipeline
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from sklearn import linear_model
from functools import partial
from src.models import data
import pandas as pd
import numpy as np

GLOBAL = "__global__" 


class _Tabular(BaseForecaster):
    """
    Base de los modelos tabulares: arma la matriz de diseño, ajusta uno o cuatro
    estimadores según el alcance y resuelve el pronóstico directo o el recursivo.

    Las subclases solo implementan `_estimator`, que devuelve un estimador sin ajustar.
    """
    family = "ml"
    non_negative = True

    supports_l1: bool = True

    def __init__(self, horizon: int = 1, scope: str = "global", strategy: str = "direct",
                 features: list[str] | None = None, transform: str = "identity",
                 scaling: str = "none", loss: str = "l2", weights: str = "none",
                 half_life: int = 52, components: int = 0, **params):
        super().__init__(horizon=horizon, **params)
        if scope not in ("global", "process"):
            raise ValueError(f"Alcance '{scope}' desconocido: use 'global' o 'process'.")
        if strategy not in ("direct", "recursive"):
            raise ValueError(f"Estrategia '{strategy}' desconocida: use 'direct' o 'recursive'.")
        if scaling not in SCALINGS:
            raise ValueError(f"Escalado '{scaling}' desconocido. Disponibles: {SCALINGS}.")
        if loss not in LOSSES:
            raise ValueError(f"Pérdida '{loss}' desconocida. Disponibles: {LOSSES}.")
        if weights not in WEIGHTS:
            raise ValueError(f"Ponderación '{weights}' desconocida. Disponibles: {WEIGHTS}.")
        if loss == "l1" and not self.supports_l1:
            raise ValueError(
                f"{type(self).name}: no admite pérdida L1. Su equivalente sería una regresión "
                "cuantílica, que a esta escala no es practicable; use `loss='l2'` o cambie a "
                "`ridge`, que con L1 pasa a ser un estimador de Huber."
            )

        self.scope = scope
        self.strategy = strategy
        self.transform = transform
        self.scaling = scaling
        self.loss = loss
        self.weights = weights
        self.half_life = half_life
        self.components = components
        self.features = list(features) if features else list(FEATURES)

    def _estimator(self):
        raise NotImplementedError

    # Matriz de diseño
    def _stages(self, frame: pd.DataFrame) -> pd.DataFrame:
        """
        Las variables tras las etapas opcionales de preprocesamiento.
        """
        values = frame[self.features]
        if self._scaler is not None:
            values = self._scaler.transform(values, frame[PROCESS])
        if self._compressor is not None:
            values = self._compressor.transform(values)
        return values

    def _design(self, frame: pd.DataFrame) -> np.ndarray:
        """
        Variables numéricas y, en el alcance global, una indicadora por proceso.
        """
        matrix = self._stages(frame).to_numpy(dtype=float)
        if self.scope == "global":
            dummies = np.column_stack([(frame[PROCESS] == process).to_numpy(dtype=float)
                                       for process in PROCESSES])
            matrix = np.hstack([matrix, dummies])
        return matrix

    def column_names(self) -> list[str]:
        """
        Nombres de las columnas de la matriz de diseño, en su orden.
        """
        names = self._compressor.names if self._compressor is not None else self.features
        return list(names) + (list(PROCESSES) if self.scope == "global" else [])

    def _model_for(self, process: str):
        return self._models[process if self.scope == "process" else GLOBAL]

    # Ajuste
    def _one_step(self, train: pd.DataFrame) -> pd.DataFrame:
        """
        Marco a un paso restringido a las filas de `train`. El modo recursivo se ajusta
        sobre él: aprende a pronosticar la semana siguiente, no la semana `t + h`.
        """
        frame = data.build(1)
        keys = set(zip(train[PERIOD], train[PROCESS]))
        mask = [key in keys for key in zip(frame[PERIOD], frame[PROCESS])]
        return frame[mask].reset_index(drop=True)

    def _fit(self, train: pd.DataFrame) -> None:
        missing = [column for column in self.features if column not in train.columns]
        if missing:
            raise KeyError(
                f"{self.name}: faltan {len(missing)} de las {len(self.features)} variables "
                f"pedidas en el marco, p. ej. {missing[:3]}. Las del panel (`lag_h`, "
                "`moving_average_w`) y las de la matriz (`units_lag_k`, `units_roll_mean_k`) "
                "no son intercambiables: revise que `features` corresponda a `inputs`."
            )

        self._train = train
        table = self._one_step(train) if self.strategy == "recursive" else train

        self._transform = TargetTransform.fit(self.transform, table)
        self._scaler = (ProcessScaler.fit(table, self.features)
                        if self.scaling == "process" else None)

        self._compressor = None
        if self.components:
            scaled = (self._scaler.transform(table[self.features], table[PROCESS])
                      if self._scaler is not None else table[self.features])
            self._compressor = DriverCompressor.fit(scaled, self.features, self.components,
                                                    target=TARGET, seed=SEED)

        self._models = {}
        if self.scope == "global":
            self._models[GLOBAL] = self._fit_one(table)
        else:
            for process, group in table.groupby(PROCESS, observed=True):
                self._models[process] = self._fit_one(group)

        if self.strategy == "recursive":
            # El rezago estacional de los pasos intermedios sale de aquí: `t - 52` es
            # anterior al origen en todos los horizontes del proyecto, así que es observado.
            season = data.build(1).set_index([PROCESS, PERIOD])["lag_season"]
            self._season = season

    def _fit_one(self, table: pd.DataFrame):
        """
        Ajusta un estimador, con los pesos por antigüedad si están activados.
        """
        estimator = self._estimator()
        matrix, target = self._design(table), self._forward(table)

        if self.weights == "none":
            return estimator.fit(matrix, target)

        weights = decay_weights(table[PERIOD], self.half_life)
        if hasattr(estimator, "steps"):
            return estimator.fit(matrix, target,
                                 **{f"{estimator.steps[-1][0]}__sample_weight": weights})
        return estimator.fit(matrix, target, sample_weight=weights)

    # Escala del objetivo
    def _forward(self, frame: pd.DataFrame) -> np.ndarray:
        """
        Objetivo en la escala en que entrena el modelo.
        """
        return self._transform.forward(frame[TARGET], frame[PROCESS])

    def _inverse(self, values, processes) -> np.ndarray:
        """
        Predicciones de vuelta a unidades originales, que es donde se miden.
        """
        return self._transform.inverse(values, pd.Series(processes))

    # Predicción
    def _predict(self, future: pd.DataFrame) -> np.ndarray:
        if self.strategy == "recursive":
            return self._predict_recursive(future)
        if self.scope == "global":
            return self._inverse(self._models[GLOBAL].predict(self._design(future)),
                                 future[PROCESS])

        # Por proceso: se predice grupo a grupo y se devuelve en el orden de `future`.
        values = pd.Series(np.nan, index=future.index, dtype=float)
        for process, group in future.groupby(PROCESS, observed=True):
            values.loc[group.index] = self._inverse(
                self._model_for(process).predict(self._design(group)), group[PROCESS])
        return values.to_numpy()

    def _row(self, history: list[float], process: str, period) -> np.ndarray:
        """
        Fila de diseño para un paso del pronóstico recursivo, con las ventanas recalculadas
        sobre `history`, que mezcla observaciones y predicciones anteriores.
        """
        values = {"lag_h": history[-1], "lag_season": float(self._season[(process, period)])}
        for window in MA_WINDOWS:
            values[f"moving_average_{window}"] = float(np.mean(history[-window:]))
        return self._design(pd.DataFrame([{**values, PROCESS: process}]))

    def _predict_recursive(self, future: pd.DataFrame) -> np.ndarray:
        predictions = {}
        for process in PROCESSES:
            observed = pd.concat([
                self._train[self._train[PROCESS] == process].set_index(PERIOD)[TARGET],
                future[future[PROCESS] == process].set_index(PERIOD)[TARGET],
            ]).sort_index()
            targets = np.sort(future.loc[future[PROCESS] == process, PERIOD].unique())

            model, values = self._model_for(process), []
            for target in targets:
                origin = observed.index.get_loc(pd.Timestamp(target)) - self.horizon
                history = list(observed.iloc[:origin + 1].to_numpy(dtype=float))
                for step in range(1, self.horizon + 1):
                    period = observed.index[origin + step]
                    raw = model.predict(self._row(history, process, period))
                    history.append(float(self._inverse(raw, [process])[0]))
                values.append(history[-1])
            predictions[process] = pd.Series(values, index=pd.DatetimeIndex(targets))

        stacked = pd.concat(predictions, names=[PROCESS, PERIOD])
        keys = pd.MultiIndex.from_arrays([future[PROCESS], future[PERIOD]])
        return stacked.reindex(keys).to_numpy(dtype=float)

    # Diagnóstico
    def importance(self) -> pd.Series:
        """
        Importancia media por variable, en el orden de la matriz de diseño.
        """
        columns = self.column_names()

        scores = []
        for model in self._models.values():
            estimator = model[-1] if hasattr(model, "steps") else model
            if hasattr(estimator, "feature_importances_"):
                scores.append(pd.Series(estimator.feature_importances_, index=columns))
            elif hasattr(estimator, "coef_"):
                scores.append(pd.Series(np.abs(estimator.coef_), index=columns))
            else:
                raise AttributeError(f"{self.name}: el estimador no expone importancias.")

        return pd.concat(scores, axis=1).mean(axis=1)

    def coefficients(self) -> pd.DataFrame:
        """
        Coeficientes de los modelos lineales, una fila por variable. Solo tiene sentido en
        Ridge y Lasso; el resto no expone `coef_`.
        """
        rows = []
        for key, model in self._models.items():
            estimator = model[-1] if hasattr(model, "steps") else model
            if not hasattr(estimator, "coef_"):
                raise AttributeError(f"{self.name}: el estimador no expone coeficientes.")
            rows.append(pd.Series(estimator.coef_, index=self.column_names(), name=key))
        return pd.DataFrame(rows).T


class Ridge(_Tabular):
    """
    Regresión lineal con penalización L2. Encoge los coeficientes sin anularlos.
    """
    name = "ridge"

    def _estimator(self):
        if self.loss == "l1":
            return make_pipeline(
                StandardScaler(),
                linear_model.HuberRegressor(alpha=self.params.get("alpha", 1.0),
                                            epsilon=self.params.get("epsilon", 1.35),
                                            max_iter=1_000),
            )
        return make_pipeline(
            StandardScaler(),
            linear_model.Ridge(alpha=self.params.get("alpha", 1.0)),
        )


class Lasso(_Tabular):
    """
    Regresión lineal con penalización L1. Anula coeficientes, así que también selecciona.
    """
    name = "lasso"
    supports_l1 = False

    def _estimator(self):
        return make_pipeline(
            StandardScaler(),
            linear_model.Lasso(alpha=self.params.get("alpha", 1.0), max_iter=10_000),
        )


class RandomForest(_Tabular):
    """
    Bosque aleatorio: promedio de árboles ajustados sobre remuestreos.
    """
    name = "random_forest"

    def _estimator(self):
        return RandomForestRegressor(
            n_estimators=self.params.get("n_estimators", 400),
            max_depth=self.params.get("max_depth", None),
            min_samples_leaf=self.params.get("min_samples_leaf", 2),
            max_features=self.params.get("max_features", 1.0),
            criterion="absolute_error" if self.loss == "l1" else "squared_error",
            random_state=SEED, n_jobs=-1,
        )


class XGBoost(_Tabular):
    """
    Árboles con potenciación del gradiente (implementación XGBoost).
    """
    name = "xgboost"

    def _estimator(self):
        return XGBRegressor(
            objective="reg:absoluteerror" if self.loss == "l1" else "reg:squarederror",
            n_estimators=self.params.get("n_estimators", 400),
            learning_rate=self.params.get("learning_rate", 0.05),
            max_depth=self.params.get("max_depth", 5),
            subsample=self.params.get("subsample", 0.9),
            colsample_bytree=self.params.get("colsample_bytree", 0.9),
            reg_lambda=self.params.get("reg_lambda", 1.0),
            random_state=SEED, n_jobs=-1, tree_method="hist",
        )


class LightGBM(_Tabular):
    """
    Árboles con potenciación del gradiente (implementación LightGBM).
    """
    name = "lightgbm"

    def _estimator(self):
        objective = self.params.get("objective", "l1" if self.loss == "l1" else "l2")
        propios = ({"tweedie_variance_power": self.params.get("tweedie_variance_power", 1.5)}
                   if objective == "tweedie" else {})

        return LGBMRegressor(
            objective=objective,
            n_estimators=self.params.get("n_estimators", 400),
            learning_rate=self.params.get("learning_rate", 0.05),
            num_leaves=self.params.get("num_leaves", 31),
            min_child_samples=self.params.get("min_child_samples", 20),
            subsample=self.params.get("subsample", 0.9),
            colsample_bytree=self.params.get("colsample_bytree", 0.9),
            reg_lambda=self.params.get("reg_lambda", 0.0),
            random_state=SEED, n_jobs=-1, verbose=-1, **propios,
        )


BUILDERS = {
    "ridge": Ridge,
    "lasso": Lasso,
    "random_forest": RandomForest,
    "xgboost": XGBoost,
    "lightgbm": LightGBM,
}

# Cada modelo en sus tres variantes: global-directo, por proceso y recursivo.
ML = {}
for _name, _class in BUILDERS.items():
    ML[_name] = _class
    ML[f"{_name}_process"] = partial(_class, scope="process")
    ML[f"{_name}_recursive"] = partial(_class, strategy="recursive")


def build(name: str, horizon: int = 1, **params) -> BaseForecaster:
    """
    Instancia un modelo de aprendizaje automático por nombre.
    """
    if name not in ML:
        raise KeyError(f"Modelo '{name}' desconocido. Disponibles: {list(ML)}.")

    model = ML[name](horizon=horizon, **params)
    model.name = name
    return model


def predict(name: str, train: pd.DataFrame, future: pd.DataFrame, horizon: int = 1) -> np.ndarray:
    """
    Atajo de `build(...).fit(train).predict(future)`.
    """
    return build(name, horizon).fit(train).predict(future)
