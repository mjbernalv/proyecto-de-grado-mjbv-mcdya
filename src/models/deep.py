"""
Modelos de aprendizaje profundo, sobre `neuralforecast`. Incluye:
    - MLP: perceptrón multicapa, la línea base de esta familia.
    - LSTM y GRU: arquitecturas recurrentes.
    - NBEATS y NHITS: bloques de proyección con residuos.
    - TFT y Transformer: arquitecturas basadas en atención.
    - PatchTST: atención sobre parches de la serie, no sobre semanas sueltas.
"""
from __future__ import annotations

from src.models.config import (
    CHECK_STEPS, FREQ, INPUT_SIZE, MAX_STEPS, PATIENCE, PERIOD, PROCESS, SEED, TARGET, VAL_SIZE
)
from src.models.base import BaseForecaster
from src.config.logger import logger

import lightgbm  # noqa: F401
import xgboost   # noqa: F401

from neuralforecast import NeuralForecast
from neuralforecast.models import (
    GRU, LSTM, MLP, NBEATS, NHITS, PatchTST, TFT, VanillaTransformer
)
from src.models import features as matrix
from functools import partial
import pandas as pd
import numpy as np
import logging
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)


def to_panel(frame: pd.DataFrame, exog: list[str] | None = None) -> pd.DataFrame:
    """
    Panel en el formato de `neuralforecast`: `unique_id`, `ds`, `y` y las exógenas.
    """
    columns = [PROCESS, PERIOD, TARGET] + list(exog or [])
    return (frame[columns]
            .rename(columns={PROCESS: "unique_id", PERIOD: "ds", TARGET: "y"})
            .sort_values(["unique_id", "ds"])
            .reset_index(drop=True))


def exogenous_split(columns: list[str], architecture, horizon: int = 1) -> tuple[list, list]:
    """
    Reparte las columnas en `(futuras, históricas)` según el diccionario y la arquitectura.
    """
    if not columns:
        return [], []

    availability = matrix.availability_of(horizon)
    future = [c for c in columns if availability.get(c) in ("conocida", "plan")]
    history = [c for c in columns if availability.get(c) == "rezagada"]

    dropped = []
    if not getattr(architecture, "EXOGENOUS_FUTR", False) and future:
        dropped.append(f"{len(future)} futuras"); future = []
    if not getattr(architecture, "EXOGENOUS_HIST", False) and history:
        dropped.append(f"{len(history)} históricas"); history = []
    if dropped:
        logger.info("%s no admite exógenas %s: se descartan",
                    architecture.__name__, " ni ".join(dropped))

    return future, history


def windows(frame: pd.DataFrame, input_size: int = INPUT_SIZE,
            horizon: int = 1) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Tensores de ventana deslizante, para inspeccionar lo que consume la red.
    """
    inputs, targets, keys = [], [], []
    for process, group in frame.groupby(PROCESS, observed=True):
        group = group.sort_values(PERIOD)
        values = group[TARGET].to_numpy(dtype=float)
        periods = group[PERIOD].to_numpy()

        for start in range(len(values) - input_size - horizon + 1):
            origin = start + input_size
            inputs.append(values[start:origin])
            targets.append(values[origin:origin + horizon])
            keys.append({PROCESS: process, PERIOD: periods[origin + horizon - 1]})

    return np.array(inputs), np.array(targets), pd.DataFrame(keys)


class _Deep(BaseForecaster):
    """
    Base de las redes: arma el panel, entrena una sola red sobre los cuatro procesos y
    recorre los orígenes pidiéndole `horizon` pasos a partir de la historia disponible.
    """
    family = "deep"
    non_negative = True
    ARCHITECTURE = None
    DEFAULTS: dict = {}

    def __init__(self, horizon: int = 1, input_size: int = INPUT_SIZE,
                 max_steps: int = MAX_STEPS, val_size: int = VAL_SIZE,
                 features: list[str] | None = None, **params):
        super().__init__(horizon=horizon, **params)
        self.input_size = input_size
        self.max_steps = max_steps
        self.val_size = val_size

        self.features = list(features or [])
        self.future_exog, self.hist_exog = exogenous_split(
            self.features, self.ARCHITECTURE, horizon)

    @property
    def exog(self) -> list[str]:
        """
        Columnas que la red realmente consume, tras filtrar lo que la arquitectura no admite.
        """
        return self.future_exog + self.hist_exog

    def _arguments(self) -> dict:
        """
        Argumentos de la arquitectura: los comunes, los propios y los que llegan por `params`.
        """
        arguments = dict(
            h=self.horizon,
            input_size=self.input_size,
            max_steps=self.max_steps,
            early_stop_patience_steps=PATIENCE,
            val_check_steps=CHECK_STEPS,
            scaler_type="standard",     # cada serie se estandariza con su propia historia
            random_seed=SEED,
            enable_progress_bar=False,
            logger=False,
        )
        if self.future_exog:
            arguments["futr_exog_list"] = self.future_exog
        if self.hist_exog:
            arguments["hist_exog_list"] = self.hist_exog

        arguments.update(self.DEFAULTS)
        arguments.update(self.params)
        return arguments

    def _fit(self, train: pd.DataFrame) -> None:
        missing = [column for column in self.exog if column not in train.columns]
        if missing:
            raise KeyError(
                f"{self.name}: faltan {len(missing)} exógenas en el marco, p. ej. {missing[:3]}. "
                "Las redes con exógenas necesitan la matriz de características "
                "(`inputs='matriz'`), no el panel."
            )

        self._train = train
        self._forecaster = NeuralForecast(models=[self.ARCHITECTURE(**self._arguments())],
                                          freq=FREQ)
        # `val_size` reserva las últimas semanas del entrenamiento para el early stopping.
        self._forecaster.fit(to_panel(train, self.exog), val_size=self.val_size, verbose=False)
        self._column = type(self._forecaster.models[0]).__name__

    def _predict(self, future: pd.DataFrame) -> np.ndarray:
        history = to_panel(pd.concat([self._train, future], ignore_index=True), self.exog)
        targets = np.sort(future[PERIOD].unique())

        rows = []
        for target in targets:
            cutoff = pd.Timestamp(target) - pd.Timedelta(weeks=self.horizon)
            observed = history[history["ds"] <= cutoff]

            ahead = None
            if self.future_exog:
                ahead = history[(history["ds"] > cutoff)
                                & (history["ds"] <= cutoff + pd.Timedelta(weeks=self.horizon))]
                ahead = ahead[["unique_id", "ds"] + self.future_exog]

            forecast = self._forecaster.predict(df=observed, futr_df=ahead, verbose=False)
            last = forecast.groupby("unique_id", observed=True).tail(1)
            rows.append(last.assign(**{PERIOD: pd.Timestamp(target)}))

        stacked = (pd.concat(rows, ignore_index=True)
                   .rename(columns={"unique_id": PROCESS})
                   .set_index([PROCESS, PERIOD])[self._column])
        keys = pd.MultiIndex.from_arrays([future[PROCESS], future[PERIOD]])
        return stacked.reindex(keys).to_numpy(dtype=float)


class MLPForecaster(_Deep):
    """Perceptrón multicapa sobre la ventana aplanada: la línea base de aprendizaje profundo."""
    name = "mlp"
    ARCHITECTURE = MLP
    DEFAULTS = {"num_layers": 2, "hidden_size": 128}


class LSTMForecaster(_Deep):
    """Red recurrente con celdas LSTM y dropout entre capas."""
    name = "lstm"
    ARCHITECTURE = LSTM
    DEFAULTS = {"encoder_n_layers": 2, "encoder_hidden_size": 128, "encoder_dropout": 0.1}


class GRUForecaster(_Deep):
    """Red recurrente con celdas GRU: menos parámetros que LSTM, misma idea."""
    name = "gru"
    ARCHITECTURE = GRU
    DEFAULTS = {"encoder_n_layers": 2, "encoder_hidden_size": 128, "encoder_dropout": 0.1}


class NBEATSForecaster(_Deep):
    """Bloques de proyección con residuos, sin atención."""
    name = "nbeats"
    ARCHITECTURE = NBEATS
    DEFAULTS = {}


class NHITSForecaster(_Deep):
    """N-HiTS: N-BEATS con interpolación multi-resolución."""
    name = "nhits"
    ARCHITECTURE = NHITS
    DEFAULTS = {}


class TFTForecaster(_Deep):
    """Temporal Fusion Transformer: atención con selección de variables."""
    name = "tft"
    ARCHITECTURE = TFT
    DEFAULTS = {"hidden_size": 64, "n_head": 4, "dropout": 0.1}


class TransformerForecaster(_Deep):
    """Transformer clásico, con atención completa sobre la ventana."""
    name = "transformer"
    ARCHITECTURE = VanillaTransformer
    DEFAULTS = {"hidden_size": 64, "n_head": 4, "dropout": 0.1}


class PatchTSTForecaster(_Deep):
    """
    PatchTST: la ventana se parte en **parches** y cada parche es un token de la atención.
    """
    name = "patchtst"
    ARCHITECTURE = PatchTST
    DEFAULTS = {"patch_len": 8, "stride": 4, "encoder_layers": 3, "n_heads": 4,
                "hidden_size": 128, "dropout": 0.1, "revin": True}


BUILDERS = {
    "mlp": MLPForecaster,
    "lstm": LSTMForecaster,
    "gru": GRUForecaster,
    "nbeats": NBEATSForecaster,
    "nhits": NHITSForecaster,
    "tft": TFTForecaster,
    "transformer": TransformerForecaster,
    "patchtst": PatchTSTForecaster,
}

DEEP = dict(BUILDERS)

SUPPORTS_EXOG = tuple(
    name for name, builder in BUILDERS.items()
    if getattr(builder.ARCHITECTURE, "EXOGENOUS_FUTR", False)
    or getattr(builder.ARCHITECTURE, "EXOGENOUS_HIST", False)
)


def build(name: str, horizon: int = 1, **params) -> BaseForecaster:
    """
    Instancia una red por nombre.
    """
    if name not in DEEP:
        raise KeyError(f"Modelo '{name}' desconocido. Disponibles: {list(DEEP)}.")

    model = DEEP[name](horizon=horizon, **params)
    model.name = name
    return model


def predict(name: str, train: pd.DataFrame, future: pd.DataFrame, horizon: int = 1) -> np.ndarray:
    """
    Atajo de `build(...).fit(train).predict(future)`.
    """
    return build(name, horizon).fit(train).predict(future)
