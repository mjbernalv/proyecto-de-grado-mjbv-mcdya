"""
Modelo fundacional preentrenado: 
- Chronos-Bolt (Amazon), en modo cero-disparo o ajustado por fine-tuning sobre las cuatro series semanales del banco.
"""
from __future__ import annotations

from src.models.config import INPUT_SIZE, PERIOD, PROCESS, PROCESSES, SEED, TARGET
from src.models.base import BaseForecaster
from src.config.logger import logger

import lightgbm  # noqa: F401
import xgboost   # noqa: F401

from chronos import BaseChronosPipeline
from functools import partial
import pandas as pd
import numpy as np
import torch

MODEL_ID = "amazon/chronos-bolt-small"
FINETUNE_STEPS = 200 
FINETUNE_LR = 1e-4
FINETUNE_BATCH = 32


def series(frame: pd.DataFrame, process: str) -> pd.Series:
    """
    Serie semanal de un proceso, indexada por fecha.
    """
    values = frame.loc[frame[PROCESS] == process].set_index(PERIOD)[TARGET]
    return values.astype(float).sort_index()


class ChronosForecaster(BaseForecaster):
    """
    Chronos-Bolt, en modo cero-disparo (`fine_tune=False`) o ajustado sobre el entrenamiento.
    """
    family = "foundation"
    non_negative = True
    name = "chronos"

    def __init__(self, horizon: int = 1, model_id: str = MODEL_ID, fine_tune: bool = True,
                 input_size: int = INPUT_SIZE, steps: int = FINETUNE_STEPS,
                 lr: float = FINETUNE_LR, batch_size: int = FINETUNE_BATCH, **params):
        super().__init__(horizon=horizon, **params)
        self.model_id = model_id
        self.fine_tune = fine_tune
        self.input_size = input_size
        self.steps = steps
        self.lr = lr
        self.batch_size = batch_size
        self.name = "chronos_finetuned" if fine_tune else "chronos_zero_shot"

    def _windows(self, train: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Ventanas (contexto, objetivo) de los cuatro procesos, para el ajuste fino.
        """
        contexts, targets = [], []
        for process in PROCESSES:
            values = series(train, process).to_numpy(dtype=np.float32)
            for start in range(len(values) - self.input_size - self.horizon + 1):
                origin = start + self.input_size
                contexts.append(values[start:origin])
                targets.append(values[origin:origin + self.horizon])

        if not contexts:
            raise ValueError(
                f"{self.name}: no hay suficientes semanas para armar ventanas de contexto "
                f"{self.input_size} y horizonte {self.horizon}."
            )
        return torch.tensor(np.array(contexts)), torch.tensor(np.array(targets))

    def _fine_tune(self, train: pd.DataFrame) -> None:
        contexts, targets = self._windows(train)
        model = self._forecaster.inner_model
        model.train()

        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr)
        generator = torch.Generator().manual_seed(SEED)

        losses = []
        for _ in range(self.steps):
            batch = torch.randint(len(contexts), (min(self.batch_size, len(contexts)),),
                                  generator=generator)
            optimizer.zero_grad()
            loss = model(context=contexts[batch], target=targets[batch]).loss
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        logger.info("%s: pérdida de ajuste fino %.4f -> %.4f (%d pasos)",
                    self.name, losses[0], losses[-1], self.steps)

    def _fit(self, train: pd.DataFrame) -> None:
        self._train = train
        torch.manual_seed(SEED)

        self._forecaster = BaseChronosPipeline.from_pretrained(self.model_id, device_map="cpu")
        if self.fine_tune:
            self._fine_tune(train)
        self._forecaster.inner_model.eval()

    def _predict(self, future: pd.DataFrame) -> np.ndarray:
        history = pd.concat([self._train, future], ignore_index=True)
        targets = np.sort(future[PERIOD].unique())

        rows = []
        for target_date in targets:
            cutoff = pd.Timestamp(target_date) - pd.Timedelta(weeks=self.horizon)
            contexts = [
                torch.tensor(
                    series(history, process)
                    .loc[:cutoff].tail(self.input_size)
                    .to_numpy(dtype=np.float32)
                )
                for process in PROCESSES
            ]

            with torch.no_grad():
                _, median = self._forecaster.predict_quantiles(
                    contexts, prediction_length=self.horizon, quantile_levels=[0.5])
            for process, value in zip(PROCESSES, median[:, -1].tolist()):
                rows.append({PROCESS: process, PERIOD: pd.Timestamp(target_date), "yhat": value})

        stacked = pd.DataFrame(rows).set_index([PROCESS, PERIOD])["yhat"]
        keys = pd.MultiIndex.from_arrays([future[PROCESS], future[PERIOD]])
        return stacked.reindex(keys).to_numpy(dtype=float)


FOUNDATION = {
    "chronos_zero_shot": partial(ChronosForecaster, fine_tune=False),
    "chronos_finetuned": partial(ChronosForecaster, fine_tune=True),
}


def build(name: str, horizon: int = 1, **params) -> BaseForecaster:
    """
    Instancia un modelo fundacional por nombre.
    """
    if name not in FOUNDATION:
        raise KeyError(f"Modelo '{name}' desconocido. Disponibles: {list(FOUNDATION)}.")

    model = FOUNDATION[name](horizon=horizon, **params)
    model.name = name
    return model


def predict(name: str, train: pd.DataFrame, future: pd.DataFrame, horizon: int = 1) -> np.ndarray:
    """
    Atajo de `build(...).fit(train).predict(future)`.
    """
    return build(name, horizon).fit(train).predict(future)
