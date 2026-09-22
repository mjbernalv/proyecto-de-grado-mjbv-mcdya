"""
Modelos estadísticos univariados: una serie por proceso. Incluye:
    - ExponentialSmoothing: SES, Holt o Holt-Winters según `variant`.
    - Sarima: SARIMA, o SARIMAX si `use_exog`.
    - Prophet: modelo aditivo con tendencia, estacionalidad anual y festivos colombianos.
"""
from __future__ import annotations

from src.models.config import (
    EXOG, FEATURES_DIR, FREQ, PERIOD, PROCESS, PROCESSES, SEASON,
    SEASON_STAT, TARGET
)
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX
from src.utils.date_utils import holiday_frame
from statsforecast.models import AutoARIMA
from src.models.base import BaseForecaster
from prophet import Prophet as _Prophet
from src.models import data, splits
from functools import partial
import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="statsmodels")
warnings.filterwarnings("ignore", category=RuntimeWarning)


class _Univariate(BaseForecaster):
    """
    Clase común a los modelos que ajustan una serie por proceso.
    """
    family = "statistical"
    non_negative = True

    @staticmethod
    def series(frame: pd.DataFrame, process: str) -> pd.Series:
        """
        Serie semanal de un proceso, indexada por fecha y con frecuencia declarada.
        """
        values = frame.loc[frame[PROCESS] == process].set_index(PERIOD)[TARGET]
        return values.astype(float).sort_index().asfreq(FREQ)

    @classmethod
    def train_block(cls, start: str | None = None) -> pd.DataFrame:
        """
        Bloque de entrenamiento sobre la misma malla que usa la validación cruzada, para
        que órdenes, configuraciones y AICc se estimen todos sobre la misma muestra.
        """
        return splits.split(data.build(1), start=start)["train"]

    @staticmethod
    def _align(predictions: dict, future: pd.DataFrame) -> np.ndarray:
        """
        Devuelve las predicciones por proceso en el orden de filas de `future`.
        """
        values = pd.concat(predictions, names=[PROCESS, PERIOD])
        keys = pd.MultiIndex.from_arrays([future[PROCESS], future[PERIOD]])
        return values.reindex(keys).to_numpy(dtype=float)

    def _fit(self, train: pd.DataFrame) -> None:
        """
        Guarda la historia de entrenamiento, que `predict` necesita para reconstruir el
        estado. Las subclases llaman a `super()._fit(train)` antes de estimar.
        """
        self._train = train

    def fitted(self, train: pd.DataFrame) -> np.ndarray:
        """
        Predicciones a un paso **dentro de la muestra, alineadas con las filas de `train`.
        """
        raise NotImplementedError(
            f"{self.name}: no expone valores ajustados dentro de muestra, así que no puede ser "
            "el componente lineal de un híbrido. Use `sarima`, `sarimax` o una variante de "
            "suavizamiento exponencial."
        )

    def _origin(self, y: pd.Series) -> int:
        """
        Posición del primer origen de pronóstico dentro de `y`: recorta las últimas
        `h - 1` observaciones, que en ese momento aún no se habrían observado.
        """
        return len(y) - self.horizon + 1

    def _history(self, future: pd.DataFrame, process: str) -> tuple[pd.Series, int]:
        """
        Serie completa (entrenamiento + validación observada) y posición del primer período
        a pronosticar. La parte de validación solo se usa hasta el origen de cada pronóstico.
        """
        y_future = self.series(future, process)
        full = pd.concat([self.series(self._train, process), y_future]).asfreq(FREQ)
        return full, full.index.get_indexer([y_future.index[0]])[0]


class ExponentialSmoothing(_Univariate):
    """
    Suavizamiento exponencial: SES, Holt o Holt-Winters según `variant`.
    """
    CONFIGS = {
        "ses": [{"trend": None, "seasonal": None}],
        "holt": [{"trend": "add", "damped_trend": False, "seasonal": None},
                 {"trend": "add", "damped_trend": True, "seasonal": None}],
        "holt_winters": [{"trend": "add", "damped_trend": False, "seasonal": "add"},
                         {"trend": "add", "damped_trend": True, "seasonal": "add"}],
    }

    def __init__(self, variant: str, horizon: int = 1, season: int = SEASON_STAT, **params):
        super().__init__(horizon=horizon, **params)
        if variant not in self.CONFIGS:
            raise KeyError(f"Variante '{variant}' desconocida. Disponibles: {list(self.CONFIGS)}.")
        self.variant = variant
        self.season = season
        self.name = variant

    @staticmethod
    def _model(y: pd.Series, config: dict, season: int) -> ETSModel:
        options = dict(config)
        if options.get("seasonal"):
            options["seasonal_periods"] = season
        return ETSModel(y, error="add", **options)

    @classmethod
    def _select(cls, y: pd.Series, configs: list[dict], season: int) -> tuple[dict, np.ndarray]:
        """
        Configuración de menor AICc entre las variantes de la familia.
        """
        best = None
        for config in configs:
            fitted = cls._model(y, config, season).fit(disp=False)
            if best is None or fitted.aicc < best[0]:
                best = (fitted.aicc, config, fitted.params)
        return best[1], best[2]

    def _fit(self, train: pd.DataFrame) -> None:
        super()._fit(train)
        self._selected = {}
        for process in PROCESSES:
            y = self.series(train, process)
            self._selected[process] = self._select(
                y.iloc[:self._origin(y)], self.CONFIGS[self.variant], self.season
            )

    def fitted(self, train: pd.DataFrame) -> np.ndarray:
        predictions = {}
        for process in PROCESSES:
            y = self.series(train, process)
            config, params = self._selected[process]
            results = self._model(y, config, self.season).smooth(params)
            predictions[process] = pd.Series(np.asarray(results.fittedvalues), index=y.index)
        return self._align(predictions, train)

    def _predict(self, future: pd.DataFrame) -> np.ndarray:
        predictions = {}
        for process in PROCESSES:
            full, start = self._history(future, process)
            origin = start - self.horizon + 1
            config, params = self._selected[process]
            predictions[process] = pd.Series(
                [self._model(full.iloc[:origin + step], config, self.season)
                 .smooth(params).forecast(self.horizon).iloc[-1]
                 for step in range(len(full) - start)],
                index=full.index[start:],
            )
        return self._align(predictions, future)

    # Diagnóstico
    @staticmethod
    def _label(config: dict) -> str:
        parts = ["tendencia amortiguada" if config.get("damped_trend")
                 else "tendencia aditiva" if config.get("trend") else "solo nivel"]
        if config.get("seasonal"):
            parts.append("estacionalidad aditiva")
        return " + ".join(parts)

    @classmethod
    def selection_table(cls, season: int = SEASON_STAT, start: str | None = None) -> pd.DataFrame:
        """
        AICc de cada configuración sobre el entrenamiento, marcando la elegida.
        """
        train = cls.train_block(start)

        rows = []
        for process in PROCESSES:
            y = cls.series(train, process)
            for name, configs in cls.CONFIGS.items():
                scores = [(cls._model(y, config, season).fit(disp=False).aicc, config)
                          for config in configs]
                best = min(scores, key=lambda score: score[0])[1]
                for aicc, config in scores:
                    rows.append({"proceso": process, "modelo": name,
                                 "configuracion": cls._label(config),
                                 "aicc": aicc, "elegida": config == best})
        return pd.DataFrame(rows)


class Sarima(_Univariate):
    """
    SARIMA, o SARIMAX si `use_exog`.
    """
    _ORDER_CACHE: dict = {}
    _EXOG_CACHE: dict = {}
    _FIT_CACHE: dict = {}

    def __init__(self, horizon: int = 1, season: int = SEASON_STAT,
                 use_exog: bool = False, **params):
        super().__init__(horizon=horizon, **params)
        self.season = season
        self.use_exog = use_exog
        self.name = "sarimax" if use_exog else "sarima"

    @classmethod
    def reset_caches(cls) -> None:
        """
        Vacía órdenes, exógenas y ajustes de diagnóstico.
        """
        cls._ORDER_CACHE.clear()
        cls._EXOG_CACHE.clear()
        cls._FIT_CACHE.clear()

    @classmethod
    def exog_frame(cls, horizon: int) -> pd.DataFrame:
        """
        Exógenas reexpresadas al horizonte: los días hábiles son conocidos de antemano y la
        TRM, se retrasa `horizon - 1` semanas más.
        """
        if horizon not in cls._EXOG_CACHE:
            frame = pd.read_csv(data.latest(FEATURES_DIR, "features_weekly_*.csv"),
                                usecols=[PERIOD, PROCESS] + EXOG, parse_dates=[PERIOD])
            frame = frame[frame[PROCESS].isin(PROCESSES)].sort_values([PROCESS, PERIOD])
            frame["trm"] = frame.groupby(PROCESS, observed=True)["trm"].shift(horizon - 1)
            cls._EXOG_CACHE[horizon] = frame
        return cls._EXOG_CACHE[horizon]

    @classmethod
    def _exog_series(cls, horizon: int, process: str, index: pd.Index) -> pd.DataFrame:
        frame = cls.exog_frame(horizon)
        frame = frame.loc[frame[PROCESS] == process].set_index(PERIOD)[EXOG]
        return frame.reindex(index)

    @classmethod
    def orders(cls, season: int = SEASON_STAT, start: str | None = None) -> dict:
        """
        Órdenes SARIMA por proceso, elegidos con auto ARIMA sobre el entrenamiento.
        """
        key = (season, start)
        if key not in cls._ORDER_CACHE:
            train = cls.train_block(start)
            found = {}
            for process in PROCESSES:
                arma = (AutoARIMA(season_length=season)
                        .fit(cls.series(train, process).to_numpy()).model_["arma"])
                p, q, P, Q, _, d, D = arma
                found[process] = ((p, d, q), (P, D, Q, season))
            cls._ORDER_CACHE[key] = found
        return cls._ORDER_CACHE[key]

    @staticmethod
    def _model(y: pd.Series, exog: pd.DataFrame | None, order, seasonal_order) -> SARIMAX:
        trend = "c" if order[1] == 0 and seasonal_order[1] == 0 else None
        return SARIMAX(y, exog=exog, order=order, seasonal_order=seasonal_order, trend=trend)

    @staticmethod
    def _slice(exog: pd.DataFrame | None, start: int, stop: int) -> pd.DataFrame | None:
        return None if exog is None else exog.iloc[start:stop]

    def _exog_for(self, y: pd.Series, process: str) -> tuple[pd.Series, pd.DataFrame | None]:
        """
        Recorta serie y exógenas a los períodos con exógenas completas.
        """
        if not self.use_exog:
            return y, None
        exog = self._exog_series(self.horizon, process, y.index)
        usable = exog.notna().all(axis=1)
        return y[usable].asfreq(FREQ), exog[usable].asfreq(FREQ)

    def _fit(self, train: pd.DataFrame) -> None:
        super()._fit(train)
        self._orders = self.orders(self.season, self.start)
        self._params = {}

        for process in PROCESSES:
            y, exog = self._exog_for(self.series(train, process), process)
            origin = self._origin(y)
            order, seasonal_order = self._orders[process]
            self._params[process] = self._model(
                y.iloc[:origin], self._slice(exog, 0, origin), order, seasonal_order
            ).fit(disp=False).params

    def fitted(self, train: pd.DataFrame) -> np.ndarray:
        predictions = {}
        for process in PROCESSES:
            y, exog = self._exog_for(self.series(train, process), process)
            order, seasonal_order = self._orders[process]
            results = self._model(y, exog, order, seasonal_order).filter(self._params[process])
            predictions[process] = pd.Series(np.asarray(results.fittedvalues), index=y.index)
        return self._align(predictions, train)

    def _predict(self, future: pd.DataFrame) -> np.ndarray:
        predictions = {}

        for process in PROCESSES:
            full, start = self._history(future, process)
            exog = None
            if self.use_exog:
                first = full.index[start]
                full, exog = self._exog_for(full, process)
                start = full.index.get_indexer([first])[0]

            origin = start - self.horizon + 1
            order, seasonal_order = self._orders[process]
            params = self._params[process]

            values = []
            for step in range(len(full) - start):
                end = origin + step
                model = self._model(full.iloc[:end], self._slice(exog, 0, end),
                                    order, seasonal_order)
                ahead = self._slice(exog, end, end + self.horizon)
                values.append(model.filter(params).forecast(self.horizon, exog=ahead).iloc[-1])
            predictions[process] = pd.Series(values, index=full.index[start:])

        return self._align(predictions, future)

    # Diagnóstico
    @classmethod
    def diagnostic_fit(cls, process: str, season: int = SEASON_STAT, use_exog: bool = False,
                       start: str | None = None):
        """
        Ajuste sobre el bloque de entrenamiento completo, para el análisis de residuales.
        """
        key = (process, season, use_exog, start)
        if key not in cls._FIT_CACHE:
            y = cls.series(cls.train_block(start), process)
            exog = None
            if use_exog:
                exog = cls._exog_series(1, process, y.index)
                y, exog = y[exog.notna().all(axis=1)], exog.dropna()
            order, seasonal_order = cls.orders(season, start)[process]
            cls._FIT_CACHE[key] = cls._model(y, exog, order, seasonal_order).fit(disp=False)
        return cls._FIT_CACHE[key]

    @classmethod
    def residual_tests(cls, season: int = SEASON_STAT, start: str | None = None) -> pd.DataFrame:
        """
        Ljung-Box, Jarque-Bera y homocedasticidad de los residuales de SARIMA y SARIMAX.
        """
        rows = []
        for name, use_exog in (("sarima", False), ("sarimax", True)):
            for process in PROCESSES:
                fitted = cls.diagnostic_fit(process, season, use_exog, start)
                order, seasonal_order = cls.orders(season, start)[process]
                rows.append({
                    "proceso": process, "modelo": name,
                    "orden": f"{order}{seasonal_order}", "aicc": fitted.aicc,
                    "ljung_box_p": float(fitted.test_serial_correlation("ljungbox", lags=season)[0, 1, -1]),
                    "jarque_bera_p": float(fitted.test_normality("jarquebera")[0, 1]),
                    "homocedasticidad_p": float(fitted.test_heteroskedasticity("breakvar")[0, 1]),
                })
        return pd.DataFrame(rows)


class Prophet(_Univariate):
    """
    Modelo aditivo de Prophet.
    """
    name = "prophet"

    def __init__(self, horizon: int = 1, holidays: bool = True, **params):
        super().__init__(horizon=horizon, **params)
        self.holidays = holidays

    def _model(self) -> _Prophet:
        model = _Prophet(
            growth=self.params.get("growth", "linear"),
            yearly_seasonality=self.params.get("yearly_seasonality", True),
            weekly_seasonality=False,          # la serie ya es semanal
            daily_seasonality=False,
            seasonality_mode="additive",       # el panel tiene semanas en cero
            changepoint_prior_scale=self.params.get("changepoint_prior_scale", 0.05),
            seasonality_prior_scale=self.params.get("seasonality_prior_scale", 10.0),
            holidays=holiday_frame() if self.holidays else None,
        )
        return model

    def _predict(self, future: pd.DataFrame) -> np.ndarray:
        predictions = {}
        for process in PROCESSES:
            full, start = self._history(future, process)
            values = []
            for step in range(len(full) - start):
                origin = start + step - self.horizon + 1
                history = pd.DataFrame({"ds": full.index[:origin], "y": full.iloc[:origin].to_numpy()})
                fitted = self._model().fit(history)
                horizon_frame = pd.DataFrame({"ds": full.index[origin:origin + self.horizon]})
                values.append(fitted.predict(horizon_frame)["yhat"].iloc[-1])
            predictions[process] = pd.Series(values, index=full.index[start:])
        return self._align(predictions, future)


STATISTICAL = {
    "ses": partial(ExponentialSmoothing, variant="ses"),
    "holt": partial(ExponentialSmoothing, variant="holt"),
    "holt_winters": partial(ExponentialSmoothing, variant="holt_winters"),
    "sarima": Sarima,
    "sarimax": partial(Sarima, use_exog=True),
    "holt_winters_52": partial(ExponentialSmoothing, variant="holt_winters", season=SEASON),
    "sarima_52": partial(Sarima, season=SEASON),
    "prophet": Prophet,
    "prophet_sin_festivos": partial(Prophet, holidays=False),
}


def build(name: str, horizon: int = 1, **params) -> BaseForecaster:
    """
    Instancia un modelo estadístico por nombre, sin ajustar.
    """
    if name not in STATISTICAL:
        raise KeyError(f"Modelo '{name}' desconocido. Disponibles: {list(STATISTICAL)}.")

    model = STATISTICAL[name](horizon=horizon, **params)
    model.name = name
    return model


def predict(name: str, train: pd.DataFrame, future: pd.DataFrame, horizon: int) -> np.ndarray:
    """
    Atajo de `build(...).fit(train).predict(future)`, para uso interactivo.
    """
    return build(name, horizon).fit(train).predict(future)
