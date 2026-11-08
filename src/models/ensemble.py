"""
Modelos de ensamble: combinan los pronósticos que otros modelos ya producen. Combinadores:
- media: promedio simple
- mediana: el valor central de cada semana
- recortada: promedio descartando el mínimo y el máximo
- inversa_error: peso proporcional al inverso del WMAPE
"""
from __future__ import annotations

from src.models.config import N_SPLITS, PERIOD, PROCESS, TARGET
from src.models.base import BaseForecaster
from src.models import metrics
from functools import partial
import pandas as pd
import numpy as np

Member = tuple[str, str]

#: Cinco miembros de familias con estructuras de error distintas. 
DEFAULT_MEMBERS: tuple[Member, ...] = (
    ("ridge", "panel"),          # lineal sobre los rezagos
    ("lightgbm", "matriz"),      # árboles sobre la matriz
    ("xgboost", "matriz"),       # otra implementación de árboles, con otro sesgo
    ("sarimax", "panel"),        # espacio de estados con exógenas
    ("ses", "panel"),            # solo nivel: el miembro más simple y más estable
)


def label(member: Member) -> str:
    """
    Nombre legible de un miembro: `lightgbm (matriz)`.
    """
    return f"{member[0]} ({member[1]})"


def top_members(table: pd.DataFrame, n: int = 3, horizon: int = 1) -> list[Member]:
    """
    Los `n` mejores `(modelo, entradas)` de una tabla de resultados del banco.
    """
    filas = (table[table["horizonte"] == horizon]
             .dropna(subset=["wmape"])
             .sort_values("wmape")
             .drop_duplicates("modelo"))
    return [(fila["modelo"], fila.get("entradas", "panel")) for _, fila in filas.head(n).iterrows()]


def member_predictions(members=DEFAULT_MEMBERS, horizon: int = 1, n_splits: int = N_SPLITS,
                       start: str | None = None) -> dict[str, pd.DataFrame]:
    """
    Predicciones fuera de muestra de cada miembro, sobre los mismos pliegues.
    """
    from src.models import run

    predictions = {}
    for member in members:
        name, inputs = member
        frame, cuts = run.frame_for(inputs, horizon)
        settings = run.default_features(inputs, frame, horizon, start, cuts)
        predictions[label(member)] = run.cross_validate(name, horizon, frame, n_splits,
                                                        start, cuts, **settings)
    return predictions


def aligned(predictions: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Matriz de pronósticos alineada por `(Period, Proceso)` y el marco observado que le toca.
    """
    keys = [PERIOD, PROCESS, "fold", TARGET]
    observed, columns = None, {}

    for name, block in predictions.items():
        block = block.sort_values([PROCESS, PERIOD]).reset_index(drop=True)
        if observed is None:
            observed = block[keys]
        elif not observed[[PERIOD, PROCESS]].equals(block[[PERIOD, PROCESS]]):
            raise ValueError(
                f"'{name}' no cubre las mismas filas que el resto de miembros. Compruebe que "
                "todos corran con el mismo horizonte, los mismos pliegues y los mismos cortes."
            )
        columns[name] = block["pred"].to_numpy(dtype=float)

    return observed, pd.DataFrame(columns, index=observed.index)


def _trimmed(matrix: pd.DataFrame) -> np.ndarray:
    """
    Media recortada: descarta el mínimo y el máximo de cada fila.
    """
    if matrix.shape[1] < 3:
        return matrix.mean(axis=1).to_numpy()
    values = np.sort(matrix.to_numpy(dtype=float), axis=1)
    return values[:, 1:-1].mean(axis=1)


def _inverse_error(matrix: pd.DataFrame, observed: pd.DataFrame) -> np.ndarray:
    """
    Pesos proporcionales al inverso del WMAPE, estimados solo con los pliegues anteriores.
    """
    combined = np.empty(len(matrix), dtype=float)

    for fold in np.sort(observed["fold"].unique()):
        rows = (observed["fold"] == fold).to_numpy()
        previous = observed["fold"] < fold

        if not previous.any():          # el primer pliegue no tiene pasado: reparto igual
            combined[rows] = matrix[rows].mean(axis=1).to_numpy()
            continue

        errors = np.array([metrics.wmape(observed.loc[previous, TARGET], matrix.loc[previous, name])
                           for name in matrix.columns])
        weights = 1.0 / np.maximum(errors, 1e-12)
        combined[rows] = matrix[rows].to_numpy(dtype=float) @ (weights / weights.sum())

    return combined


COMBINERS = {
    "media": lambda matrix, observed: matrix.mean(axis=1).to_numpy(),
    "mediana": lambda matrix, observed: matrix.median(axis=1).to_numpy(),
    "recortada": lambda matrix, observed: _trimmed(matrix),
    "inversa_error": _inverse_error,
}


def combine(predictions: dict[str, pd.DataFrame], method: str = "mediana") -> pd.DataFrame:
    """
    Pronóstico combinado, en el mismo formato que devuelve `run.cross_validate`.
    """
    if method not in COMBINERS:
        raise KeyError(f"Combinador '{method}' desconocido. Disponibles: {list(COMBINERS)}.")

    observed, matrix = aligned(predictions)
    return observed.assign(pred=COMBINERS[method](matrix, observed), modelo=f"ensamble_{method}")


def compare(predictions: dict[str, pd.DataFrame], methods=None) -> pd.DataFrame:
    """
    Miembros y ensambles en una sola tabla, ordenada por WMAPE.
    """
    methods = list(methods or COMBINERS)
    observed, matrix = aligned(predictions)

    rows = [{"pronostico": name, "tipo": "miembro", "n": 1,
             **metrics.evaluate(observed[TARGET], matrix[name])}
            for name in matrix.columns]
    rows += [{"pronostico": f"ensamble_{method}", "tipo": "ensamble", "n": matrix.shape[1],
              **metrics.evaluate(observed[TARGET], COMBINERS[method](matrix, observed))}
             for method in methods]

    return pd.DataFrame(rows).sort_values("wmape").reset_index(drop=True)


def validation_weights(predictions: dict[str, pd.DataFrame]) -> pd.Series:
    """
    Pesos por miembro, proporcionales al inverso de su WMAPE de validación.
    """
    observed, matrix = aligned(predictions)
    errors = pd.Series({name: metrics.wmape(observed[TARGET], matrix[name])
                        for name in matrix.columns})
    weights = 1.0 / errors.clip(lower=1e-12)
    return weights / weights.sum()


def error_correlation(predictions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Correlación entre los errores de los miembros. Baja = se complementan.
    """
    observed, matrix = aligned(predictions)
    return matrix.sub(observed[TARGET], axis=0).corr()


# El ensamble como modelo del banco
class Ensemble(BaseForecaster):
    """
    Ensamble tratado como un modelo más: se ajusta, pronostica y se evalúa igual que el resto.
    """
    family = "ensamble"
    non_negative = True

    def __init__(self, members=DEFAULT_MEMBERS, horizon: int = 1, method: str = "mediana",
                 weights: pd.Series | None = None, **params):
        super().__init__(horizon=horizon, **params)
        if method not in COMBINERS:
            raise KeyError(f"Combinador '{method}' desconocido. Disponibles: {list(COMBINERS)}.")
        if method == "inversa_error" and weights is None:
            raise ValueError(
                "'inversa_error' necesita los pesos estimados en validación: páselos con "
                "`weights=ensemble.validation_weights(predicciones)`. Sin ellos habría que "
                "estimarlos sobre las mismas filas que después se miden."
            )
        self.members = list(members)
        self.method = method
        self.weights = weights
        self.name = f"ensamble_{method}"

    def _frame_of(self, inputs: str, rows: pd.DataFrame) -> pd.DataFrame:
        """
        Marco del miembro restringido a las filas de `rows`.
        """
        frame = self._frames[inputs]
        keys = set(zip(rows[PERIOD], rows[PROCESS]))
        mask = [key in keys for key in zip(frame[PERIOD], frame[PROCESS])]
        return frame[mask].reset_index(drop=True)

    def _fit(self, train: pd.DataFrame) -> None:
        from src.models import run
        self._frames, self._settings = {}, {}
        for _, inputs in self.members:
            if inputs in self._frames:
                continue
            frame, cuts = run.frame_for(inputs, self.horizon)
            self._frames[inputs] = frame
            self._settings[inputs] = run.default_features(inputs, frame, self.horizon,
                                                          self.start, cuts)

        self._fitted_members = {}
        for member in self.members:
            name, inputs = member
            block = self._frame_of(inputs, train)
            self._fitted_members[member] = run.build(
                name, self.horizon, self.start, **self._settings[inputs]).fit(block)

    def _predict(self, future: pd.DataFrame) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays([future[PROCESS], future[PERIOD]])

        columns = {}
        for member, model in self._fitted_members.items():
            block = self._frame_of(member[1], future)
            values = pd.Series(model.predict(block),
                               index=pd.MultiIndex.from_arrays([block[PROCESS], block[PERIOD]]))
            columns[label(member)] = values.reindex(keys).to_numpy(dtype=float)

        matrix = pd.DataFrame(columns)
        if self.method == "inversa_error":
            weights = self.weights.reindex(matrix.columns).to_numpy(dtype=float)
            return matrix.to_numpy(dtype=float) @ (weights / weights.sum())

        observed = future[[TARGET]].reset_index(drop=True).assign(fold=1)
        return COMBINERS[self.method](matrix, observed)


ENSEMBLES = {
    "ensamble_mediana": partial(Ensemble, method="mediana"),
    "ensamble_media": partial(Ensemble, method="media"),
    "ensamble_recortada": partial(Ensemble, method="recortada"),
}


def build(name: str, horizon: int = 1, **params) -> BaseForecaster:
    """
    Instancia un ensamble por nombre, sin ajustar.
    """
    if name not in ENSEMBLES:
        raise KeyError(f"Ensamble '{name}' desconocido. Disponibles: {list(ENSEMBLES)}.")

    model = ENSEMBLES[name](horizon=horizon, **params)
    model.name = name
    return model
