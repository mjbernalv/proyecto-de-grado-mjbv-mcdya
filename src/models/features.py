"""
La matriz de características como entrada del banco.
"""
from __future__ import annotations

from src.models.config import (
    DISPONIBILIDAD_ID, DISPONIBILIDAD_OBJETIVO, DISPONIBILIDAD_REVISAR,
    DISPONIBILIDAD_USABLE, FEATURES_DIR, GRANULARITY, PERIOD, PROCESS, PROCESSES, TARGET,
)
from src.models.data import latest
from src.config.logger import logger
import pandas as pd
import numpy as np
import re

_LAGGED = "rezagada"
_LAG_PATTERN = re.compile(r"^(?P<base>.+)_lag_(?P<lag>\d+)$")

_DERIVED_RECENCY = 1

_MATRIX_CACHE: dict = {}
_FRAME_CACHE: dict = {}
_DICT_CACHE: dict = {}


# Carga
def load_matrix() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Matriz de características y su diccionario, ambos de la extracción más reciente.
    """
    if "matrix" not in _MATRIX_CACHE:
        features_path = latest(FEATURES_DIR, f"features_{GRANULARITY}_*.csv")
        stamp = features_path.stem.replace(f"features_{GRANULARITY}_", "")

        dictionary_path = FEATURES_DIR / f"dictionary_{GRANULARITY}_{stamp}.csv"
        if not dictionary_path.exists():
            raise FileNotFoundError(
                f"Falta {dictionary_path.name}, que acompaña a {features_path.name}. "
                "Los dos archivos se exportan juntos y deben mantenerse juntos."
            )

        table = pd.read_csv(features_path, parse_dates=[PERIOD])
        table = table[table[PROCESS].isin(PROCESSES)]
        table = table.sort_values([PROCESS, PERIOD]).reset_index(drop=True)

        _MATRIX_CACHE["matrix"] = (table, pd.read_csv(dictionary_path))
        _MATRIX_CACHE["stamp"] = stamp
    return _MATRIX_CACHE["matrix"]


def data_stamp() -> str:
    """
    Fecha de la matriz vigente, p. ej. '2026-08-04'.
    """
    load_matrix()
    return _MATRIX_CACHE["stamp"]


def reset_caches() -> None:
    """
    Vacía la matriz y los marcos por horizonte. Útil tras reexportar las características.
    """
    _MATRIX_CACHE.clear()
    _FRAME_CACHE.clear()
    _DICT_CACHE.clear()


# Diccionario
def dictionary(horizon: int = 1) -> pd.DataFrame:
    """
    Diccionario de variables: `variable, grupo, disponibilidad, descripcion`.
    """
    if horizon == 1:
        return load_matrix()[1]

    if horizon not in _DICT_CACHE:
        plan = horizon_plan(horizon)
        duplicated = plan.loc[plan["accion"] == "duplicada", "variable"].tolist()
        renames = {row.variable: row.nombre_final for row in plan.itertuples()
                   if row.accion == "desplazada" and row.nombre_final != row.variable}
        _DICT_CACHE[horizon] = _rewrite_dictionary(load_matrix()[1], plan, duplicated, renames)
    return _DICT_CACHE[horizon]


def _rewrite_dictionary(dic: pd.DataFrame, plan: pd.DataFrame, duplicated: list[str],
                        renames: dict[str, str]) -> pd.DataFrame:
    """
    Reescribe el diccionario para que describa las columnas realmente presentes.
    """
    updated = dic[~dic["variable"].isin(duplicated)].copy()
    effective = plan.set_index("variable")["recencia_efectiva"]

    updated["descripcion"] = [
        f"{description} (recencia {int(effective[variable])} para este horizonte)"
        if variable in renames and pd.notna(effective.get(variable)) else description
        for variable, description in zip(updated["variable"], updated["descripcion"])
    ]
    updated["variable"] = updated["variable"].replace(renames)
    return updated.reset_index(drop=True)


def availability_of(horizon: int = 1) -> pd.Series:
    """
    Serie `variable -> disponibilidad` del horizonte.
    """
    return dictionary(horizon).set_index("variable")["disponibilidad"]


def group_of(horizon: int = 1) -> pd.Series:
    """
    Serie `variable -> grupo` del horizonte, que es lo que usan las máscaras de selección.
    """
    return dictionary(horizon).set_index("variable")["grupo"]


def feature_columns(horizon: int = 1, present: list[str] | None = None) -> list[str]:
    """
    Columnas que un modelo puede consumir: `conocida`, `rezagada` o `plan`.
    """
    dic = dictionary(horizon)
    present = list(load_matrix()[0].columns) if present is None else present

    usable = dic["disponibilidad"].isin(DISPONIBILIDAD_USABLE)
    exists = dic["variable"].isin(present)
    return dic.loc[usable & exists, "variable"].tolist()


def target_columns(horizon: int = 1) -> list[str]:
    """
    Columnas que describen el presente: el objetivo y sus transformaciones.
    """
    dic = dictionary(horizon)
    return dic.loc[dic["disponibilidad"] == DISPONIBILIDAD_OBJETIVO, "variable"].tolist()


def assert_availability() -> None:
    """
    Falla si el diccionario no clasifica cada columna de la matriz.
    """
    table, dic = load_matrix()
    documented = set(dic["variable"])
    present = set(table.columns)

    missing = present - documented
    if missing:
        raise ValueError(
            f"{len(missing)} columnas de la matriz no están en el diccionario: "
            f"{sorted(missing)[:10]}. Añada su regla en el notebook de características "
            "(sección 11.4) antes de modelar."
        )

    unclassified = dic.loc[dic["disponibilidad"] == DISPONIBILIDAD_REVISAR, "variable"].tolist()
    if unclassified:
        raise ValueError(
            f"{len(unclassified)} columnas quedaron sin clasificar "
            f"('{DISPONIBILIDAD_REVISAR}'): {unclassified[:10]}."
        )

    known = set(DISPONIBILIDAD_USABLE) | {DISPONIBILIDAD_OBJETIVO, DISPONIBILIDAD_ID}
    unexpected = set(dic["disponibilidad"]) - known
    if unexpected:
        raise ValueError(f"Clases de disponibilidad desconocidas: {sorted(unexpected)}.")

    overlap = set(feature_columns()) & set(target_columns())
    if overlap:
        raise ValueError(f"Columnas objetivo expuestas como entrada: {sorted(overlap)}.")

    if TARGET not in table.columns:
        raise ValueError(f"Falta la columna objetivo '{TARGET}' en la matriz.")

    counts = table.groupby(PROCESS, observed=True)[PERIOD].nunique()
    if counts.nunique() != 1:
        raise ValueError(f"Malla incompleta: períodos por proceso {counts.to_dict()}.")


# Recencia y desplazamiento por horizonte
def recency_of(column: str, availability: str) -> int | None:
    """
    Antigüedad, en períodos, del dato más nuevo que alimenta la columna.
    """
    if availability != _LAGGED:
        return None
    match = _LAG_PATTERN.match(column)
    return int(match.group("lag")) if match else _DERIVED_RECENCY


def horizon_plan(horizon: int) -> pd.DataFrame:
    """
    Qué le ocurre a cada columna al reexpresar la matriz para `horizon`.
    """
    table, _ = load_matrix()
    availability = availability_of(1)   # el plan mapea nombres originales -> finales

    rows = []
    for column in table.columns:
        recency = recency_of(column, availability.get(column, DISPONIBILIDAD_REVISAR))
        if recency is None:
            rows.append({"variable": column, "recencia": np.nan, "desplazamiento": 0,
                         "recencia_efectiva": np.nan, "nombre_final": column,
                         "accion": "intacta"})
            continue

        effective = max(recency, horizon)
        match = _LAG_PATTERN.match(column)
        final = f"{match.group('base')}_lag_{effective}" if match else column
        rows.append({"variable": column, "recencia": recency,
                     "desplazamiento": effective - recency,
                     "recencia_efectiva": effective, "nombre_final": final,
                     "accion": "intacta" if effective == recency else "desplazada"})

    plan = pd.DataFrame(rows)

    is_lag = plan["variable"].str.match(_LAG_PATTERN)
    duplicated = (
        plan[is_lag]
        .sort_values(["nombre_final", "recencia"], ascending=[True, False])
        .duplicated("nombre_final", keep="first")
    )
    plan.loc[duplicated[duplicated].index, "accion"] = "duplicada"
    return plan


def recencies(horizon: int) -> pd.Series:
    """
    Recencia efectiva de cada columna del marco de `horizon`, indexada por su nombre final.
    """
    plan = horizon_plan(horizon)
    surviving = plan[plan["accion"] != "duplicada"]
    return pd.Series(dict(zip(surviving["nombre_final"], surviving["recencia_efectiva"])),
                     dtype="object")


def build(horizon: int = 1) -> pd.DataFrame:
    """
    Matriz reexpresada para un pronóstico directo a `horizon` períodos.
    """
    if horizon < 1:
        raise ValueError(f"El horizonte debe ser >= 1, recibió {horizon}.")
    if horizon in _FRAME_CACHE:
        return _FRAME_CACHE[horizon]

    assert_availability()
    table, dic = load_matrix()
    plan = horizon_plan(horizon)
    frame = table.copy()

    # 1. Descartar los rezagos que colisionarían con uno menos desplazado.
    duplicated = plan.loc[plan["accion"] == "duplicada", "variable"].tolist()
    frame = frame.drop(columns=duplicated)

    # 2. Desplazar dentro de cada proceso, en bloque por magnitud de desplazamiento.
    moving = plan[(plan["accion"] == "desplazada") & (~plan["variable"].isin(duplicated))]
    for shift, block in moving.groupby("desplazamiento"):
        columns = block["variable"].tolist()
        frame[columns] = frame.groupby(PROCESS, observed=True)[columns].shift(int(shift))

    # 3. Renombrar, para que el nombre siga describiendo el contenido.
    renames = {row.variable: row.nombre_final for row in moving.itertuples()
               if row.nombre_final != row.variable}
    frame = frame.rename(columns=renames)

    # 4. Quedarse con el objetivo y las entradas, nunca con el resto del grupo objetivo.
    #    El diccionario del horizonte ya trae los nombres finales, así que describe este marco.
    _DICT_CACHE[horizon] = _rewrite_dictionary(dic, plan, duplicated, renames)
    kept = [column for column in feature_columns(horizon, present=list(frame.columns))
            if column in frame.columns]
    frame = frame[[PERIOD, PROCESS, TARGET] + kept]

    # 5. Rellenar hacia adelante dentro de cada proceso.
    frame[kept] = frame.groupby(PROCESS, observed=True)[kept].ffill()

    # 6. Recortar los períodos que sigan incompletos. 
    incomplete = frame.loc[frame.isna().any(axis=1), PERIOD].unique()
    if len(incomplete):
        logger.info("matriz h=%s: se recortan %d períodos de arranque (%s .. %s)",
                    horizon, len(incomplete),
                    pd.Timestamp(min(incomplete)).date(), pd.Timestamp(max(incomplete)).date())
    frame = frame[~frame[PERIOD].isin(incomplete)]

    frame = frame.sort_values([PROCESS, PERIOD]).reset_index(drop=True)
    _FRAME_CACHE[horizon] = frame
    return frame


# Verificación empírica del desplazamiento
def verify_horizon_shift(horizon: int, tolerance: float = 1e-8) -> pd.DataFrame:
    """
    Comprobación empírica de la reexpresión por horizonte.
    """
    table, _ = load_matrix()
    frame = build(horizon)
    effective = recencies(horizon)
    target_by_key = table.set_index([PROCESS, PERIOD])[TARGET]

    rows: list[dict] = []

    # 1. Suficiencia
    for column in frame.columns:
        if column in (PERIOD, PROCESS, TARGET):
            continue
        recency = effective.get(column)
        if recency is not None and pd.notna(recency) and int(recency) < horizon:
            rows.append({"variable": column, "rezago_efectivo": int(recency),
                         "problema": f"recencia {int(recency)} < horizonte {horizon}",
                         "n_discrepancias": -1})

    # 2. Corrección
    for column in frame.columns:
        match = _LAG_PATTERN.match(column)
        if not match or match.group("base") != TARGET:
            continue
        lag = int(match.group("lag"))

        keys = pd.MultiIndex.from_arrays([
            frame[PROCESS], frame[PERIOD] - pd.Timedelta(weeks=lag),
        ])
        expected = pd.Series(target_by_key.reindex(keys).to_numpy(), index=frame.index)
        actual = frame[column]

        both = expected.notna() & actual.notna()
        if not both.any():
            rows.append({"variable": column, "rezago_efectivo": lag,
                         "problema": "sin solapamiento comparable", "n_discrepancias": -1})
            continue

        bad = int(((actual[both] - expected[both]).abs() > tolerance).sum())
        if bad:
            rows.append({"variable": column, "rezago_efectivo": lag,
                         "problema": "valor != objetivo desplazado", "n_discrepancias": bad})

    return pd.DataFrame(rows, columns=["variable", "rezago_efectivo", "problema",
                                       "n_discrepancias"])


def describe(horizon: int = 1) -> pd.DataFrame:
    """
    Resumen del marco de un horizonte: columnas por grupo, con su recencia efectiva mínima.
    """
    frame = build(horizon)
    groups = group_of(horizon)
    effective = recencies(horizon)

    columns = [column for column in frame.columns if column not in (PERIOD, PROCESS, TARGET)]
    table = pd.DataFrame({
        "variable": columns,
        "grupo": [groups.get(column, "?") for column in columns],
        "recencia": [effective.get(column) for column in columns],
    })
    return (table.groupby("grupo", observed=True)
            .agg(n_variables=("variable", "size"),
                 recencia_min=("recencia", "min"), recencia_max=("recencia", "max"))
            .reset_index())
