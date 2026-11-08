"""
Métricas de negocio: de unidades pronosticadas a pesos y a ejecución presupuestal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import env
from src.models import metrics
from src.models.config import PERIOD, PROCESS, PROCESSES, TARGET

MESES = ["ENERO", "FEBRERO", "MARZO", "ABRIL", "MAYO", "JUNIO", "JULIO", "AGOSTO",
         "SEPTIEMBRE", "OCTUBRE", "NOVIEMBRE", "DICIEMBRE"]
ARCHIVO = "presupuestos_y_facturacion*.xlsx"
VENTANA_PRECIO = 52   # semanas del precio móvil


def load_budget(path=None) -> pd.DataFrame:
    """
    Carga el presupuesto desde el archivo de excel
    """
    path = sorted(env.RAW_DATA_DIR.glob(ARCHIVO))[-1] if path is None else path
    libro = pd.ExcelFile(path)

    filas = []
    for hoja in libro.sheet_names:
        crudo = libro.parse(hoja, header=None)
        es_total = crudo.apply(lambda fila: fila.astype(str).str.strip().eq("TOTAL").any(), axis=1)
        cabecera = es_total.idxmax()
        columna = crudo.loc[cabecera].astype(str).str.strip().tolist().index("TOTAL")

        for i in range(cabecera + 1, cabecera + 14):
            mes = str(crudo.iloc[i, 1]).strip().upper()
            if mes in MESES:
                filas.append({"year": int(hoja), "month": MESES.index(mes) + 1,
                              "presupuesto": crudo.iloc[i, columna],
                              "facturacion_real": crudo.iloc[i, columna + 1]})

    tabla = pd.DataFrame(filas)
    tabla["mes"] = pd.to_datetime({"year": tabla["year"], "month": tabla["month"], "day": 1})
    tabla = tabla.drop(columns=["year", "month"]).set_index("mes").astype(float)
    return tabla.mask(tabla <= 0)


def reconcile_invoices(budget: pd.DataFrame, clean: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Cruza la facturación real del Excel con la facturación que el sistema reporta en el panel
    """
    if clean is None:
        archivo = sorted(env.CLEAN_DATA_DIR.glob("df_*.csv"))[-1]
        clean = pd.read_csv(archivo, usecols=["Fecha_Factura", "Valor_Bruto_Detalle"],
                            parse_dates=["Fecha_Factura"])
    facturado = (clean.assign(mes=clean["Fecha_Factura"].dt.to_period("M").dt.to_timestamp())
                 .groupby("mes")["Valor_Bruto_Detalle"].sum().rename("facturado_sistema"))
    cruce = budget[["facturacion_real"]].join(facturado, how="inner").dropna()
    cruce["razon"] = cruce["facturado_sistema"] / cruce["facturacion_real"]
    return cruce


def load_revenue_panel() -> pd.DataFrame:
    """
    Panel semanal con `units` e `revenue` (antes de IVA), de los procesos modelados.
    """
    archivo = sorted(env.CLEAN_DATA_DIR.glob("demand_weekly_*.csv"))[-1]
    panel = pd.read_csv(archivo, usecols=[PERIOD, PROCESS, TARGET, "revenue"], parse_dates=[PERIOD])
    return panel[panel[PROCESS].isin(PROCESSES)].sort_values([PROCESS, PERIOD]).reset_index(drop=True)


def fixed_price(panel: pd.DataFrame, train_end) -> pd.Series:
    """
    Precio medio ponderado por unidad de cada proceso, estimado solo con `Period <= train_end`.
    """
    train = panel[panel[PERIOD] <= pd.Timestamp(train_end)]
    grupos = train.groupby(PROCESS, observed=True)
    return (grupos["revenue"].sum() / grupos[TARGET].sum()).rename("precio")


def trailing_price(panel: pd.DataFrame, horizon: int, window: int = VENTANA_PRECIO) -> pd.DataFrame:
    """
    Precio móvil por semana y proceso.
    """
    marco = panel.sort_values([PROCESS, PERIOD])
    grupos = marco.groupby(PROCESS, observed=True)
    ingreso = grupos["revenue"].transform(lambda s: s.rolling(window, min_periods=window).sum())
    unidades = grupos[TARGET].transform(lambda s: s.rolling(window, min_periods=window).sum())
    precio = (ingreso / unidades).groupby(marco[PROCESS], observed=True).shift(horizon)
    return marco[[PERIOD, PROCESS]].assign(precio=precio.to_numpy()).reset_index(drop=True)


def weeks_to_months(frame: pd.DataFrame, columns: list[str], lag_weeks: int = 0) -> pd.DataFrame:
    """
    Reparte cada semana (etiquetada por su lunes, cubre 7 días) entre los meses que toca.
    """
    base = frame[[PERIOD, *columns]].groupby(PERIOD, as_index=False)[columns].sum()
    dias = pd.DataFrame({"d": range(7)})
    base = base.merge(dias, how="cross")
    base["fecha"] = base[PERIOD] + pd.to_timedelta(base["d"] + 7 * lag_weeks, unit="D")
    base["mes"] = base["fecha"].dt.to_period("M").dt.to_timestamp()
    for c in columns:
        base[c] = base[c] / 7
    out = base.groupby("mes")[columns].sum()
    out["dias"] = base.groupby("mes").size()
    return out


def complete_months(table: pd.DataFrame) -> pd.DataFrame:
    """
    Solo los meses con todos sus días cubiertos.
    """
    dias_mes = table.index.days_in_month
    return table[table["dias"] == dias_mes]


def to_pesos(forecast: pd.DataFrame, prices: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """
    Unidades → pesos, semana a semana.
    """
    marco = forecast[[PERIOD, PROCESS, TARGET, "pred"]].copy()
    if isinstance(prices, pd.Series):
        marco["precio"] = marco[PROCESS].map(prices)
    else:
        marco = marco.merge(prices, on=[PERIOD, PROCESS], how="left")
    if marco["precio"].isna().any():
        raise ValueError("Hay semanas sin precio: la ventana móvil no alcanza en el origen.")
    marco["pesos_pronostico"] = marco["pred"].clip(lower=0) * marco["precio"]
    return marco


def monthly_execution(forecast: pd.DataFrame, prices: pd.Series | pd.DataFrame,
                      budget: pd.DataFrame, lag_weeks: int = 0) -> pd.DataFrame:
    """
    Tabla mensual, solo meses completos y con facturación real.
    """
    semanal = to_pesos(forecast, prices)
    mensual = complete_months(weeks_to_months(semanal, ["pesos_pronostico"], lag_weeks))
    tabla = mensual.drop(columns="dias").join(budget, how="inner").dropna(subset=["facturacion_real"])
    for serie in ("facturacion_real", "pesos_pronostico"):
        tabla[f"ejecucion_{serie.removeprefix('pesos_')}"] = tabla[serie] / tabla["presupuesto"]
    return tabla


def business_metrics(table: pd.DataFrame, incluir_presupuesto: bool = False) -> pd.DataFrame:
    """
    Qué tan bien reproduce el pronóstico en pesos la facturación real del Excel.
    """
    real = table["facturacion_real"].to_numpy()
    ejec_real = table["ejecucion_facturacion_real"]
    series = {"pronóstico × precio": (table["pesos_pronostico"], table["ejecucion_pronostico"])}
    if incluir_presupuesto:
        series = {"presupuesto": (table["presupuesto"], pd.Series(1.0, index=table.index)), **series}

    filas = {}
    for nombre, (pesos, ejec_est) in series.items():
        est = pesos.to_numpy()
        filas[nombre] = {
            "wape": metrics.wmape(real, est),
            "sesgo": metrics.bias(real, est),
            "mae": metrics.mae(real, est),
            "correlacion": float(np.corrcoef(real, est)[0, 1]),
            "error_acumulado": float(est.sum() / real.sum() - 1),
            "error_cumplimiento_pp": float((ejec_est - ejec_real).abs().mean() * 100),
            "acierto_cumple": float(((ejec_est >= 1) == (ejec_real >= 1)).mean()),
            "meses": len(table),
        }
    return pd.DataFrame(filas).T


def versus_budget(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    ¿Quién se acerca más a lo que de verdad se facturó, el pronóstico o el presupuesto?
    """
    real = table["facturacion_real"].to_numpy()
    series = {"presupuesto": table["presupuesto"].to_numpy(),
              "pronóstico × precio": table["pesos_pronostico"].to_numpy()}
    presupuesto, pronostico = series["presupuesto"], series["pronóstico × precio"]

    por_mes = pd.DataFrame({
        "facturacion_real": real,
        "presupuesto": presupuesto,
        "pesos_pronostico": pronostico,
        "error_presupuesto": presupuesto / real - 1,
        "error_pronostico": pronostico / real - 1,
        "ahorro_error": np.abs(presupuesto - real) - np.abs(pronostico - real),
    }, index=table.index)
    por_mes["mas_cerca"] = np.where(por_mes["ahorro_error"] > 0, "pronóstico", "presupuesto")

    wape_presupuesto = metrics.wmape(real, presupuesto)
    filas = {}
    for nombre, est in series.items():
        es_presupuesto = nombre == "presupuesto"
        wape = metrics.wmape(real, est)
        filas[nombre] = {
            "wape": wape,
            "sesgo": metrics.bias(real, est),
            "mae": metrics.mae(real, est),
            "error_acumulado": float(est.sum() / real.sum() - 1),
            "mejora_vs_presupuesto": np.nan if es_presupuesto else 1 - wape / wape_presupuesto,
            "meses_mas_cerca": np.nan if es_presupuesto else int((np.abs(est - real) < np.abs(presupuesto - real)).sum()),
            "p_diebold_mariano": np.nan if es_presupuesto else metrics.diebold_mariano(real, est, presupuesto)["p_valor"],
            "meses": len(table),
        }
    return por_mes, pd.DataFrame(filas).T
