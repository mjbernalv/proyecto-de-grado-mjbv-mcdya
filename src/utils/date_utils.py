"""
Utilidades de fechas
"""
from src.models.config import HOLIDAY_YEARS
import pandas as pd


def commercial_dates(years=HOLIDAY_YEARS) -> pd.DataFrame:
    """
    Fechas comerciales colombianas relevantes para una empresa textil: día de la madre
    (segundo domingo de mayo), amor y amistad (tercer sábado de septiembre) y black friday
    (viernes siguiente al cuarto jueves de noviembre).

    No se incluye el día sin IVA: sus fechas las fija un decreto distinto cada año, así que
    no son proyectables al futuro que hay que pronosticar.
    """
    def nth_weekday(year: int, month: int, weekday: int, occurrence: int) -> pd.Timestamp:
        days = pd.date_range(f"{year}-{month:02d}-01", periods=31, freq="D")
        days = days[(days.month == month) & (days.dayofweek == weekday)]
        return days[occurrence - 1]

    rows = []
    for year in years:
        rows.append({"holiday": "dia_madre", "ds": nth_weekday(year, 5, 6, 2)})
        rows.append({"holiday": "amor_y_amistad", "ds": nth_weekday(year, 9, 5, 3)})
        rows.append({"holiday": "black_friday", "ds": nth_weekday(year, 11, 3, 4) + pd.Timedelta(days=1)})
    return pd.DataFrame(rows)


def holiday_frame(years=HOLIDAY_YEARS) -> pd.DataFrame:
    """
    Festivos oficiales de Colombia más las fechas comerciales, llevados a la malla semanal.

    La serie está indexada por el lunes de cada semana, así que un festivo de jueves nunca
    coincidiría con un `ds` del panel: cada fecha se traslada al lunes de su semana y las
    repeticiones dentro de la misma semana se colapsan.
    """
    import holidays as holidays_package

    official = pd.DataFrame(
        [{"holiday": "festivo_oficial", "ds": pd.Timestamp(date)}
         for date in holidays_package.country_holidays("CO", years=list(years))]
    )
    frame = pd.concat([official, commercial_dates(years)], ignore_index=True)
    frame["ds"] = frame["ds"].dt.to_period("W").dt.start_time
    return frame.drop_duplicates(subset=["holiday", "ds"]).sort_values("ds").reset_index(drop=True)
