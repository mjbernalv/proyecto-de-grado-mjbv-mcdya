"""
Module that contains constants for the project 
"""
import pandas as pd 

PROCESS_KEEP = ["1. TEÑIDO", "2. LAVADO", "3. NORMAL", "4. MANUALIDAD"]
PROCESS_COLORS = {
    "1. TEÑIDO":     "#03396c",
    "2. LAVADO":     "#005b96",
    "3. NORMAL":     "#6497b1",
    "4. MANUALIDAD": "#8fb6cf",
}

DEMAND_DATE = "Fecha_Orden"
GRANULARITY = "weekly"

GRANULARITY_CONFIG = {
    "daily":    {"period": 7,  "lags": 60,  "days": 1,    "range_freq": "D",     "label": "Día",      "plural": "días"},
    "weekly":   {"period": 52, "lags": 104, "days": 7,    "range_freq": "W-MON", "label": "Semana",   "plural": "semanas"},
    "biweekly": {"period": 26, "lags": 52,  "days": 14,   "range_freq": "14D",   "label": "Quincena", "plural": "quincenas"},
    "monthly":  {"period": 12, "lags": 24,  "days": None, "range_freq": "MS",    "label": "Mes",      "plural": "meses"},
}

SEASON_ORDER = {
    "monthly":  [pd.Timestamp(f"2020-{m:02d}-01").strftime("%b") for m in range(1, 13)],
    "daily":    [pd.Timestamp(f"2024-01-{d:02d}").strftime("%a") for d in range(1, 8)],
    "weekly":   list(range(1, 54)),
    "biweekly": list(range(1, 28)),
}[GRANULARITY]

ALPHA = 0.05