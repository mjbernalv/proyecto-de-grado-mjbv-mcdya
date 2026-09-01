"""
Parámetros del banco de pruebas. 
"""
from __future__ import annotations

from src.config.constants import PROCESS_KEEP
from src.config import env
import pandas as pd

# Columnas del panel
PERIOD = "Period"
PROCESS = "Proceso"
TARGET = "units"
PROCESSES = tuple(PROCESS_KEEP)

# Malla temporal 
FREQ = "W-MON"       # semanas etiquetadas por su lunes
SEASON = 52          # ciclo estacional en semanas
HORIZONS = (1, 4, 8) # semanas por delante que se pronostican

# Partición
TRAIN_END = pd.Timestamp("2024-03-11")
TEST_PERIODS = 52    # últimas semanas reservadas para la prueba final
N_SPLITS = 5         # pliegues de validación cruzada de origen móvil

# Baselines
MA_WINDOWS = (4, 8, 13)

# Modelos estadísticos
SEASON_STAT = 13                          # orden estacional de ETS y SARIMA (trimestre = 13 semanas)
EXOG = ["n_business_days", "trm"]         # exógenas de la matriz de características

# MLflow
EXPERIMENT = "demand-forecast-weekly"
TRACKING_URI = env.MLFLOW_TRACKING_URI

# Rutas
CLEAN_DIR = env.CLEAN_DATA_DIR
FEATURES_DIR = env.FEATURES_DIR
MODELS_DIR = env.MODELS_DIR
