"""
Parámetros del banco de pruebas. 
"""
from __future__ import annotations

from src.config.constants import GRANULARITY, PROCESS_KEEP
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
START_DATES: dict[str, str] = {}
SPLIT_RATIOS = (0.80, 0.10, 0.10)

# Escenarios de historia de entrenamiento.
HISTORY_STARTS: dict[str, str | None] = {
    "completa": None,
    "2023": "2023-01-02",
}

N_SPLITS = 5         # pliegues de validación cruzada de origen móvil

# Baselines
MA_WINDOWS = (4, 8, 13)

# Aprendizaje automático
SEED = 42
FEATURES = ["lag_h", "lag_season"] + [f"moving_average_{w}" for w in MA_WINDOWS]
N_TRIALS = 30        # ensayos de Optuna por modelo y horizonte

# Entradas del banco tabular
INPUTS = ("panel", "matriz")

# Vocabulario del diccionario de variables
DISPONIBILIDAD_USABLE = ("conocida", "rezagada", "plan")   # puede entrar al modelo
DISPONIBILIDAD_OBJETIVO = "objetivo"                       # describe el presente: nunca entra
DISPONIBILIDAD_ID = "identificador"                        # claves del panel
DISPONIBILIDAD_REVISAR = "revisar"                         # variable sin regla: es un error

# Selección de variables
TOGGLEABLE_GROUPS = (
    "movil", "crecimiento", "volatilidad", "estacional", "cruzado",
    "calendario", "evento", "estacionalidad", "regimen", "exogena",
)
MANDATORY_GROUPS = ("rezago",)
MAX_LAG_CHOICES = (4, 13, 26, 52)     # cuánta historia se le permite mirar a una columna
TOP_K_CHOICES = (10, 20, 40, 80)      # recorte por importancia, solo en los árboles
CORRELATION_THRESHOLD = 0.95          # prefiltro de redundancia, estimado solo en train
MIN_FEATURES = 4                      # bajo esto, `selection.resolve` se repliega

# Transformación del objetivo
TRANSFORMS = ("identity", "log1p", "z")

# Preprocesamiento de la matriz de diseño 
SCALINGS = ("none", "process")

# Pérdidas de entrenamiento
LOSSES = ("l2", "l1")

# Pesos de las pérdidas
WEIGHTS = ("none", "exponencial")
HALF_LIFE_CHOICES = (26, 52, 104, 208)   # vida media en semanas

# Compresión de la matriz de diseño
COMPONENT_CHOICES = (0, 4, 8, 16)        # 0 = sin comprimir

# Modelos estadísticos
SEASON_STAT = 13                          # orden estacional de ETS y SARIMA (trimestre = 13 semanas)
EXOG = ["n_business_days", "trm"]         # exógenas de la matriz de características

# Prophet
HOLIDAY_YEARS = range(2015, 2028)   # rango cubierto por el calendario de festivos

# Aprendizaje profundo
INPUT_SIZE = 52      # ventana deslizante que ve la red, en semanas
MAX_STEPS = 500      # pasos de entrenamiento como máximo
VAL_SIZE = 26        # semanas finales del entrenamiento reservadas para early stopping
PATIENCE = 10        # comprobaciones sin mejora antes de detener
CHECK_STEPS = 25     # cada cuántos pasos se evalúa la validación

# MLflow
EXPERIMENT = "demand-forecast-weekly"
TRACKING_URI = env.MLFLOW_TRACKING_URI

# Rutas
CLEAN_DIR = env.CLEAN_DATA_DIR
FEATURES_DIR = env.FEATURES_DIR
MODELS_DIR = env.MODELS_DIR
