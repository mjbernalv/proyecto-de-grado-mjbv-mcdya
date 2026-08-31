"""
Module that is the central access point for environment configuration.
"""
from dotenv import load_dotenv
from pathlib import Path
import os

# src/config/env.py -> src/config -> src -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

ENDPOINT_URL = os.environ.get("ENDPOINT_URL")
BEARER_TOKEN = os.environ.get("BEARER_TOKEN")
NIT = os.environ.get("NIT")

# Raw downloads live in `data/` at the project root, outside `notebooks/` and `src/`.
RAW_DATA_DIR = Path(os.environ.get("RAW_DATA_DIR", PROJECT_ROOT / "data" / "raw"))
REQUEST_TIMEOUT = int(os.environ.get("REQUEST_TIMEOUT", "180"))

# Cleaned data lives in `data/` at the project root, outside `notebooks/` and `src/`.
CLEAN_DATA_DIR = Path(os.environ.get("CLEAN_DATA_DIR", PROJECT_ROOT / "data" / "clean"))

# Feature matrix, dictionary and scaling statistics written by the feature-engineering notebook.
FEATURES_DIR = Path(os.environ.get("FEATURES_DIR", PROJECT_ROOT / "data" / "features"))

# Exogenous series (TRM downloaded automatically; IPC/EMM/ICC provided manually).
EXTERNAL_DIR = Path(os.environ.get("EXTERNAL_DIR", PROJECT_ROOT / "data" / "external"))

# Modelling artefacts: frozen estimators, Optuna storage and MLflow artefacts.
MODELS_DIR = Path(os.environ.get("MODELS_DIR", PROJECT_ROOT / "models"))
OPTUNA_STORAGE = os.environ.get("OPTUNA_STORAGE", f"sqlite:///{MODELS_DIR / 'optuna' / 'studies.db'}")

# MLflow uses a SQLite backend so runs stay queryable and comparable across sessions.
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlruns.db'}")
MLFLOW_ARTIFACTS_DIR = Path(os.environ.get("MLFLOW_ARTIFACTS_DIR", MODELS_DIR / "mlartifacts"))