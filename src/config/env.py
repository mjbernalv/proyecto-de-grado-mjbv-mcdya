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
DATA_DIR = Path(os.environ.get("DATA_DIR", PROJECT_ROOT / "data"))
REQUEST_TIMEOUT = int(os.environ.get("REQUEST_TIMEOUT", "180"))

# Raw downloads live in `data/` at the project root, outside `notebooks/` and `src/`.
DATA_DIR = Path(os.environ.get("DATA_DIR", PROJECT_ROOT / "data"))
REQUEST_TIMEOUT = int(os.environ.get("REQUEST_TIMEOUT", "180"))
