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