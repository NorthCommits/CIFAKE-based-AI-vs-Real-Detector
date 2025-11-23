"""
Central configuration module for paths, hyperparameters, and settings.
"""

import os
from pathlib import Path
from typing import Dict, Any

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Model and log paths
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# Cache directory for embeddings
EMBEDDING_CACHE_DIR = PROCESSED_DATA_DIR / "embedding_cache"

# Default image size for preprocessing (OpenAI Vision handles resizing, but we can preprocess)
DEFAULT_IMAGE_SIZE = (224, 224)

# Model hyperparameters
MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "logistic_regression": {
        "C": 1.0,
        "penalty": "l2",
        "solver": "saga",
        "max_iter": 1000,
        "random_state": 42,
    },
    "xgboost": {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "eval_metric": "logloss",
    },
    "mlp": {
        "hidden_size": 256,
        "dropout": 0.3,
        "learning_rate": 0.001,
        "batch_size": 64,
        "epochs": 50,
        "early_stopping_patience": 5,
        "random_state": 42,
    },
}

# Cross-validation settings
CV_FOLDS = 5
CV_RANDOM_STATE = 42

# OpenAI API settings
OPENAI_MODEL = "gpt-4o"  # Using vision-capable model
OPENAI_EMBEDDING_DIM = 1280  # Approximate dimension for vision embeddings
OPENAI_MAX_RETRIES = 5  # Increased retries for better reliability
OPENAI_RETRY_DELAY = 1.0  # Initial delay in seconds
OPENAI_BATCH_SIZE = 10  # Number of images to process in parallel (respect rate limits)
OPENAI_NUM_WORKERS = 3  # ThreadPoolExecutor workers (3 is optimal, max 4 for Vision API)
OPENAI_RATE_LIMIT_MIN = 0.05  # Minimum sleep between API calls (seconds)
OPENAI_RATE_LIMIT_MAX = 0.15  # Maximum sleep between API calls (seconds)

# Robustness test parameters
ROBUSTNESS_TESTS = {
    "jpeg_quality": [90, 70, 50],
    "blur_radius": [1, 2, 3],
    "resize_factors": [0.5, 0.75, 1.5, 2.0],
}

# Logging configuration
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_FILE = LOGS_DIR / "detector.log"

# Reproducibility
RANDOM_SEED = 42

# Streamlit settings
STREAMLIT_PORT = 8501
STREAMLIT_HOST = "localhost"

# Create necessary directories
for directory in [PROCESSED_DATA_DIR, MODELS_DIR, LOGS_DIR, EMBEDDING_CACHE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

