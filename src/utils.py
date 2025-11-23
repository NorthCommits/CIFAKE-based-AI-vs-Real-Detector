"""
Utility functions for logging, seeding, and helpers.
"""

import logging
import random
import sys
from pathlib import Path
from typing import Optional
import numpy as np
import torch

from src.config import LOGS_DIR, LOG_LEVEL, LOG_FORMAT, LOG_FILE, RANDOM_SEED


def setup_logging(log_file: Optional[Path] = None, level: str = LOG_LEVEL) -> logging.Logger:
    """
    Set up logging configuration with file and console handlers.
    
    Args:
        log_file: Path to log file. If None, uses default from config.
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    
    Returns:
        Configured logger instance
    """
    if log_file is None:
        log_file = LOG_FILE
    
    # Create logs directory if it doesn't exist
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Configure root logger
    logger = logging.getLogger("cifake_detector")
    logger.setLevel(getattr(logging, level.upper()))
    
    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()
    
    # File handler with rotation
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(getattr(logging, level.upper()))
    file_formatter = logging.Formatter(LOG_FORMAT)
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, level.upper()))
    console_formatter = logging.Formatter(LOG_FORMAT)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    return logger


def set_seed(seed: int = RANDOM_SEED) -> None:
    """
    Set random seeds for reproducibility across numpy, random, and PyTorch.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        # MPS doesn't have manual seed, but we can set deterministic behavior
        torch.use_deterministic_algorithms(False)  # MPS doesn't support full determinism
    
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """
    Get the best available device (MPS for Mac, CUDA if available, else CPU).
    
    Returns:
        torch.device instance
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def format_time(seconds: float) -> str:
    """
    Format time in seconds to human-readable string.
    
    Args:
        seconds: Time in seconds
    
    Returns:
        Formatted time string (e.g., "1h 23m 45s")
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.1f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}h {minutes}m {secs:.1f}s"


def save_experiment_summary(
    config: dict,
    metrics: dict,
    output_path: Path,
) -> None:
    """
    Save experiment summary as JSON.
    
    Args:
        config: Model configuration and hyperparameters
        metrics: Evaluation metrics
        output_path: Path to save JSON file
    """
    import json
    from datetime import datetime
    
    summary = {
        "timestamp": datetime.now().isoformat(),
        "config": config,
        "metrics": metrics,
    }
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)


def compute_file_hash(file_path: Path) -> str:
    """
    Compute SHA256 hash of file contents for caching.
    
    Args:
        file_path: Path to file
    
    Returns:
        SHA256 hash as hex string
    """
    import hashlib
    
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

