"""
Model persistence utilities for saving and loading trained models.
"""

import pickle
from pathlib import Path
from typing import Any, Optional
import joblib
import torch

from src.utils import setup_logging

logger = setup_logging()


def save_model(
    model: Any,
    scaler: Optional[Any],
    output_path: Path,
    metadata: Optional[dict] = None,
) -> None:
    """
    Save a trained model and scaler to disk.
    
    Args:
        model: Trained model (scikit-learn, XGBoost, or PyTorch)
        scaler: Fitted StandardScaler (if used)
        output_path: Path to save model file
        metadata: Optional metadata dictionary to save alongside model
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Determine model type and save accordingly
    model_type = type(model).__name__
    
    if isinstance(model, torch.nn.Module):
        # PyTorch model
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_class": model.__class__.__name__,
                "scaler": scaler,
                "metadata": metadata,
            },
            output_path,
        )
        logger.info(f"Saved PyTorch model to {output_path}")
    else:
        # Scikit-learn or XGBoost model
        save_dict = {
            "model": model,
            "scaler": scaler,
            "model_type": model_type,
            "metadata": metadata,
        }
        joblib.dump(save_dict, output_path)
        logger.info(f"Saved {model_type} model to {output_path}")
    
    # Save metadata separately as JSON if provided
    if metadata:
        import json
        metadata_path = output_path.with_suffix(".json")
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)


def load_model(
    model_path: Path,
    model_class: Optional[Any] = None,
) -> tuple[Any, Optional[Any], Optional[dict]]:
    """
    Load a trained model and scaler from disk.
    
    Args:
        model_path: Path to saved model file
        model_class: Optional model class for PyTorch models (required for torch.load)
    
    Returns:
        Tuple of (model, scaler, metadata)
    """
    model_path = Path(model_path)
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    # Try loading as PyTorch model first
    try:
        checkpoint = torch.load(model_path, map_location="cpu")
        if "model_state_dict" in checkpoint:
            if model_class is None:
                raise ValueError(
                    "model_class must be provided for PyTorch models"
                )
            model = model_class()
            model.load_state_dict(checkpoint["model_state_dict"])
            scaler = checkpoint.get("scaler")
            metadata = checkpoint.get("metadata")
            logger.info(f"Loaded PyTorch model from {model_path}")
            return model, scaler, metadata
    except Exception:
        pass
    
    # Load as joblib file (scikit-learn/XGBoost)
    try:
        save_dict = joblib.load(model_path)
        model = save_dict["model"]
        scaler = save_dict.get("scaler")
        metadata = save_dict.get("metadata")
        logger.info(f"Loaded {save_dict.get('model_type', 'unknown')} model from {model_path}")
        return model, scaler, metadata
    except Exception as e:
        raise ValueError(f"Error loading model from {model_path}: {e}")


def save_scaler(scaler: Any, output_path: Path) -> None:
    """
    Save a scaler separately.
    
    Args:
        scaler: Fitted StandardScaler
        output_path: Path to save scaler
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, output_path)
    logger.info(f"Saved scaler to {output_path}")


def load_scaler(scaler_path: Path) -> Any:
    """
    Load a scaler from disk.
    
    Args:
        scaler_path: Path to saved scaler file
    
    Returns:
        Loaded scaler
    """
    scaler_path = Path(scaler_path)
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler file not found: {scaler_path}")
    return joblib.load(scaler_path)

