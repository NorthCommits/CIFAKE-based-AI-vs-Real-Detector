"""
Unit tests for model training and evaluation.
"""

import pytest
import numpy as np
from src.models.trainer import ModelTrainer
from src.models.eval import compute_metrics
from src.models.persistence import save_model, load_model
from pathlib import Path
import tempfile


def test_compute_metrics():
    """Test metric computation."""
    y_true = np.array([0, 1, 0, 1, 0])
    y_pred = np.array([0, 1, 0, 0, 1])
    y_proba = np.array([0.1, 0.9, 0.2, 0.4, 0.6])
    
    metrics = compute_metrics(y_true, y_pred, y_proba)
    
    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics
    assert "auc_roc" in metrics


def test_model_persistence():
    """Test model save and load."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    
    # Create dummy model
    X = np.random.randn(100, 10)
    y = np.random.randint(0, 2, 100)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = LogisticRegression()
    model.fit(X_scaled, y)
    
    # Save and load
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "test_model.joblib"
        save_model(model, scaler, model_path)
        
        loaded_model, loaded_scaler, metadata = load_model(model_path)
        
        assert loaded_model is not None
        assert loaded_scaler is not None
        
        # Test prediction
        pred_original = model.predict(X_scaled)
        pred_loaded = loaded_model.predict(loaded_scaler.transform(X))
        
        np.testing.assert_array_equal(pred_original, pred_loaded)

