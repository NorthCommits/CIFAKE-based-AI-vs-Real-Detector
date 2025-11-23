"""
Model training utilities with cross-validation support.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from src.config import (
    MODEL_CONFIGS,
    CV_FOLDS,
    CV_RANDOM_STATE,
    MODELS_DIR,
    LOGS_DIR,
)
from src.models.persistence import save_model
from src.models.eval import compute_metrics, generate_evaluation_report
from src.utils import setup_logging, set_seed, get_device, save_experiment_summary

logger = setup_logging()


class MLPDataset(Dataset):
    """PyTorch dataset for MLP training."""
    
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class SimpleMLP(nn.Module):
    """Simple multi-layer perceptron for binary classification."""
    
    def __init__(self, input_dim: int, hidden_size: int = 256, dropout: float = 0.3):
        super(SimpleMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size, 2)  # Binary classification
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class ModelTrainer:
    """Trainer for multiple model types with cross-validation."""
    
    def __init__(self, random_seed: int = CV_RANDOM_STATE):
        """
        Initialize trainer.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed
        set_seed(random_seed)
        self.scaler = StandardScaler()
    
    def train_logistic_regression(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Tuple[LogisticRegression, Dict[str, float]]:
        """
        Train logistic regression model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Optional validation features
            y_val: Optional validation labels
        
        Returns:
            Tuple of (trained_model, metrics_dict)
        """
        config = MODEL_CONFIGS["logistic_regression"].copy()
        config["random_state"] = self.random_seed
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        if X_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
        
        # Train model
        model = LogisticRegression(**config)
        model.fit(X_train_scaled, y_train)
        
        # Evaluate
        train_pred = model.predict(X_train_scaled)
        train_proba = model.predict_proba(X_train_scaled)[:, 1]
        metrics = compute_metrics(y_train, train_pred, train_proba)
        
        if X_val is not None and y_val is not None:
            val_pred = model.predict(X_val_scaled)
            val_proba = model.predict_proba(X_val_scaled)[:, 1]
            val_metrics = compute_metrics(y_val, val_pred, val_proba)
            metrics["val_accuracy"] = val_metrics["accuracy"]
            metrics["val_f1"] = val_metrics["f1"]
            metrics["val_auc_roc"] = val_metrics["auc_roc"]
        
        return model, metrics
    
    def train_xgboost(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Tuple[xgb.XGBClassifier, Dict[str, float]]:
        """
        Train XGBoost model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Optional validation features
            y_val: Optional validation labels
        
        Returns:
            Tuple of (trained_model, metrics_dict)
        """
        config = MODEL_CONFIGS["xgboost"].copy()
        config["random_state"] = self.random_seed
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        if X_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
        
        # Train model
        model = xgb.XGBClassifier(**config)
        
        if X_val is not None and y_val is not None:
            model.fit(
                X_train_scaled,
                y_train,
                eval_set=[(X_val_scaled, y_val)],
                verbose=False,
            )
        else:
            model.fit(X_train_scaled, y_train)
        
        # Evaluate
        train_pred = model.predict(X_train_scaled)
        train_proba = model.predict_proba(X_train_scaled)[:, 1]
        metrics = compute_metrics(y_train, train_pred, train_proba)
        
        if X_val is not None and y_val is not None:
            val_pred = model.predict(X_val_scaled)
            val_proba = model.predict_proba(X_val_scaled)[:, 1]
            val_metrics = compute_metrics(y_val, val_pred, val_proba)
            metrics["val_accuracy"] = val_metrics["accuracy"]
            metrics["val_f1"] = val_metrics["f1"]
            metrics["val_auc_roc"] = val_metrics["auc_roc"]
        
        return model, metrics
    
    def train_mlp(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> Tuple[SimpleMLP, Dict[str, float]]:
        """
        Train MLP model using PyTorch.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Optional validation features
            y_val: Optional validation labels
        
        Returns:
            Tuple of (trained_model, metrics_dict)
        """
        config = MODEL_CONFIGS["mlp"].copy()
        device = get_device()
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        if X_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
        
        # Create datasets
        train_dataset = MLPDataset(X_train_scaled, y_train)
        train_loader = DataLoader(
            train_dataset,
            batch_size=config["batch_size"],
            shuffle=True,
        )
        
        # Initialize model
        model = SimpleMLP(
            input_dim=X_train.shape[1],
            hidden_size=config["hidden_size"],
            dropout=config["dropout"],
        ).to(device)
        
        # Training setup
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=config["learning_rate"])
        
        # Early stopping
        best_val_loss = float("inf")
        patience_counter = 0
        best_model_state = None
        
        # Training loop
        for epoch in range(config["epochs"]):
            model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # Validation
            if X_val is not None and y_val is not None:
                model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    val_dataset = MLPDataset(X_val_scaled, y_val)
                    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"])
                    
                    for batch_X, batch_y in val_loader:
                        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                        outputs = model(batch_X)
                        loss = criterion(outputs, batch_y)
                        val_loss += loss.item()
                
                # Early stopping check
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_model_state = model.state_dict().copy()
                else:
                    patience_counter += 1
                    if patience_counter >= config["early_stopping_patience"]:
                        logger.info(f"Early stopping at epoch {epoch + 1}")
                        if best_model_state is not None:
                            model.load_state_dict(best_model_state)
                        break
        
        # Evaluate
        model.eval()
        with torch.no_grad():
            X_train_tensor = torch.FloatTensor(X_train_scaled).to(device)
            train_outputs = model(X_train_tensor)
            train_proba = torch.softmax(train_outputs, dim=1)[:, 1].cpu().numpy()
            train_pred = (train_proba > 0.5).astype(int)
        
        metrics = compute_metrics(y_train, train_pred, train_proba)
        
        if X_val is not None and y_val is not None:
            with torch.no_grad():
                X_val_tensor = torch.FloatTensor(X_val_scaled).to(device)
                val_outputs = model(X_val_tensor)
                val_proba = torch.softmax(val_outputs, dim=1)[:, 1].cpu().numpy()
                val_pred = (val_proba > 0.5).astype(int)
            
            val_metrics = compute_metrics(y_val, val_pred, val_proba)
            metrics["val_accuracy"] = val_metrics["accuracy"]
            metrics["val_f1"] = val_metrics["f1"]
            metrics["val_auc_roc"] = val_metrics["auc_roc"]
        
        return model, metrics
    
    def train_with_cv(
        self,
        X: np.ndarray,
        y: np.ndarray,
        model_type: str = "logistic_regression",
    ) -> Tuple[Any, pd.DataFrame, Dict[str, float]]:
        """
        Train model with k-fold cross-validation.
        
        Args:
            X: Feature matrix
            y: Label vector
            model_type: Type of model ("logistic_regression", "xgboost", "mlp")
        
        Returns:
            Tuple of (best_model, cv_results_df, best_metrics)
        """
        logger.info(f"Training {model_type} with {CV_FOLDS}-fold cross-validation...")
        
        skf = StratifiedKFold(
            n_splits=CV_FOLDS,
            shuffle=True,
            random_state=self.random_seed,
        )
        
        fold_metrics = []
        best_model = None
        best_score = 0.0
        best_scaler = None
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            logger.info(f"Fold {fold + 1}/{CV_FOLDS}")
            
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Create a new scaler for this fold
            fold_scaler = StandardScaler()
            self.scaler = fold_scaler
            
            # Train model
            if model_type == "logistic_regression":
                model, metrics = self.train_logistic_regression(
                    X_train, y_train, X_val, y_val
                )
            elif model_type == "xgboost":
                model, metrics = self.train_xgboost(X_train, y_train, X_val, y_val)
            elif model_type == "mlp":
                model, metrics = self.train_mlp(X_train, y_train, X_val, y_val)
            else:
                raise ValueError(f"Unknown model type: {model_type}")
            
            metrics["fold"] = fold + 1
            fold_metrics.append(metrics)
            
            # Track best model based on validation F1
            val_f1 = metrics.get("val_f1", metrics.get("f1", 0.0))
            if val_f1 > best_score:
                best_score = val_f1
                best_model = model
                best_scaler = self.scaler
        
        # Aggregate results
        cv_results_df = pd.DataFrame(fold_metrics)
        mean_metrics = cv_results_df.mean().to_dict()
        std_metrics = cv_results_df.std().to_dict()
        
        best_metrics = {
            f"mean_{k}": v for k, v in mean_metrics.items() if k != "fold"
        }
        best_metrics.update({
            f"std_{k}": v for k, v in std_metrics.items() if k != "fold"
        })
        
        # Set best scaler
        self.scaler = best_scaler
        
        logger.info(f"Cross-validation complete. Mean F1: {mean_metrics.get('f1', 0):.4f}")
        
        return best_model, cv_results_df, best_metrics
    
    def train_final_model(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_type: str = "logistic_regression",
        output_dir: Optional[Path] = None,
    ) -> Tuple[Any, Dict[str, float]]:
        """
        Train final model on full training set and evaluate on test set.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
            model_type: Type of model
            output_dir: Directory to save model and reports
        
        Returns:
            Tuple of (trained_model, test_metrics)
        """
        logger.info(f"Training final {model_type} model on full training set...")
        
        # Train on full training set
        if model_type == "logistic_regression":
            model, _ = self.train_logistic_regression(X_train, y_train)
        elif model_type == "xgboost":
            model, _ = self.train_xgboost(X_train, y_train)
        elif model_type == "mlp":
            model, _ = self.train_mlp(X_train, y_train)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Evaluate on test set
        X_test_scaled = self.scaler.transform(X_test)
        
        if model_type == "mlp":
            device = get_device()
            model.eval()
            with torch.no_grad():
                X_test_tensor = torch.FloatTensor(X_test_scaled).to(device)
                test_outputs = model(X_test_tensor)
                test_proba = torch.softmax(test_outputs, dim=1)[:, 1].cpu().numpy()
                test_pred = (test_proba > 0.5).astype(int)
        else:
            test_pred = model.predict(X_test_scaled)
            test_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        test_metrics = compute_metrics(y_test, test_pred, test_proba)
        
        # Save model and generate reports
        if output_dir:
            output_dir = Path(output_dir)
            model_path = output_dir / f"{model_type}_final.joblib"
            if model_type == "mlp":
                model_path = output_dir / f"{model_type}_final.pth"
            
            metadata = {
                "model_type": model_type,
                "config": MODEL_CONFIGS[model_type],
                "test_metrics": test_metrics,
            }
            
            save_model(model, self.scaler, model_path, metadata)
            
            # Generate evaluation report
            report_dir = output_dir / "reports"
            generate_evaluation_report(
                y_test,
                test_pred,
                test_proba,
                report_dir,
                model_name=f"{model_type}_final",
            )
        
        logger.info(f"Final model test accuracy: {test_metrics['accuracy']:.4f}")
        
        return model, test_metrics

