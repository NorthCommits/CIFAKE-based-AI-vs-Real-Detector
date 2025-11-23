#!/usr/bin/env python3
"""
CLI script to train models on CIFAKE dataset.
"""

import argparse
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(Path(__file__).parent.parent / ".env")

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import PROCESSED_DATA_DIR, MODELS_DIR, LOGS_DIR
from src.models.trainer import ModelTrainer
from src.features import FeatureExtractor
from src.utils import setup_logging, set_seed

logger = setup_logging()


def main():
    parser = argparse.ArgumentParser(description="Train models on CIFAKE dataset")
    parser.add_argument(
        "--model",
        type=str,
        choices=["logistic_regression", "xgboost", "mlp", "all"],
        default="all",
        help="Model type to train",
    )
    parser.add_argument(
        "--features-dir",
        type=str,
        default=str(PROCESSED_DATA_DIR),
        help="Directory containing extracted features",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(MODELS_DIR),
        help="Directory to save trained models",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    
    args = parser.parse_args()
    
    set_seed(args.seed)
    
    # Load features
    logger.info("Loading features...")
    extractor = FeatureExtractor(None)  # No OpenAI client needed for loading
    
    try:
        X_train, y_train = extractor.load_features(
            Path(args.features_dir), split="train"
        )
        X_test, y_test = extractor.load_features(Path(args.features_dir), split="test")
        logger.info(f"Loaded {len(X_train)} training samples and {len(X_test)} test samples")
    except FileNotFoundError as e:
        logger.error(f"Features not found: {e}")
        logger.error("Please run feature extraction first:")
        logger.error("  python scripts/run_extract_embeddings.py --data-dir data/raw --out data/processed")
        sys.exit(1)
    
    # Determine which models to train
    models_to_train = []
    if args.model == "all":
        models_to_train = ["logistic_regression", "xgboost", "mlp"]
    else:
        models_to_train = [args.model]
    
    # Train models
    for model_type in models_to_train:
        logger.info(f"\n{'='*60}")
        logger.info(f"Training {model_type}")
        logger.info(f"{'='*60}\n")
        
        try:
            trainer = ModelTrainer(random_seed=args.seed)
            
            # Train with cross-validation
            model, cv_results, cv_metrics = trainer.train_with_cv(
                X_train, y_train, model_type=model_type
            )
            
            # Save CV results
            cv_results_path = LOGS_DIR / f"{model_type}_cv_results.csv"
            cv_results.to_csv(cv_results_path, index=False)
            logger.info(f"Saved CV results to {cv_results_path}")
            
            # Train final model on full training set
            output_dir = Path(args.output_dir)
            final_model, test_metrics = trainer.train_final_model(
                X_train,
                y_train,
                X_test,
                y_test,
                model_type=model_type,
                output_dir=output_dir,
            )
            
            logger.info(f"\n{model_type} - Test Metrics:")
            for metric, value in test_metrics.items():
                logger.info(f"  {metric}: {value:.4f}")
            
        except Exception as e:
            logger.error(f"Error training {model_type}: {e}")
            if model_type == "mlp":
                logger.warning("MLP training failed. This may be due to PyTorch/MPS issues.")
                logger.warning("Continuing with other models...")
            else:
                raise
    
    logger.info("\n" + "="*60)
    logger.info("Training complete!")
    logger.info("="*60)


if __name__ == "__main__":
    main()

