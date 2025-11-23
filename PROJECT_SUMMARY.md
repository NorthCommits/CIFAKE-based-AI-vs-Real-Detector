# Project Summary

## Overview

This project implements a complete AI-vs-Real image detector using the CIFAKE dataset with OpenAI Vision embeddings and multiple classifier models. The system is optimized for Mac M4 with CPU-friendly training and optional MPS acceleration.

## Project Structure

```
.
├── README.md                 # Main project documentation
├── QUICKSTART.md             # Quick start guide
├── requirements.txt          # Python dependencies
├── .env                      # Environment variables (API key)
├── .env.example              # Template for environment variables
├── .gitignore                # Git ignore rules
├── pytest.ini                # Pytest configuration
│
├── data/
│   ├── raw/                  # Symlinks to CIFAKE dataset
│   │   ├── train/           # -> ../../CIFAKE/train
│   │   └── test/             # -> ../../CIFAKE/test
│   └── processed/            # Extracted features and labels
│
├── notebooks/                 # Jupyter notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_embedding_extraction.ipynb
│   └── 03_model_training.ipynb
│
├── src/                      # Source code
│   ├── __init__.py
│   ├── config.py             # Configuration and paths
│   ├── data_loader.py        # CIFAKE dataset loader
│   ├── openai_client.py      # OpenAI API wrapper
│   ├── features.py           # Feature extraction pipeline
│   ├── utils.py              # Utility functions
│   ├── streamlit_app.py      # Streamlit UI
│   └── models/
│       ├── trainer.py        # Model training
│       ├── persistence.py    # Model save/load
│       ├── eval.py           # Evaluation metrics
│       └── augmentations.py  # Robustness tests
│
├── scripts/                   # CLI scripts
│   ├── setup_env.sh          # Environment setup
│   ├── run_extract_embeddings.py
│   ├── run_train.sh          # Training wrapper
│   ├── run_train.py          # Training script
│   ├── run_streamlit.sh      # Streamlit launcher
│   ├── evaluate_robustness.sh
│   └── smoke_test.sh         # Quick tests
│
├── tests/                     # Unit tests
│   ├── test_data_loader.py
│   ├── test_models.py
│   ├── test_augmentations.py
│   └── test_utils.py
│
├── logs/                      # Training logs and reports
└── models/                    # Saved model artifacts
```

## Key Features

### 1. Data Loading
- Recursive directory scanning
- Deterministic shuffling with seeds
- Preview mode for development
- Statistics and visualization

### 2. Feature Extraction
- OpenAI Vision API integration
- Intelligent caching by image hash
- Batch processing with rate limiting
- Retry logic with exponential backoff

### 3. Model Training
- **Logistic Regression**: Fast baseline with L2 regularization
- **XGBoost**: Gradient boosting with hyperparameter tuning
- **MLP**: Optional PyTorch neural network (MPS support)
- 5-fold cross-validation
- Comprehensive evaluation metrics

### 4. Evaluation
- Accuracy, Precision, Recall, F1, AUC-ROC
- Confusion matrices
- ROC and Precision-Recall curves
- Robustness testing (JPEG, blur, resize, crop)

### 5. Streamlit UI
- Image upload and classification
- Confidence scores and predictions
- Nearest neighbor explanations
- Perturbation testing
- Admin panel for cache management

## Implementation Notes

### OpenAI Embedding Approach

The current implementation uses a workaround for vision embeddings:
1. Uses OpenAI Vision API to get image description
2. Embeds the description using text-embedding model
3. Uses resulting embedding as image features

This approach works but may not capture all visual features. Future improvements could use:
- Direct vision embedding models (if available)
- Fine-tuned vision encoders
- Multi-modal embeddings

### Mac M4 Optimization

- CPU-friendly scikit-learn and XGBoost by default
- Optional PyTorch with MPS detection
- Memory-efficient batch processing
- Streaming data loading for large datasets

### Caching Strategy

- Embeddings cached by SHA256 hash of image bytes
- Cache stored as `.npy` files in `data/processed/embedding_cache/`
- Automatic cache hit/miss tracking
- Significant speedup on re-runs

## Usage Workflow

1. **Setup**: `bash scripts/setup_env.sh`
2. **Extract Features**: `python scripts/run_extract_embeddings.py --data-dir data/raw --out data/processed`
3. **Train Models**: `bash scripts/run_train.sh`
4. **Run UI**: `bash scripts/run_streamlit.sh`
5. **Evaluate**: `bash scripts/evaluate_robustness.sh`

## Dependencies

Core packages:
- numpy, pandas, pillow
- scikit-learn, xgboost
- openai, requests
- streamlit
- matplotlib, seaborn

Optional:
- torch (for MLP, with MPS support on Mac)

## Testing

- Unit tests for core components
- Smoke tests for quick validation
- Integration tests via notebooks

## Reproducibility

- Deterministic random seeds
- Saved model configurations
- Experiment summaries in JSON
- Version tracking in logs

## Next Steps / Improvements

1. **Better Embeddings**: Use direct vision embedding models when available
2. **Advanced Models**: Add transformer-based classifiers
3. **Active Learning**: Implement uncertainty-based sampling
4. **Deployment**: Add Docker containerization
5. **API**: Create REST API for inference
6. **Monitoring**: Add experiment tracking (MLflow, Weights & Biases)

## License

See LICENSE file (to be added).

## Citation

If using this code, please cite:
- CIFAKE dataset paper
- OpenAI Vision API documentation
- Relevant model papers (XGBoost, etc.)

