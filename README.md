# CIFAKE-based AI-vs-Real Detector

A lightweight, robust AI-vs-Real image detector using the CIFAKE dataset. This project uses OpenAI Vision embeddings for feature extraction and trains small classifiers (Logistic Regression, XGBoost, optional MLP) for binary classification of real vs. AI-generated images.

## Project Overview

This detector is optimized for Mac M4 with CPU-friendly training options and optional MPS acceleration for PyTorch components. The system includes:

- OpenAI Vision API integration for feature extraction with intelligent caching
- Multiple baseline models (Logistic Regression, XGBoost, optional MLP)
- Comprehensive evaluation with robustness testing
- Interactive Streamlit UI for local inference and inspection
- Reproducible experiments with full logging

## Dataset

The CIFAKE dataset should be organized as:
```
CIFAKE/
  train/
    REAL/
    FAKE/
  test/
    REAL/
    FAKE/
```

The dataset is automatically linked to `data/raw/` during setup.

## Quick Start

### 1. Setup Environment

```bash
bash scripts/setup_env.sh
```

This will:
- Create a virtual environment
- Install all dependencies
- Validate OpenAI API configuration

### 2. Extract Embeddings

```bash
python scripts/run_extract_embeddings.py --data-dir data/raw --out data/processed
```

This extracts OpenAI Vision embeddings for all images, caches them to disk, and produces `features.npy` and `labels.npy` files.

### 3. Train Models

```bash
bash scripts/run_train.sh
```

Trains three baseline models (Logistic Regression, XGBoost, optional MLP) with 5-fold cross-validation and saves best models to `models/`.

### 4. Run Streamlit UI

```bash
bash scripts/run_streamlit.sh
```

Launches the interactive UI for:
- Single image inference
- Prediction confidence scores
- Nearest neighbor explanations
- Robustness testing (JPEG compression, blur, resize)

### 5. Evaluate Robustness

```bash
bash scripts/evaluate_robustness.sh
```

Runs perturbation tests on the test set and generates robustness reports.

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── .env.example
├── data/
│   ├── raw/          # Symlink to CIFAKE dataset
│   └── processed/    # Extracted features and labels
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_embedding_extraction.ipynb
│   └── 03_model_training.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── openai_client.py
│   ├── features.py
│   ├── models/
│   │   ├── trainer.py
│   │   ├── persistence.py
│   │   ├── eval.py
│   │   └── augmentations.py
│   ├── streamlit_app.py
│   └── utils.py
├── scripts/
│   ├── setup_env.sh
│   ├── run_extract_embeddings.py
│   ├── run_train.sh
│   ├── run_streamlit.sh
│   └── evaluate_robustness.sh
├── logs/              # Training logs and experiment summaries
├── models/            # Saved model artifacts
└── tests/             # Unit tests

```

## Experiment Results

### Dataset Statistics

- Training set: ~80,000 images (REAL + FAKE)
- Test set: ~20,000 images (REAL + FAKE)

### Model Configurations

See `logs/experiment_summary.json` after training for detailed hyperparameters and metrics.

### Primary Metrics

Results are logged in `logs/training_metrics.csv` and include:
- Accuracy
- Precision
- Recall
- F1 Score
- AUC-ROC

### Robustness Results

Robustness reports are saved in `logs/robustness_reports/` with performance breakdowns for:
- JPEG compression (quality 90, 70, 50)
- Gaussian blur (radius 1, 2, 3)
- Resize and upsample
- Center cropping

## Performance Notes

- Embedding extraction: ~1-2 seconds per image (first time), <0.01s from cache
- Model inference: <10ms per image
- Training time: ~5-15 minutes depending on model (CPU)

## Requirements

- Python 3.11+ (or 3.10+)
- OpenAI API key
- ~20GB RAM recommended
- Mac M4 optimized (MPS support for optional PyTorch components)

## Security

Never commit your `.env` file. The `.env.example` file shows the required format. Your API key is loaded from environment variables at runtime.

## License

See LICENSE file for details.

## Citation

If using this code, please cite the CIFAKE dataset paper and OpenAI Vision API documentation.

