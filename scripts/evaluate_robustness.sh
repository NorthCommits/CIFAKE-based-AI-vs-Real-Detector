#!/bin/bash

set -e

echo "Evaluating model robustness on perturbed test images..."

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_ROOT"

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Check if features and models exist
if [ ! -f "data/processed/test_features.npy" ]; then
    echo "Error: Test features not found. Please run feature extraction first."
    exit 1
fi

# Create output directory
mkdir -p logs/robustness_reports

# Run robustness evaluation
python -c "
import sys
from pathlib import Path
sys.path.insert(0, str(Path('.').absolute()))

from src.config import PROCESSED_DATA_DIR, MODELS_DIR, LOGS_DIR, ROBUSTNESS_TESTS
from src.models.persistence import load_model
from src.models.eval import compute_metrics, generate_evaluation_report
from src.models.augmentations import (
    apply_jpeg_compression,
    apply_gaussian_blur,
    apply_resize,
    apply_center_crop,
)
from src.data_loader import CIFAKEDataLoader
from src.openai_client import OpenAIVisionClient
from src.features import FeatureExtractor
from src.utils import setup_logging
import numpy as np
from PIL import Image
from tqdm import tqdm
import pandas as pd

logger = setup_logging()

# Load test data
logger.info('Loading test data...')
data_loader = CIFAKEDataLoader(Path('data/raw'))
test_paths, test_labels = data_loader.load_dataset('test', limit=100)  # Limit for speed

# Load model (use first available)
model_files = list(MODELS_DIR.glob('*_final.*'))
if not model_files:
    logger.error('No trained models found. Please train a model first.')
    sys.exit(1)

model_path = model_files[0]
model_type = model_path.stem.replace('_final', '')

logger.info(f'Loading model: {model_type}')

if model_type == 'mlp':
    from src.models.trainer import SimpleMLP
    model, scaler, metadata = load_model(model_path, model_class=SimpleMLP)
else:
    model, scaler, metadata = load_model(model_path)

# Initialize feature extractor
openai_client = OpenAIVisionClient()
feature_extractor = FeatureExtractor(openai_client)

# Load test features
test_features, _ = feature_extractor.load_features(PROCESSED_DATA_DIR, 'test')

# Evaluate on original test set
logger.info('Evaluating on original test set...')
X_test_scaled = scaler.transform(test_features[:len(test_paths)])

if model_type == 'mlp':
    import torch
    from src.utils import get_device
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

original_metrics = compute_metrics(test_labels[:len(test_paths)], test_pred, test_proba)
logger.info(f'Original test accuracy: {original_metrics[\"accuracy\"]:.4f}')

# Robustness tests
results = []

# JPEG compression
logger.info('Testing JPEG compression...')
for quality in ROBUSTNESS_TESTS['jpeg_quality']:
    perturbed_features = []
    for path in tqdm(test_paths[:100], desc=f'JPEG Q{quality}'):
        img = Image.open(path).convert('RGB')
        perturbed = apply_jpeg_compression(img, quality)
        embedding, _ = feature_extractor.extract_embedding(perturbed, use_cache=False)
        perturbed_features.append(embedding)
    
    X_pert = scaler.transform(np.array(perturbed_features))
    
    if model_type == 'mlp':
        with torch.no_grad():
            X_pert_tensor = torch.FloatTensor(X_pert).to(device)
            outputs = model(X_pert_tensor)
            proba = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            pred = (proba > 0.5).astype(int)
    else:
        pred = model.predict(X_pert)
        proba = model.predict_proba(X_pert)[:, 1]
    
    metrics = compute_metrics(test_labels[:100], pred, proba)
    results.append({
        'Perturbation': f'JPEG Q{quality}',
        'Accuracy': metrics['accuracy'],
        'F1': metrics['f1'],
        'AUC': metrics.get('auc_roc', 0.0),
    })

# Gaussian blur
logger.info('Testing Gaussian blur...')
for radius in ROBUSTNESS_TESTS['blur_radius']:
    perturbed_features = []
    for path in tqdm(test_paths[:100], desc=f'Blur R{radius}'):
        img = Image.open(path).convert('RGB')
        perturbed = apply_gaussian_blur(img, radius)
        embedding, _ = feature_extractor.extract_embedding(perturbed, use_cache=False)
        perturbed_features.append(embedding)
    
    X_pert = scaler.transform(np.array(perturbed_features))
    
    if model_type == 'mlp':
        with torch.no_grad():
            X_pert_tensor = torch.FloatTensor(X_pert).to(device)
            outputs = model(X_pert_tensor)
            proba = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            pred = (proba > 0.5).astype(int)
    else:
        pred = model.predict(X_pert)
        proba = model.predict_proba(X_pert)[:, 1]
    
    metrics = compute_metrics(test_labels[:100], pred, proba)
    results.append({
        'Perturbation': f'Blur R{radius}',
        'Accuracy': metrics['accuracy'],
        'F1': metrics['f1'],
        'AUC': metrics.get('auc_roc', 0.0),
    })

# Save results
results_df = pd.DataFrame(results)
results_df.to_csv(LOGS_DIR / 'robustness_reports' / 'robustness_results.csv', index=False)

logger.info('Robustness evaluation complete!')
logger.info(f'Results saved to {LOGS_DIR / \"robustness_reports\" / \"robustness_results.csv\"}')
print(results_df.to_string())
"

echo ""
echo "Robustness evaluation complete! Results saved to logs/robustness_reports/"

