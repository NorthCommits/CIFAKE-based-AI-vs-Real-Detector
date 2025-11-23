#!/bin/bash

set -e

echo "Training CIFAKE AI-vs-Real Detector models..."

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_ROOT"

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Check if features exist
if [ ! -f "data/processed/train_features.npy" ] || [ ! -f "data/processed/train_labels.npy" ]; then
    echo "Error: Training features not found. Please run feature extraction first:"
    echo "  python scripts/run_extract_embeddings.py --data-dir data/raw --out data/processed"
    exit 1
fi

if [ ! -f "data/processed/test_features.npy" ] || [ ! -f "data/processed/test_labels.npy" ]; then
    echo "Error: Test features not found. Please run feature extraction first:"
    echo "  python scripts/run_extract_embeddings.py --data-dir data/raw --out data/processed"
    exit 1
fi

# Run Python training script
python scripts/run_train.py --model all

echo ""
echo "Training complete! Models saved to models/ directory"
echo "Evaluation reports saved to logs/reports/ directory"

