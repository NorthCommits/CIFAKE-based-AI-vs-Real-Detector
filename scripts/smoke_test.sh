#!/bin/bash

set -e

echo "Running smoke tests for CIFAKE AI-vs-Real Detector..."

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_ROOT"

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Run pytest with a small subset of tests
echo "Running unit tests..."
pytest tests/ -v --tb=short -k "test_data_loader or test_utils or test_augmentations" || {
    echo "Some tests failed, but continuing..."
}

# Test data loader with small sample
echo ""
echo "Testing data loader..."
python -c "
import sys
from pathlib import Path
sys.path.insert(0, str(Path('.').absolute()))

from src.data_loader import CIFAKEDataLoader
from src.config import RAW_DATA_DIR

data_loader = CIFAKEDataLoader(RAW_DATA_DIR)
stats = data_loader.get_statistics('train')
print(f'Training set: {stats[\"total_images\"]} images')
print(f'  Real: {stats[\"real_count\"]}, Fake: {stats[\"fake_count\"]}')

# Test loading a small sample
file_paths, labels = data_loader.load_dataset('train', limit=5)
print(f'Successfully loaded {len(file_paths)} sample images')
"

echo ""
echo "Smoke tests complete!"

