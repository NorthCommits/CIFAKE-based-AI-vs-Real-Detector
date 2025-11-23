"""
Unit tests for data loader.
"""

import pytest
from pathlib import Path
from src.data_loader import CIFAKEDataLoader
from src.config import RAW_DATA_DIR


def test_data_loader_initialization():
    """Test data loader initialization."""
    data_loader = CIFAKEDataLoader(RAW_DATA_DIR)
    assert data_loader.data_dir == Path(RAW_DATA_DIR)
    assert data_loader.seed == 42


def test_load_dataset():
    """Test loading dataset."""
    data_loader = CIFAKEDataLoader(RAW_DATA_DIR)
    
    # Test with limit
    file_paths, labels = data_loader.load_dataset("train", limit=10)
    
    assert len(file_paths) == 10
    assert len(labels) == 10
    assert all(label in [0, 1] for label in labels)


def test_get_statistics():
    """Test getting dataset statistics."""
    data_loader = CIFAKEDataLoader(RAW_DATA_DIR)
    stats = data_loader.get_statistics("train")
    
    assert "total_images" in stats
    assert "real_count" in stats
    assert "fake_count" in stats
    assert stats["total_images"] == stats["real_count"] + stats["fake_count"]


def test_load_image():
    """Test loading a single image."""
    data_loader = CIFAKEDataLoader(RAW_DATA_DIR)
    file_paths, _ = data_loader.load_dataset("train", limit=1)
    
    if len(file_paths) > 0:
        image = data_loader.load_image(file_paths[0])
        assert image is not None
        assert image.mode == "RGB"

