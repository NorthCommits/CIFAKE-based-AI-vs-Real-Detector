"""
Unit tests for utility functions.
"""

import pytest
from src.utils import format_time, compute_file_hash
from pathlib import Path
import tempfile


def test_format_time():
    """Test time formatting."""
    assert format_time(30.5) == "30.50s"
    assert format_time(90) == "1m 30.0s"
    assert format_time(3665) == "1h 1m 5.0s"


def test_compute_file_hash():
    """Test file hash computation."""
    with tempfile.NamedTemporaryFile(mode="w", delete=False) as f:
        f.write("test content")
        temp_path = Path(f.name)
    
    try:
        hash1 = compute_file_hash(temp_path)
        hash2 = compute_file_hash(temp_path)
        
        assert hash1 == hash2  # Same file should produce same hash
        assert len(hash1) == 64  # SHA256 produces 64-char hex string
    finally:
        temp_path.unlink()

