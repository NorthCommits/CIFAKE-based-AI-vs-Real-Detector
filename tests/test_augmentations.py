"""
Unit tests for image augmentations.
"""

import pytest
import numpy as np
from PIL import Image
from src.models.augmentations import (
    apply_jpeg_compression,
    apply_gaussian_blur,
    apply_resize,
    apply_center_crop,
)


def test_jpeg_compression():
    """Test JPEG compression."""
    # Create test image
    img = Image.new("RGB", (100, 100), color="red")
    
    compressed = apply_jpeg_compression(img, quality=90)
    
    assert compressed is not None
    assert compressed.size == img.size
    assert compressed.mode == "RGB"


def test_gaussian_blur():
    """Test Gaussian blur."""
    img = Image.new("RGB", (100, 100), color="blue")
    
    blurred = apply_gaussian_blur(img, radius=1)
    
    assert blurred is not None
    assert blurred.size == img.size
    assert blurred.mode == "RGB"


def test_resize():
    """Test resize and upsample."""
    img = Image.new("RGB", (100, 100), color="green")
    
    resized = apply_resize(img, factor=0.5)
    
    assert resized is not None
    assert resized.size == img.size  # Should be upsampled back


def test_center_crop():
    """Test center crop."""
    img = Image.new("RGB", (100, 100), color="yellow")
    
    cropped = apply_center_crop(img, crop_ratio=0.8)
    
    assert cropped is not None
    assert cropped.size == img.size  # Should be resized back

