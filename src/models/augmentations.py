"""
Image augmentation functions for robustness testing.
"""

import numpy as np
from PIL import Image
import cv2
from typing import List, Tuple

from src.config import ROBUSTNESS_TESTS


def apply_jpeg_compression(
    image: Image.Image,
    quality: int = 90,
) -> Image.Image:
    """
    Apply JPEG compression to an image.
    
    Args:
        image: PIL Image object
        quality: JPEG quality (1-100, lower = more compression)
    
    Returns:
        Compressed PIL Image
    """
    import io
    
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=quality)
    output.seek(0)
    return Image.open(output).convert("RGB")


def apply_gaussian_blur(
    image: Image.Image,
    radius: int = 1,
) -> Image.Image:
    """
    Apply Gaussian blur to an image.
    
    Args:
        image: PIL Image object
        radius: Blur radius (kernel size = 2*radius + 1)
    
    Returns:
        Blurred PIL Image
    """
    img_array = np.array(image)
    kernel_size = 2 * radius + 1
    blurred = cv2.GaussianBlur(img_array, (kernel_size, kernel_size), 0)
    return Image.fromarray(blurred)


def apply_resize(
    image: Image.Image,
    factor: float = 0.5,
) -> Image.Image:
    """
    Resize image by a factor and then upsample back to original size.
    
    Args:
        image: PIL Image object
        factor: Resize factor (0.5 = half size, 2.0 = double size)
    
    Returns:
        Resized and upsampled PIL Image
    """
    original_size = image.size
    new_size = (int(original_size[0] * factor), int(original_size[1] * factor))
    
    # Downsample
    resized = image.resize(new_size, Image.Resampling.LANCZOS)
    
    # Upsample back to original size
    upsampled = resized.resize(original_size, Image.Resampling.LANCZOS)
    
    return upsampled


def apply_center_crop(
    image: Image.Image,
    crop_ratio: float = 0.8,
) -> Image.Image:
    """
    Apply center crop to an image.
    
    Args:
        image: PIL Image object
        crop_ratio: Ratio of original size to keep (0.8 = keep 80% of image)
    
    Returns:
        Center-cropped PIL Image
    """
    width, height = image.size
    new_width = int(width * crop_ratio)
    new_height = int(height * crop_ratio)
    
    left = (width - new_width) // 2
    top = (height - new_height) // 2
    right = left + new_width
    bottom = top + new_height
    
    cropped = image.crop((left, top, right, bottom))
    
    # Resize back to original size
    return cropped.resize((width, height), Image.Resampling.LANCZOS)


def apply_all_robustness_tests(image: Image.Image) -> List[Tuple[str, Image.Image]]:
    """
    Apply all robustness test augmentations to an image.
    
    Args:
        image: PIL Image object
    
    Returns:
        List of tuples (test_name, augmented_image)
    """
    augmented_images = []
    
    # JPEG compression tests
    for quality in ROBUSTNESS_TESTS["jpeg_quality"]:
        compressed = apply_jpeg_compression(image, quality)
        augmented_images.append((f"jpeg_q{quality}", compressed))
    
    # Gaussian blur tests
    for radius in ROBUSTNESS_TESTS["blur_radius"]:
        blurred = apply_gaussian_blur(image, radius)
        augmented_images.append((f"blur_r{radius}", blurred))
    
    # Resize tests
    for factor in ROBUSTNESS_TESTS["resize_factors"]:
        resized = apply_resize(image, factor)
        augmented_images.append((f"resize_f{factor}", resized))
    
    # Center crop
    cropped = apply_center_crop(image, crop_ratio=0.8)
    augmented_images.append(("center_crop_0.8", cropped))
    
    return augmented_images

