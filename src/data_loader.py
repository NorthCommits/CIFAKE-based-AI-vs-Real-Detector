"""
Data loading utilities for CIFAKE dataset.
"""

import random
from pathlib import Path
from typing import List, Tuple, Optional, Iterator
from PIL import Image
import numpy as np

from src.config import DEFAULT_IMAGE_SIZE, RANDOM_SEED
from src.utils import set_seed


class CIFAKEDataLoader:
    """
    Data loader for CIFAKE dataset with deterministic shuffling and preview mode.
    """
    
    def __init__(
        self,
        data_dir: Path,
        image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
        seed: int = RANDOM_SEED,
    ):
        """
        Initialize data loader.
        
        Args:
            data_dir: Root directory containing train/test and REAL/FAKE subdirectories
            image_size: Target image size for preprocessing (width, height)
            seed: Random seed for shuffling
        """
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.seed = seed
        set_seed(seed)
    
    def load_dataset(
        self,
        split: str = "train",
        limit: Optional[int] = None,
        shuffle: bool = True,
    ) -> Tuple[List[Path], np.ndarray]:
        """
        Load file paths and labels for a dataset split.
        
        Args:
            split: Dataset split ("train" or "test")
            limit: Optional limit on number of samples (for preview mode)
            shuffle: Whether to shuffle the data
        
        Returns:
            Tuple of (file_paths, labels) where labels are 0 (real) or 1 (fake)
        """
        split_dir = self.data_dir / split
        
        if not split_dir.exists():
            raise ValueError(f"Split directory not found: {split_dir}")
        
        real_dir = split_dir / "REAL"
        fake_dir = split_dir / "FAKE"
        
        # Collect real images (label 0)
        real_paths = []
        if real_dir.exists():
            real_paths = list(real_dir.glob("*.jpg")) + list(real_dir.glob("*.png"))
            real_paths.sort()  # Deterministic ordering
        
        # Collect fake images (label 1)
        fake_paths = []
        if fake_dir.exists():
            fake_paths = list(fake_dir.glob("*.jpg")) + list(fake_dir.glob("*.png"))
            fake_paths.sort()  # Deterministic ordering
        
        # Create labels
        real_labels = np.zeros(len(real_paths), dtype=np.int32)
        fake_labels = np.ones(len(fake_paths), dtype=np.int32)
        
        # Combine
        all_paths = real_paths + fake_paths
        all_labels = np.concatenate([real_labels, fake_labels])
        
        # Shuffle deterministically
        if shuffle:
            indices = list(range(len(all_paths)))
            random.Random(self.seed).shuffle(indices)
            all_paths = [all_paths[i] for i in indices]
            all_labels = all_labels[indices]
        
        # Apply limit if specified
        if limit is not None and limit > 0:
            all_paths = all_paths[:limit]
            all_labels = all_labels[:limit]
        
        return all_paths, all_labels
    
    def get_statistics(self, split: str = "train") -> dict:
        """
        Get dataset statistics for a split.
        
        Args:
            split: Dataset split ("train" or "test")
        
        Returns:
            Dictionary with counts and statistics
        """
        file_paths, labels = self.load_dataset(split, shuffle=False)
        
        real_count = int(np.sum(labels == 0))
        fake_count = int(np.sum(labels == 1))
        
        return {
            "split": split,
            "total_images": len(file_paths),
            "real_count": real_count,
            "fake_count": fake_count,
            "real_ratio": real_count / len(file_paths) if len(file_paths) > 0 else 0.0,
            "fake_ratio": fake_count / len(file_paths) if len(file_paths) > 0 else 0.0,
        }
    
    def load_image(self, file_path: Path) -> Image.Image:
        """
        Load and preprocess a single image.
        
        Args:
            file_path: Path to image file
        
        Returns:
            PIL Image object
        """
        img = Image.open(file_path).convert("RGB")
        return img
    
    def load_image_array(self, file_path: Path) -> np.ndarray:
        """
        Load image as numpy array.
        
        Args:
            file_path: Path to image file
        
        Returns:
            Numpy array of shape (height, width, channels)
        """
        img = self.load_image(file_path)
        return np.array(img)
    
    def iterate_images(
        self,
        split: str = "train",
        limit: Optional[int] = None,
        shuffle: bool = True,
    ) -> Iterator[Tuple[Path, int, Image.Image]]:
        """
        Iterator over images with file path, label, and PIL Image.
        
        Args:
            split: Dataset split ("train" or "test")
            limit: Optional limit on number of samples
            shuffle: Whether to shuffle the data
        
        Yields:
            Tuple of (file_path, label, image)
        """
        file_paths, labels = self.load_dataset(split, limit=limit, shuffle=shuffle)
        
        for file_path, label in zip(file_paths, labels):
            try:
                image = self.load_image(file_path)
                yield file_path, int(label), image
            except Exception as e:
                print(f"Error loading image {file_path}: {e}")
                continue

