"""
Feature extraction pipeline with embedding caching.
"""

import time
import threading
from pathlib import Path
from typing import List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from tqdm import tqdm
from PIL import Image

from src.config import EMBEDDING_CACHE_DIR, OPENAI_NUM_WORKERS
from src.data_loader import CIFAKEDataLoader
from src.openai_client import OpenAIVisionClient
from src.utils import setup_logging, compute_file_hash

logger = setup_logging()


class FeatureExtractor:
    """
    Feature extraction pipeline with disk-based caching.
    """
    
    def __init__(
        self,
        openai_client: OpenAIVisionClient,
        cache_dir: Path = EMBEDDING_CACHE_DIR,
        num_workers: int = OPENAI_NUM_WORKERS,
    ):
        """
        Initialize feature extractor.
        
        Args:
            openai_client: OpenAI client instance
            cache_dir: Directory for caching embeddings
            num_workers: Number of worker threads for concurrent API calls (default: 3, max: 4)
        """
        self.client = openai_client
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.num_workers = min(num_workers, 4)  # Cap at 4 for OpenAI Vision API safety
    
    def _get_cache_path(self, file_path: Path) -> Path:
        """
        Get cache file path for an image based on its hash.
        
        Args:
            file_path: Path to image file
        
        Returns:
            Path to cache file
        """
        file_hash = compute_file_hash(file_path)
        return self.cache_dir / f"{file_hash}.npy"
    
    def _load_from_cache(self, cache_path: Path) -> Optional[np.ndarray]:
        """
        Load embedding from cache if it exists.
        
        Args:
            cache_path: Path to cache file
        
        Returns:
            Embedding array if found, None otherwise
        """
        if cache_path.exists():
            try:
                return np.load(cache_path)
            except Exception as e:
                logger.warning(f"Error loading cache file {cache_path}: {e}")
                return None
        return None
    
    def _save_to_cache(self, cache_path: Path, embedding: np.ndarray) -> None:
        """
        Save embedding to cache.
        
        Args:
            cache_path: Path to cache file
            embedding: Embedding array to save
        """
        try:
            np.save(cache_path, embedding)
        except Exception as e:
            logger.warning(f"Error saving cache file {cache_path}: {e}")
    
    def extract_embedding(
        self,
        image: Image.Image,
        file_path: Optional[Path] = None,
        use_cache: bool = True,
    ) -> Tuple[np.ndarray, bool]:
        """
        Extract embedding for an image, using cache if available.
        
        Args:
            image: PIL Image object
            file_path: Optional file path for caching (if None, caching is skipped)
            use_cache: Whether to use cache
        
        Returns:
            Tuple of (embedding, was_cached)
        """
        was_cached = False
        
        if use_cache and file_path is not None:
            cache_path = self._get_cache_path(file_path)
            cached_embedding = self._load_from_cache(cache_path)
            
            if cached_embedding is not None:
                return cached_embedding, True
        
        # Extract embedding from API
        embedding = self.client.get_embedding(image)
        
        # Save to cache
        if use_cache and file_path is not None:
            cache_path = self._get_cache_path(file_path)
            self._save_to_cache(cache_path, embedding)
        
        return embedding, was_cached
    
    def _process_single_image(
        self,
        file_path: Path,
        label: int,
        image: Image.Image,
        use_cache: bool,
    ) -> Tuple[int, np.ndarray, bool]:
        """
        Process a single image to extract embedding.
        This function is called by worker threads.
        
        Args:
            file_path: Path to image file
            label: Image label
            image: PIL Image object
            use_cache: Whether to use cache
        
        Returns:
            Tuple of (label, embedding, was_cached)
        """
        # Check cache first (before any API call)
        was_cached = False
        embedding = None
        
        if use_cache and file_path is not None:
            cache_path = self._get_cache_path(file_path)
            cached_embedding = self._load_from_cache(cache_path)
            
            if cached_embedding is not None:
                embedding = cached_embedding
                was_cached = True
        
        # If not cached, make API call
        if embedding is None:
            embedding = self.client.get_embedding(image)
            was_cached = False
            
            # Save to cache
            if use_cache and file_path is not None:
                cache_path = self._get_cache_path(file_path)
                self._save_to_cache(cache_path, embedding)
        
        return label, embedding, was_cached
    
    def extract_features_dataset(
        self,
        data_loader: CIFAKEDataLoader,
        split: str = "train",
        limit: Optional[int] = None,
        use_cache: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, dict]:
        """
        Extract features for an entire dataset split using ThreadPoolExecutor.
        
        Args:
            data_loader: CIFAKEDataLoader instance
            split: Dataset split ("train" or "test")
            limit: Optional limit on number of samples
            use_cache: Whether to use cache
        
        Returns:
            Tuple of (features, labels, stats) where:
            - features: N x D numpy array
            - labels: N numpy array
            - stats: Dictionary with extraction statistics
        """
        logger.info(
            f"Extracting features for {split} split (limit={limit}, workers={self.num_workers})..."
        )
        
        file_paths, labels = data_loader.load_dataset(split, limit=limit, shuffle=False)
        
        # Prepare image data
        image_data = []
        for file_path, label, image in data_loader.iterate_images(
            split, limit=limit, shuffle=False
        ):
            image_data.append((file_path, label, image))
        
        # Thread-safe counters
        cache_hits = 0
        cache_misses = 0
        lock = threading.Lock()
        
        # Results dictionary to maintain order
        results = {}
        start_time = time.time()
        
        # Use ThreadPoolExecutor for concurrent processing
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            # Submit all tasks
            future_to_index = {}
            for idx, (file_path, label, image) in enumerate(image_data):
                future = executor.submit(
                    self._process_single_image,
                    file_path,
                    label,
                    image,
                    use_cache,
                )
                future_to_index[future] = idx
            
            # Process completed tasks with tqdm
            with tqdm(
                total=len(image_data),
                desc=f"Extracting embeddings ({split})",
            ) as pbar:
                for future in as_completed(future_to_index):
                    idx = future_to_index[future]
                    try:
                        label, embedding, was_cached = future.result()
                        results[idx] = (label, embedding)
                        
                        # Update counters (thread-safe)
                        with lock:
                            if was_cached:
                                cache_hits += 1
                            else:
                                cache_misses += 1
                        
                        # Update progress bar
                        pbar.update(1)
                    except Exception as e:
                        logger.error(f"Error processing image at index {idx}: {e}")
                        pbar.update(1)
        
        # Reconstruct features and labels in correct order
        sorted_indices = sorted(results.keys())
        features = np.array([results[idx][1] for idx in sorted_indices])
        labels = np.array([results[idx][0] for idx in sorted_indices])
        
        elapsed_time = time.time() - start_time
        
        stats = {
            "split": split,
            "num_samples": len(features),
            "embedding_dim": features.shape[1] if len(features) > 0 else 0,
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "cache_hit_rate": cache_hits / len(features) if len(features) > 0 else 0.0,
            "total_time": elapsed_time,
            "avg_time_per_image": elapsed_time / len(features) if len(features) > 0 else 0.0,
            "api_calls": cache_misses,
            "num_workers": self.num_workers,
        }
        
        logger.info(
            f"Feature extraction complete: {len(features)} samples, "
            f"{cache_hits} cache hits, {cache_misses} API calls, "
            f"{elapsed_time:.2f}s total ({self.num_workers} workers)"
        )
        
        return features, labels, stats
    
    def save_features(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        output_dir: Path,
        split: str = "train",
    ) -> None:
        """
        Save features and labels to disk.
        
        Args:
            features: N x D feature array
            labels: N label array
            output_dir: Directory to save files
            split: Dataset split name
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        features_path = output_dir / f"{split}_features.npy"
        labels_path = output_dir / f"{split}_labels.npy"
        
        np.save(features_path, features)
        np.save(labels_path, labels)
        
        logger.info(f"Saved features to {features_path} ({features.shape})")
        logger.info(f"Saved labels to {labels_path} ({labels.shape})")
    
    def load_features(
        self,
        input_dir: Path,
        split: str = "train",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load features and labels from disk.
        
        Args:
            input_dir: Directory containing feature files
            split: Dataset split name
        
        Returns:
            Tuple of (features, labels)
        """
        input_dir = Path(input_dir)
        
        features_path = input_dir / f"{split}_features.npy"
        labels_path = input_dir / f"{split}_labels.npy"
        
        if not features_path.exists() or not labels_path.exists():
            raise FileNotFoundError(
                f"Feature files not found in {input_dir} for split {split}"
            )
        
        features = np.load(features_path)
        labels = np.load(labels_path)
        
        logger.info(f"Loaded features from {features_path} ({features.shape})")
        logger.info(f"Loaded labels from {labels_path} ({labels.shape})")
        
        return features, labels

