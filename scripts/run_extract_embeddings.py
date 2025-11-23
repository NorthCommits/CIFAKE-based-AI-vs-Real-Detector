#!/usr/bin/env python3
"""
CLI script to extract OpenAI embeddings from CIFAKE dataset.
"""

import argparse
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(Path(__file__).parent.parent / ".env")

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import PROCESSED_DATA_DIR
from src.data_loader import CIFAKEDataLoader
from src.openai_client import OpenAIVisionClient
from src.features import FeatureExtractor
from src.utils import setup_logging, set_seed

logger = setup_logging()


def main():
    parser = argparse.ArgumentParser(
        description="Extract OpenAI Vision embeddings from CIFAKE dataset"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/raw",
        help="Path to CIFAKE dataset root directory",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(PROCESSED_DATA_DIR),
        help="Output directory for processed features",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["train", "test", "both"],
        default="both",
        help="Dataset split to process",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of samples (for testing)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable embedding cache",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=3,
        help="Number of worker threads for concurrent API calls (default: 3, max: 4)",
    )
    
    args = parser.parse_args()
    
    # Validate num_workers
    if args.num_workers > 4:
        logger.warning(f"num_workers={args.num_workers} exceeds maximum of 4. Capping at 4.")
        args.num_workers = 4
    if args.num_workers < 1:
        logger.warning(f"num_workers={args.num_workers} is too low. Setting to 1.")
        args.num_workers = 1
    
    set_seed(args.seed)
    
    # Initialize components
    logger.info("Initializing data loader...")
    data_loader = CIFAKEDataLoader(Path(args.data_dir))
    
    logger.info("Initializing OpenAI client...")
    try:
        openai_client = OpenAIVisionClient()
    except Exception as e:
        logger.error(f"Failed to initialize OpenAI client: {e}")
        logger.error("Make sure OPENAI_API_KEY is set in your .env file")
        sys.exit(1)
    
    feature_extractor = FeatureExtractor(openai_client, num_workers=args.num_workers)
    
    # Process splits
    splits = ["train", "test"] if args.split == "both" else [args.split]
    
    for split in splits:
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing {split} split")
        logger.info(f"{'='*60}\n")
        
        # Extract features
        features, labels, stats = feature_extractor.extract_features_dataset(
            data_loader,
            split=split,
            limit=args.limit,
            use_cache=not args.no_cache,
        )
        
        # Save features
        output_dir = Path(args.out)
        feature_extractor.save_features(features, labels, output_dir, split=split)
        
        # Print statistics
        logger.info(f"\nStatistics for {split} split:")
        logger.info(f"  Total samples: {stats['num_samples']}")
        logger.info(f"  Embedding dimension: {stats['embedding_dim']}")
        logger.info(f"  Cache hits: {stats['cache_hits']}")
        logger.info(f"  Cache misses (API calls): {stats['cache_misses']}")
        logger.info(f"  Cache hit rate: {stats['cache_hit_rate']:.2%}")
        logger.info(f"  Total time: {stats['total_time']:.2f}s")
        logger.info(f"  Avg time per image: {stats['avg_time_per_image']:.3f}s")
    
    logger.info("\n" + "="*60)
    logger.info("Feature extraction complete!")
    logger.info("="*60)


if __name__ == "__main__":
    main()

