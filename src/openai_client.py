"""
OpenAI API client wrapper for image embedding extraction with retries and caching.
"""

import os
import time
import random
from pathlib import Path
from typing import Optional, List
import numpy as np
from openai import OpenAI
from openai import RateLimitError, APIConnectionError, APIError
from PIL import Image
import io
import base64

from src.config import (
    OPENAI_MODEL,
    OPENAI_MAX_RETRIES,
    OPENAI_RETRY_DELAY,
    OPENAI_EMBEDDING_DIM,
    OPENAI_RATE_LIMIT_MIN,
    OPENAI_RATE_LIMIT_MAX,
)
from src.utils import setup_logging

logger = setup_logging()


class OpenAIVisionClient:
    """
    Client for OpenAI Vision API with retry logic and rate limiting.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize OpenAI client.
        
        Args:
            api_key: OpenAI API key. If None, reads from OPENAI_API_KEY env var.
        """
        if api_key is None:
            api_key = os.getenv("OPENAI_API_KEY")
        
        if not api_key:
            raise ValueError(
                "OpenAI API key not found. Set OPENAI_API_KEY environment variable or pass api_key."
            )
        
        self.client = OpenAI(api_key=api_key)
        self.model = OPENAI_MODEL
        self.max_retries = OPENAI_MAX_RETRIES
        self.retry_delay = OPENAI_RETRY_DELAY
    
    def _image_to_base64(self, image: Image.Image) -> str:
        """
        Convert PIL Image to base64 string.
        
        Args:
            image: PIL Image object
        
        Returns:
            Base64 encoded string
        """
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        return img_str
    
    def _get_embedding_with_retry(
        self,
        image: Image.Image,
        retry_count: int = 0,
    ) -> np.ndarray:
        """
        Get embedding for an image with exponential backoff retry logic.
        Handles 429 rate limit errors and connection errors specifically.
        
        Args:
            image: PIL Image object
            retry_count: Current retry attempt number
        
        Returns:
            Embedding vector as numpy array
        """
        try:
            # Soft rate limiting: random sleep between API calls
            if retry_count == 0:  # Only on first attempt
                sleep_time = random.uniform(OPENAI_RATE_LIMIT_MIN, OPENAI_RATE_LIMIT_MAX)
                time.sleep(sleep_time)
            
            # Convert image to base64
            base64_image = self._image_to_base64(image)
            
            # Call OpenAI Vision API
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Extract visual features from this image. Return a detailed description of the image content, style, and characteristics."
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=1000,
            )
            
            # Extract text response
            text_response = response.choices[0].message.content
            
            # Use text embedding model to get embeddings from the description
            embedding_response = self.client.embeddings.create(
                model="text-embedding-3-small",
                input=text_response,
            )
            
            embedding = np.array(embedding_response.data[0].embedding, dtype=np.float32)
            
            return embedding
            
        except RateLimitError as e:
            # Handle rate limit errors with exponential backoff
            if retry_count < self.max_retries:
                wait_time = self.retry_delay * (2 ** retry_count)
                logger.warning(
                    f"Rate limit error (attempt {retry_count + 1}/{self.max_retries}). "
                    f"Retrying in {wait_time:.1f}s..."
                )
                time.sleep(wait_time)
                return self._get_embedding_with_retry(image, retry_count + 1)
            else:
                logger.error(f"Failed after {self.max_retries} retries due to rate limit: {e}")
                raise
                
        except (APIConnectionError, APIError) as e:
            # Handle connection and API errors
            if retry_count < self.max_retries:
                wait_time = self.retry_delay * (2 ** retry_count)
                logger.warning(
                    f"API error (attempt {retry_count + 1}/{self.max_retries}): {e}. "
                    f"Retrying in {wait_time:.1f}s..."
                )
                time.sleep(wait_time)
                return self._get_embedding_with_retry(image, retry_count + 1)
            else:
                logger.error(f"Failed after {self.max_retries} retries: {e}")
                raise
                
        except Exception as e:
            # Handle other unexpected errors
            if retry_count < self.max_retries:
                wait_time = self.retry_delay * (2 ** retry_count)
                logger.warning(
                    f"Unexpected error (attempt {retry_count + 1}/{self.max_retries}): {e}. "
                    f"Retrying in {wait_time:.1f}s..."
                )
                time.sleep(wait_time)
                return self._get_embedding_with_retry(image, retry_count + 1)
            else:
                logger.error(f"Failed after {self.max_retries} retries: {e}")
                raise
    
    def get_embedding(self, image: Image.Image) -> np.ndarray:
        """
        Get embedding vector for an image.
        
        Args:
            image: PIL Image object
        
        Returns:
            Embedding vector as numpy array
        """
        return self._get_embedding_with_retry(image)
    
    def get_embeddings_batch(
        self,
        images: List[Image.Image],
        batch_size: int = 10,
        throttle_delay: float = 0.1,
    ) -> List[np.ndarray]:
        """
        Get embeddings for a batch of images with rate limiting.
        
        Args:
            images: List of PIL Image objects
            batch_size: Number of images to process in parallel
            throttle_delay: Delay between batches in seconds
        
        Returns:
            List of embedding vectors
        """
        embeddings = []
        
        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            logger.info(f"Processing batch {i // batch_size + 1}/{(len(images) + batch_size - 1) // batch_size}")
            
            batch_embeddings = []
            for img in batch:
                embedding = self.get_embedding(img)
                batch_embeddings.append(embedding)
                time.sleep(throttle_delay)  # Rate limiting
            
            embeddings.extend(batch_embeddings)
        
        return embeddings

