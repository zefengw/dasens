"""Embedding service using sentence-transformers with LMDB caching."""

import logging
import numpy as np
import lmdb
import pickle
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path
from contextlib import contextmanager

from sentence_transformers import SentenceTransformer

from app.config import Config
from app.services.utils import compute_text_hash, Timer, batch_items


logger = logging.getLogger(__name__)


class EmbeddingCache:
    """LMDB-based cache for embeddings."""
    
    def __init__(self, cache_path: Optional[Path] = None, max_size: int = 100000):
        """Initialize embedding cache."""
        self.cache_path = cache_path or Config.EMBEDDING_CACHE_PATH
        self.max_size = max_size
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize LMDB environment
        self.env = lmdb.open(
            str(self.cache_path),
            max_readers=Config.MAX_WORKERS,
            readonly=False,
            metasync=False,
            sync=False,
            map_size=1024 * 1024 * 1024 * 2  # 2GB
        )
    
    def get(self, text_hash: str) -> Optional[np.ndarray]:
        """Get embedding from cache."""
        with self.env.begin() as txn:
            value = txn.get(text_hash.encode())
            if value:
                try:
                    return pickle.loads(value)
                except Exception as e:
                    logger.warning(f"Failed to deserialize cached embedding: {e}")
                    return None
        return None
    
    def put(self, text_hash: str, embedding: np.ndarray) -> None:
        """Store embedding in cache."""
        try:
            with self.env.begin(write=True) as txn:
                value = pickle.dumps(embedding, protocol=pickle.HIGHEST_PROTOCOL)
                txn.put(text_hash.encode(), value)
        except Exception as e:
            logger.warning(f"Failed to cache embedding: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with self.env.begin() as txn:
            entries = txn.stat()['entries']
        
        return {
            'total_entries': entries,
            'cache_path': str(self.cache_path),
            'max_size': self.max_size
        }
    
    def clear(self) -> None:
        """Clear all cached embeddings."""
        with self.env.begin(write=True) as txn:
            txn.drop(db=None)
        logger.info("Embedding cache cleared")
    
    def close(self) -> None:
        """Close the cache."""
        self.env.close()


class Embedder:
    """Sentence-transformers based embedding service with caching."""
    
    def __init__(self, 
                 model_name: Optional[str] = None,
                 cache_path: Optional[Path] = None,
                 device: str = 'cpu'):
        """Initialize the embedder."""
        self.model_name = model_name or Config.EMBED_MODEL_NAME
        self.device = device
        self.model = None
        self.cache = EmbeddingCache(cache_path)
        
        # Statistics
        self.stats = {
            'total_embeds': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'batch_embeds': 0
        }
    
    def _load_model(self) -> None:
        """Lazy load the embedding model."""
        if self.model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            with Timer(f"Loading model {self.model_name}"):
                self.model = SentenceTransformer(self.model_name, device=self.device)
            logger.info(f"Model loaded with {self.model.get_sentence_embedding_dimension()} dimensions")
    
    @property
    def dimensions(self) -> int:
        """Get embedding dimensions."""
        self._load_model()
        return self.model.get_sentence_embedding_dimension()
    
    def encode_single(self, text: str) -> np.ndarray:
        """Encode a single text with caching."""
        if not text or not text.strip():
            # Return zero vector for empty text
            return np.zeros(self.dimensions, dtype=np.float32)
        
        # Check cache first
        text_hash = compute_text_hash(text.strip())
        cached_embedding = self.cache.get(text_hash)
        
        if cached_embedding is not None:
            self.stats['cache_hits'] += 1
            return cached_embedding
        
        # Generate new embedding
        self._load_model()
        
        with Timer(f"Encoding text ({len(text)} chars)"):
            embedding = self.model.encode(
                text.strip(),
                convert_to_numpy=True,
                normalize_embeddings=True
            ).astype(np.float32)
        
        # Cache the result
        self.cache.put(text_hash, embedding)
        
        self.stats['cache_misses'] += 1
        self.stats['total_embeds'] += 1
        
        return embedding
    
    def encode_batch(self, texts: List[str], batch_size: Optional[int] = None) -> np.ndarray:
        """Encode a batch of texts with caching."""
        if not texts:
            return np.empty((0, self.dimensions), dtype=np.float32)
        
        batch_size = batch_size or Config.EMBED_BATCH_SIZE
        
        # Process texts and check cache
        embeddings = []
        texts_to_embed = []
        indices_to_embed = []
        
        for i, text in enumerate(texts):
            if not text or not text.strip():
                # Zero vector for empty text
                embeddings.append(np.zeros(self.dimensions, dtype=np.float32))
                continue
            
            text_hash = compute_text_hash(text.strip())
            cached_embedding = self.cache.get(text_hash)
            
            if cached_embedding is not None:
                embeddings.append(cached_embedding)
                self.stats['cache_hits'] += 1
            else:
                embeddings.append(None)  # Placeholder
                texts_to_embed.append(text.strip())
                indices_to_embed.append(i)
        
        # Embed remaining texts in batches
        if texts_to_embed:
            self._load_model()
            
            logger.info(f"Embedding {len(texts_to_embed)} texts in batches of {batch_size}")
            
            batches = batch_items(texts_to_embed, batch_size)
            
            for batch_idx, text_batch in enumerate(batches):
                with Timer(f"Embedding batch {batch_idx + 1}/{len(batches)} ({len(text_batch)} texts)"):
                    batch_embeddings = self.model.encode(
                        text_batch,
                        batch_size=len(text_batch),
                        convert_to_numpy=True,
                        normalize_embeddings=True,
                        show_progress_bar=False
                    ).astype(np.float32)
                
                # Store results and cache
                batch_start_idx = batch_idx * batch_size
                for i, embedding in enumerate(batch_embeddings):
                    original_idx = indices_to_embed[batch_start_idx + i]
                    embeddings[original_idx] = embedding
                    
                    # Cache the embedding
                    text_hash = compute_text_hash(text_batch[i])
                    self.cache.put(text_hash, embedding)
                    
                    self.stats['cache_misses'] += 1
                    self.stats['total_embeds'] += 1
            
            self.stats['batch_embeds'] += len(batches)
        
        # Convert to numpy array
        result = np.stack(embeddings)
        logger.info(f"Batch encoding complete: {result.shape}")
        
        return result
    
    def encode(self, texts: List[str], batch_size: Optional[int] = None) -> np.ndarray:
        """Main encoding method that handles both single and batch encoding."""
        if len(texts) == 1:
            return self.encode_single(texts[0]).reshape(1, -1)
        else:
            return self.encode_batch(texts, batch_size)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get embedding service statistics."""
        cache_stats = self.cache.get_stats()
        
        hit_rate = 0.0
        if self.stats['cache_hits'] + self.stats['cache_misses'] > 0:
            hit_rate = self.stats['cache_hits'] / (self.stats['cache_hits'] + self.stats['cache_misses'])
        
        return {
            'model_name': self.model_name,
            'dimensions': self.dimensions if self.model else None,
            'device': self.device,
            'model_loaded': self.model is not None,
            'total_embeds': self.stats['total_embeds'],
            'cache_hits': self.stats['cache_hits'],
            'cache_misses': self.stats['cache_misses'],
            'cache_hit_rate': hit_rate,
            'batch_embeds': self.stats['batch_embeds'],
            'cache_entries': cache_stats['total_entries']
        }
    
    def clear_cache(self) -> None:
        """Clear the embedding cache."""
        self.cache.clear()
        self.stats.update({
            'cache_hits': 0,
            'cache_misses': 0
        })
    
    def close(self) -> None:
        """Close the embedder and cache."""
        self.cache.close()


# Global embedder instance
_embedder_instance: Optional[Embedder] = None


def get_embedder() -> Embedder:
    """Get global embedder instance (singleton)."""
    global _embedder_instance
    
    if _embedder_instance is None:
        _embedder_instance = Embedder()
    
    return _embedder_instance


def reset_embedder() -> None:
    """Reset global embedder instance (useful for testing)."""
    global _embedder_instance
    
    if _embedder_instance:
        _embedder_instance.close()
    
    _embedder_instance = None
