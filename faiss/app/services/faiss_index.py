"""FAISS index management with OPQ+IVF-PQ compression and memory mapping."""

import os
import json
import logging
import math
import numpy as np
import faiss
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

from app.config import Config
from app.services.utils import Timer, ensure_file_extension, get_file_size_mb


logger = logging.getLogger(__name__)


class ShardIndex:
    """FAISS index for a single shard with OPQ+IVF-PQ compression."""
    
    def __init__(self, shard_id: str, dimensions: int, index_root: Optional[Path] = None):
        """Initialize shard index."""
        self.shard_id = shard_id
        self.dimensions = dimensions
        self.index_root = index_root or Config.INDEX_ROOT
        
        # FAISS parameters
        self.nlist = None
        self.m = 16  # Number of subvectors for PQ
        self.bits = 8  # Bits per subvector
        self.use_opq = True
        self.nprobe = Config.NPROBE_DEFAULT
        
        # Index components
        self.index = None
        self.is_trained = False
        self.is_loaded = False
        self.total_vectors = 0
        
        # File paths
        self.index_path = self.index_root / f"{shard_id}.faiss"
        self.config_path = self.index_root / f"{shard_id}.json"
        
        # Ensure index directory exists
        self.index_root.mkdir(parents=True, exist_ok=True)
    
    def _calculate_nlist(self, num_vectors: int) -> int:
        """Calculate optimal nlist based on number of vectors."""
        # Rule of thumb: nlist ≈ 2 * sqrt(N)
        nlist = max(1, int(2 * math.sqrt(num_vectors)))
        
        # Clamp to reasonable bounds
        nlist = max(10, min(nlist, 10000))
        
        return nlist
    
    def _create_index(self, nlist: int, num_vectors: int = 0) -> faiss.Index:
        """Create FAISS index with appropriate structure based on dataset size."""
        logger.info(f"Creating FAISS index for shard {self.shard_id}")
        logger.info(f"Dataset size: {num_vectors} vectors, dimensions: {self.dimensions}")
        
        # Choose index type based on dataset size
        if num_vectors < 1000:
            # Small dataset: use flat (brute force) index
            logger.info("Using IndexFlatL2 for small dataset")
            index = faiss.IndexFlatL2(self.dimensions)
        elif num_vectors < 10000:
            # Medium dataset: use HNSW for fast approximate search
            logger.info("Using IndexHNSWFlat for medium dataset")
            index = faiss.IndexHNSWFlat(self.dimensions, 32)  # M=32 connections per node
            index.hnsw.efConstruction = 40  # Construction parameter
            index.hnsw.efSearch = 16  # Search parameter (can be adjusted at query time)
        else:
            # Large dataset: use IVF-PQ with optional OPQ
            logger.info(f"Using IVF-PQ for large dataset: d={self.dimensions}, nlist={nlist}, m={self.m}, bits={self.bits}, use_opq={self.use_opq}")
            
            # Create quantizer (flat L2 index for centroids)
            quantizer = faiss.IndexFlatL2(self.dimensions)
            
            # Create IVF-PQ index
            ivfpq = faiss.IndexIVFPQ(quantizer, self.dimensions, nlist, self.m, self.bits)
            
            if self.use_opq:
                # Add OPQ (Optimized Product Quantization) pre-processing
                opq = faiss.OPQMatrix(self.dimensions, self.m)
                index = faiss.IndexPreTransform(opq, ivfpq)
            else:
                index = ivfpq
        
        # Wrap with IndexIDMap2 for ID mapping
        id_index = faiss.IndexIDMap2(index)
        
        return id_index
    
    def train(self, train_vectors: np.ndarray, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Train the FAISS index with sample vectors."""
        if train_vectors.shape[0] == 0:
            raise ValueError("Cannot train with empty vector set")
        
        if train_vectors.shape[1] != self.dimensions:
            raise ValueError(f"Vector dimensions {train_vectors.shape[1]} don't match expected {self.dimensions}")
        
        # Update parameters if provided
        if params:
            self.m = params.get('m', self.m)
            self.bits = params.get('bits', self.bits)
            self.use_opq = params.get('use_opq', self.use_opq)
        
        # Calculate nlist based on training set size
        self.nlist = self._calculate_nlist(train_vectors.shape[0])
        
        # Ensure training vectors are float32
        if train_vectors.dtype != np.float32:
            train_vectors = train_vectors.astype(np.float32)
        
        # Ensure vectors are normalized
        norms = np.linalg.norm(train_vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1  # Avoid division by zero
        train_vectors = train_vectors / norms
        
        with Timer(f"Training FAISS index for {self.shard_id}"):
            # Create fresh index with dataset size information
            num_vectors = train_vectors.shape[0]
            self.index = self._create_index(self.nlist, num_vectors)
            
            # Determine index type for training logic
            underlying_index = self.index.index
            if hasattr(underlying_index, 'index'):  # PreTransform wrapper
                core_index = underlying_index.index
            else:
                core_index = underlying_index
            
            index_type = type(core_index).__name__
            logger.info(f"Index type: {index_type}")
            
            # Train the index if needed (only IVF-based indexes need training)
            if 'IVF' in index_type:
                logger.info(f"Training IVF-based index with {num_vectors} vectors")
                self.index.train(train_vectors)
            elif index_type in ['IndexFlatL2', 'IndexHNSWFlat']:
                logger.info(f"{index_type} does not require training")
            else:
                # Fallback: try training if method exists
                if hasattr(self.index, 'train'):
                    logger.info(f"Training {index_type} with {num_vectors} vectors")
                    self.index.train(train_vectors)
            
            self.is_trained = True
        
        # Save the trained index and configuration
        self.save()
        
        # Get index size
        index_size_mb = get_file_size_mb(self.index_path)
        
        result = {
            'shard_id': self.shard_id,
            'index_type': index_type,
            'vectors_used': train_vectors.shape[0],
            'nlist': self.nlist,
            'm': self.m,
            'bits': self.bits,
            'use_opq': self.use_opq,
            'index_size_mb': index_size_mb,
            'is_trained': self.is_trained
        }
        
        logger.info(f"Training complete for {self.shard_id}: {result}")
        return result
    
    def add_with_ids(self, vectors: np.ndarray, ids: np.ndarray) -> int:
        """Add vectors with specific IDs to the index."""
        if not self.is_trained and not self.is_loaded:
            raise RuntimeError(f"Index {self.shard_id} must be trained or loaded before adding vectors")
        
        if vectors.shape[0] != ids.shape[0]:
            raise ValueError("Number of vectors must match number of IDs")
        
        if vectors.shape[1] != self.dimensions:
            raise ValueError(f"Vector dimensions {vectors.shape[1]} don't match expected {self.dimensions}")
        
        # Ensure vectors are float32 and normalized
        if vectors.dtype != np.float32:
            vectors = vectors.astype(np.float32)
        
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1
        vectors = vectors / norms
        
        # Ensure IDs are int64
        if ids.dtype != np.int64:
            ids = ids.astype(np.int64)
        
        with Timer(f"Adding {vectors.shape[0]} vectors to {self.shard_id}"):
            self.index.add_with_ids(vectors, ids)
            self.total_vectors += vectors.shape[0]
        
        # Auto-save after adding vectors
        self.save()
        
        return vectors.shape[0]
    
    def search(self, query_vectors: np.ndarray, k: int, nprobe: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Search for similar vectors."""
        if not self.is_trained and not self.is_loaded:
            raise RuntimeError(f"Index {self.shard_id} must be trained or loaded before searching")
        
        if query_vectors.shape[1] != self.dimensions:
            raise ValueError(f"Query dimensions {query_vectors.shape[1]} don't match index dimensions {self.dimensions}")
        
        # Ensure query vectors are float32 and normalized
        if query_vectors.dtype != np.float32:
            query_vectors = query_vectors.astype(np.float32)
        
        norms = np.linalg.norm(query_vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1
        query_vectors = query_vectors / norms
        
        # Set nprobe if specified
        current_nprobe = nprobe or self.nprobe
        
        # Access the underlying IVF index to set nprobe
        if hasattr(self.index, 'index'):
            # IndexIDMap2 wrapper
            inner_index = self.index.index
            if hasattr(inner_index, 'index'):
                # IndexPreTransform wrapper (OPQ case)
                ivf_index = inner_index.index
            else:
                ivf_index = inner_index
            
            if hasattr(ivf_index, 'nprobe'):
                ivf_index.nprobe = current_nprobe
        
        with Timer(f"Searching {self.shard_id} with k={k}, nprobe={current_nprobe}"):
            scores, ids = self.index.search(query_vectors, k)
        
        return scores, ids
    
    def remove_ids(self, ids_to_remove: np.ndarray) -> int:
        """Remove vectors by their IDs."""
        if not self.is_trained and not self.is_loaded:
            raise RuntimeError(f"Index {self.shard_id} must be trained or loaded before removing vectors")
        
        if ids_to_remove.dtype != np.int64:
            ids_to_remove = ids_to_remove.astype(np.int64)
        
        removed_count = self.index.remove_ids(ids_to_remove)
        self.total_vectors -= removed_count
        
        # Save after removal
        self.save()
        
        return removed_count
    
    def save(self) -> None:
        """Save index and configuration to disk."""
        if self.index is None:
            logger.warning(f"Cannot save {self.shard_id}: no index to save")
            return
        
        # Save FAISS index
        faiss.write_index(self.index, str(self.index_path))
        
        # Save configuration
        config = {
            'shard_id': self.shard_id,
            'dimensions': self.dimensions,
            'nlist': self.nlist,
            'm': self.m,
            'bits': self.bits,
            'use_opq': self.use_opq,
            'nprobe': self.nprobe,
            'is_trained': self.is_trained,
            'total_vectors': self.total_vectors,
            'index_size_mb': get_file_size_mb(self.index_path)
        }
        
        with open(self.config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Saved index {self.shard_id} ({config['total_vectors']} vectors, {config['index_size_mb']:.1f}MB)")
    
    def load(self, use_mmap: bool = True) -> Dict[str, Any]:
        """Load index from disk with optional memory mapping."""
        if not self.index_path.exists():
            raise FileNotFoundError(f"Index file not found: {self.index_path}")
        
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        
        # Load configuration
        with open(self.config_path, 'r') as f:
            config = json.load(f)
        
        # Restore parameters
        self.nlist = config['nlist']
        self.m = config['m']
        self.bits = config['bits']
        self.use_opq = config['use_opq']
        self.is_trained = config['is_trained']
        self.total_vectors = config['total_vectors']
        
        with Timer(f"Loading FAISS index {self.shard_id}"):
            if use_mmap:
                # Load with memory mapping for lower memory usage
                self.index = faiss.read_index(str(self.index_path), faiss.IO_FLAG_MMAP)
            else:
                # Load entirely into memory
                self.index = faiss.read_index(str(self.index_path))
        
        self.is_loaded = True
        
        result = {
            'shard_id': self.shard_id,
            'total_vectors': self.total_vectors,
            'index_size_mb': config['index_size_mb'],
            'memory_mapped': use_mmap,
            'nlist': self.nlist,
            'nprobe': self.nprobe
        }
        
        logger.info(f"Loaded index {self.shard_id}: {result}")
        return result
    
    def get_stats(self) -> Dict[str, Any]:
        """Get index statistics."""
        return {
            'shard_id': self.shard_id,
            'dimensions': self.dimensions,
            'is_trained': self.is_trained,
            'is_loaded': self.is_loaded,
            'total_vectors': self.total_vectors,
            'nlist': self.nlist,
            'm': self.m,
            'bits': self.bits,
            'use_opq': self.use_opq,
            'nprobe': self.nprobe,
            'index_exists': self.index_path.exists(),
            'config_exists': self.config_path.exists(),
            'index_size_mb': get_file_size_mb(self.index_path) if self.index_path.exists() else 0
        }
    
    def delete(self) -> None:
        """Delete index files from disk."""
        if self.index_path.exists():
            self.index_path.unlink()
        
        if self.config_path.exists():
            self.config_path.unlink()
        
        self.index = None
        self.is_trained = False
        self.is_loaded = False
        self.total_vectors = 0
        
        logger.info(f"Deleted index {self.shard_id}")


class FAISSManager:
    """Manager for multiple FAISS shards."""
    
    def __init__(self, index_root: Optional[Path] = None):
        """Initialize FAISS manager."""
        self.index_root = index_root or Config.INDEX_ROOT
        self.shards: Dict[str, ShardIndex] = {}
        self.dimensions = None
    
    def set_dimensions(self, dimensions: int) -> None:
        """Set embedding dimensions for all shards."""
        self.dimensions = dimensions
    
    def get_or_create_shard(self, shard_id: str) -> ShardIndex:
        """Get existing shard or create new one."""
        if shard_id not in self.shards:
            if self.dimensions is None:
                raise ValueError("Dimensions must be set before creating shards")
            
            self.shards[shard_id] = ShardIndex(shard_id, self.dimensions, self.index_root)
        
        return self.shards[shard_id]
    
    def load_all_shards(self, use_mmap: bool = True) -> Dict[str, Dict[str, Any]]:
        """Load all available shards from disk."""
        results = {}
        
        # Find all .faiss files
        for index_file in self.index_root.glob("*.faiss"):
            shard_id = index_file.stem
            
            try:
                shard = self.get_or_create_shard(shard_id)
                result = shard.load(use_mmap)
                results[shard_id] = result
            except Exception as e:
                logger.error(f"Failed to load shard {shard_id}: {e}")
                results[shard_id] = {'error': str(e)}
        
        return results
    
    def get_shard_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get statistics for all shards."""
        return {shard_id: shard.get_stats() for shard_id, shard in self.shards.items()}
    
    def get_loaded_shards(self) -> List[str]:
        """Get list of loaded shard IDs."""
        return [shard_id for shard_id, shard in self.shards.items() 
                if shard.is_trained or shard.is_loaded]


# Global FAISS manager instance
_faiss_manager: Optional[FAISSManager] = None


def get_faiss_manager() -> FAISSManager:
    """Get global FAISS manager instance."""
    global _faiss_manager
    
    if _faiss_manager is None:
        _faiss_manager = FAISSManager()
    
    return _faiss_manager
