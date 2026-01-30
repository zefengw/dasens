"""Test FAISS functionality."""

import numpy as np
import pytest

from app.services.faiss_index import ShardIndex, get_faiss_manager


class TestShardIndex:
    """Test FAISS shard index functionality."""
    
    def test_shard_creation(self, test_config):
        """Test creating a new shard."""
        shard = ShardIndex('test_shard', dimensions=384, index_root=test_config.INDEX_ROOT)
        
        assert shard.shard_id == 'test_shard'
        assert shard.dimensions == 384
        assert not shard.is_trained
        assert not shard.is_loaded
    
    def test_shard_training(self, test_config):
        """Test training a shard with sample vectors."""
        shard = ShardIndex('test_shard', dimensions=10, index_root=test_config.INDEX_ROOT)
        
        # Create some random training vectors
        train_vectors = np.random.rand(100, 10).astype(np.float32)
        
        # Train the shard
        result = shard.train(train_vectors)
        
        assert shard.is_trained
        assert result['shard_id'] == 'test_shard'
        assert result['vectors_used'] == 100
        assert result['nlist'] > 0
    
    def test_shard_add_vectors(self, test_config):
        """Test adding vectors to trained shard."""
        shard = ShardIndex('test_shard', dimensions=10, index_root=test_config.INDEX_ROOT)
        
        # Train first
        train_vectors = np.random.rand(50, 10).astype(np.float32)
        shard.train(train_vectors)
        
        # Add more vectors
        new_vectors = np.random.rand(20, 10).astype(np.float32)
        vector_ids = np.arange(20, dtype=np.int64)
        
        added_count = shard.add_with_ids(new_vectors, vector_ids)
        
        assert added_count == 20
        assert shard.total_vectors == 20
    
    def test_shard_search(self, test_config):
        """Test searching a trained shard."""
        shard = ShardIndex('test_shard', dimensions=10, index_root=test_config.INDEX_ROOT)
        
        # Create and add some vectors
        vectors = np.random.rand(30, 10).astype(np.float32)
        vector_ids = np.arange(30, dtype=np.int64)
        
        # Train and add
        shard.train(vectors[:20])  # Train on subset
        shard.add_with_ids(vectors, vector_ids)
        
        # Search
        query_vector = np.random.rand(1, 10).astype(np.float32)
        scores, ids = shard.search(query_vector, k=5)
        
        assert scores.shape == (1, 5)
        assert ids.shape == (1, 5)
        assert all(id >= 0 for id in ids[0])  # Valid IDs
    
    def test_shard_save_load(self, test_config):
        """Test saving and loading shard."""
        shard = ShardIndex('test_shard', dimensions=10, index_root=test_config.INDEX_ROOT)
        
        # Create, train, and add vectors
        vectors = np.random.rand(25, 10).astype(np.float32)
        vector_ids = np.arange(25, dtype=np.int64)
        
        shard.train(vectors[:15])
        shard.add_with_ids(vectors, vector_ids)
        
        original_total = shard.total_vectors
        
        # Create new shard instance and load
        new_shard = ShardIndex('test_shard', dimensions=10, index_root=test_config.INDEX_ROOT)
        load_result = new_shard.load(use_mmap=False)
        
        assert new_shard.is_loaded
        assert new_shard.total_vectors == original_total
        assert load_result['total_vectors'] == original_total


class TestFAISSManager:
    """Test FAISS manager functionality."""
    
    def test_manager_creation(self, test_config):
        """Test creating FAISS manager."""
        manager = get_faiss_manager()
        manager.set_dimensions(384)
        
        assert manager.dimensions == 384
    
    def test_manager_shard_creation(self, test_config):
        """Test manager shard creation."""
        manager = get_faiss_manager()
        manager.set_dimensions(10)
        
        shard = manager.get_or_create_shard('test_shard')
        
        assert shard.shard_id == 'test_shard'
        assert shard.dimensions == 10
        assert 'test_shard' in manager.shards
    
    def test_manager_stats(self, test_config):
        """Test manager statistics."""
        manager = get_faiss_manager()
        manager.set_dimensions(10)
        
        # Create a shard
        shard = manager.get_or_create_shard('test_shard')
        
        stats = manager.get_shard_stats()
        
        assert 'test_shard' in stats
        assert 'dimensions' in stats['test_shard']
        assert stats['test_shard']['dimensions'] == 10
