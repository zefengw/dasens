"""Test claim matching functionality."""

import pytest

from app.services.utils import split_claims, classify_claim_type
from app.services.embeddings import get_embedder


class TestClaimProcessing:
    """Test claim text processing utilities."""
    
    def test_split_claims_basic(self):
        """Test basic claim splitting."""
        claim_text = "1. A method comprising step A.\n\n2. The method of claim 1, further comprising step B."
        
        claims = split_claims(claim_text)
        
        assert len(claims) == 2
        assert "A method comprising step A." in claims[0]
        assert "The method of claim 1" in claims[1]
    
    def test_split_claims_empty(self):
        """Test splitting empty claim text."""
        claims = split_claims("")
        assert claims == []
        
        claims = split_claims(None)
        assert claims == []
    
    def test_classify_independent_claim(self):
        """Test classifying independent claims."""
        claim = "A method comprising: step A, step B, and step C."
        claim_type = classify_claim_type(claim)
        assert claim_type == "independent_claim"
    
    def test_classify_dependent_claim(self):
        """Test classifying dependent claims."""
        claim = "The method of claim 1, further comprising step D."
        claim_type = classify_claim_type(claim)
        assert claim_type == "dependent_claim"
        
        claim = "A device according to claim 2, wherein the component is made of metal."
        claim_type = classify_claim_type(claim)
        assert claim_type == "dependent_claim"
    
    def test_classify_empty_claim(self):
        """Test classifying empty claims."""
        claim_type = classify_claim_type("")
        assert claim_type == "unknown"
        
        claim_type = classify_claim_type(None)
        assert claim_type == "unknown"


class TestEmbeddingService:
    """Test embedding service for claim matching."""
    
    def test_embedder_initialization(self, test_config):
        """Test embedder can be initialized."""
        embedder = get_embedder()
        assert embedder is not None
        assert embedder.model_name is not None
    
    def test_encode_single_claim(self, test_config):
        """Test encoding a single claim."""
        embedder = get_embedder()
        
        claim = "A method for processing data comprising multiple steps."
        embedding = embedder.encode_single(claim)
        
        assert embedding is not None
        assert len(embedding.shape) == 1
        assert embedding.shape[0] == embedder.dimensions
    
    def test_encode_batch_claims(self, test_config):
        """Test encoding multiple claims."""
        embedder = get_embedder()
        
        claims = [
            "A method for data processing.",
            "A system for network communication.",
            "A device for signal processing."
        ]
        
        embeddings = embedder.encode_batch(claims)
        
        assert embeddings.shape[0] == 3
        assert embeddings.shape[1] == embedder.dimensions
    
    def test_encode_empty_text(self, test_config):
        """Test encoding empty text."""
        embedder = get_embedder()
        
        # Should return zero vector for empty text
        embedding = embedder.encode_single("")
        assert embedding is not None
        assert embedding.sum() == 0  # Zero vector
    
    def test_embedding_consistency(self, test_config):
        """Test that same text produces same embedding."""
        embedder = get_embedder()
        
        claim = "A method for processing data with neural networks."
        
        embedding1 = embedder.encode_single(claim)
        embedding2 = embedder.encode_single(claim)
        
        # Should be identical (cached)
        assert (embedding1 == embedding2).all()
    
    def test_embedding_similarity(self, test_config):
        """Test that similar claims have high similarity."""
        embedder = get_embedder()
        
        claim1 = "A method for processing text data using machine learning."
        claim2 = "A method for analyzing text data with machine learning algorithms."
        claim3 = "A method for cooking pasta with boiling water."
        
        emb1 = embedder.encode_single(claim1)
        emb2 = embedder.encode_single(claim2)
        emb3 = embedder.encode_single(claim3)
        
        # Normalize for cosine similarity
        emb1_norm = emb1 / (emb1**2).sum()**0.5
        emb2_norm = emb2 / (emb2**2).sum()**0.5
        emb3_norm = emb3 / (emb3**2).sum()**0.5
        
        # Similar claims should be more similar than different claims
        sim_12 = (emb1_norm * emb2_norm).sum()
        sim_13 = (emb1_norm * emb3_norm).sum()
        
        assert sim_12 > sim_13
