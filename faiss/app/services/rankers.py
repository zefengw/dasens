"""Cross-encoder rankers for re-ranking search results."""

import logging
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from sentence_transformers import CrossEncoder

from app.config import Config
from app.services.utils import Timer, batch_items


logger = logging.getLogger(__name__)


class CrossEncoderRanker:
    """Cross-encoder based re-ranker for improving search relevance."""
    
    def __init__(self, model_name: Optional[str] = None, device: str = 'cpu'):
        """Initialize cross-encoder ranker."""
        # Default cross-encoder models for text similarity
        self.model_name = model_name or 'cross-encoder/ms-marco-MiniLM-L-6-v2'
        self.device = device
        self.model = None
        
        # Statistics
        self.stats = {
            'total_reranks': 0,
            'total_pairs': 0,
            'batch_reranks': 0
        }
    
    def _load_model(self) -> None:
        """Lazy load the cross-encoder model."""
        if self.model is None:
            logger.info(f"Loading cross-encoder model: {self.model_name}")
            with Timer(f"Loading cross-encoder {self.model_name}"):
                self.model = CrossEncoder(self.model_name, device=self.device)
            logger.info(f"Cross-encoder model loaded")
    
    def predict_single(self, query: str, candidate: str) -> float:
        """Predict similarity score for a single query-candidate pair."""
        self._load_model()
        
        score = self.model.predict([[query, candidate]])[0]
        
        self.stats['total_reranks'] += 1
        self.stats['total_pairs'] += 1
        
        return float(score)
    
    def predict_batch(self, query: str, candidates: List[str], batch_size: int = 32) -> List[float]:
        """Predict similarity scores for query against multiple candidates."""
        if not candidates:
            return []
        
        self._load_model()
        
        # Create pairs
        pairs = [[query, candidate] for candidate in candidates]
        
        # Process in batches
        all_scores = []
        batches = batch_items(pairs, batch_size)
        
        logger.debug(f"Re-ranking {len(candidates)} candidates in {len(batches)} batches")
        
        for batch_idx, batch_pairs in enumerate(batches):
            with Timer(f"Cross-encoder batch {batch_idx + 1}/{len(batches)}"):
                batch_scores = self.model.predict(batch_pairs)
                all_scores.extend(batch_scores)
        
        self.stats['total_reranks'] += len(batches)
        self.stats['total_pairs'] += len(candidates)
        self.stats['batch_reranks'] += len(batches)
        
        return [float(score) for score in all_scores]
    
    def rerank_candidates(self, query: str, candidates: List[Dict[str, Any]], 
                         text_field: str = 'text', top_k: Optional[int] = None,
                         batch_size: int = 32) -> List[Dict[str, Any]]:
        """Re-rank candidates and return sorted list with cross-encoder scores."""
        if not candidates:
            return []
        
        # Extract candidate texts
        candidate_texts = [candidate.get(text_field, '') for candidate in candidates]
        
        # Get cross-encoder scores
        scores = self.predict_batch(query, candidate_texts, batch_size)
        
        # Add scores to candidates and sort
        for candidate, score in zip(candidates, scores):
            candidate['rerank_score'] = score
        
        # Sort by cross-encoder score (descending)
        sorted_candidates = sorted(candidates, key=lambda x: x['rerank_score'], reverse=True)
        
        # Apply top-k if specified
        if top_k:
            sorted_candidates = sorted_candidates[:top_k]
        
        logger.info(f"Re-ranked {len(candidates)} candidates, top score: {sorted_candidates[0]['rerank_score']:.4f}")
        
        return sorted_candidates
    
    def get_stats(self) -> Dict[str, Any]:
        """Get ranker statistics."""
        return {
            'model_name': self.model_name,
            'device': self.device,
            'model_loaded': self.model is not None,
            'total_reranks': self.stats['total_reranks'],
            'total_pairs': self.stats['total_pairs'],
            'batch_reranks': self.stats['batch_reranks']
        }


class ClaimSimilarityRanker:
    """Specialized ranker for patent claim similarity."""
    
    def __init__(self, model_name: Optional[str] = None, device: str = 'cpu'):
        """Initialize claim similarity ranker."""
        # Use a model potentially more suitable for legal/patent text
        self.model_name = model_name or 'cross-encoder/ms-marco-MiniLM-L-6-v2'
        self.device = device
        self.cross_encoder = CrossEncoderRanker(self.model_name, device)
    
    def rank_claim_matches(self, user_claim: str, claim_matches: List[Dict[str, Any]], 
                          top_n: int = 50, batch_size: int = 32) -> List[Dict[str, Any]]:
        """Rank claim matches using cross-encoder."""
        if not claim_matches:
            return []
        
        logger.info(f"Re-ranking {len(claim_matches)} claim matches")
        
        # Use the cross-encoder to re-rank
        reranked = self.cross_encoder.rerank_candidates(
            query=user_claim,
            candidates=claim_matches,
            text_field='claim_text',
            top_k=top_n,
            batch_size=batch_size
        )
        
        return reranked
    
    def score_claim_pair(self, claim1: str, claim2: str) -> float:
        """Score similarity between two claims."""
        return self.cross_encoder.predict_single(claim1, claim2)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get claim ranker statistics."""
        return self.cross_encoder.get_stats()


# Global ranker instances
_cross_encoder_ranker: Optional[CrossEncoderRanker] = None
_claim_ranker: Optional[ClaimSimilarityRanker] = None


def get_cross_encoder_ranker() -> CrossEncoderRanker:
    """Get global cross-encoder ranker instance."""
    global _cross_encoder_ranker
    
    if _cross_encoder_ranker is None:
        _cross_encoder_ranker = CrossEncoderRanker()
    
    return _cross_encoder_ranker


def get_claim_ranker() -> ClaimSimilarityRanker:
    """Get global claim similarity ranker instance."""
    global _claim_ranker
    
    if _claim_ranker is None:
        _claim_ranker = ClaimSimilarityRanker()
    
    return _claim_ranker


def reset_rankers() -> None:
    """Reset global ranker instances (useful for testing)."""
    global _cross_encoder_ranker, _claim_ranker
    _cross_encoder_ranker = None
    _claim_ranker = None
