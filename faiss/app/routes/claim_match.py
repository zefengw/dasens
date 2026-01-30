"""Claim-to-claim matching endpoint."""

import logging
import numpy as np
from flask import Blueprint, request, jsonify
from pydantic import ValidationError

from app.config import require_api_key
from app.schemas.models import ClaimMatchRequest, ClaimMatchResponse, ClaimMatch
from app.schemas.errors import ErrorResponse, ValidationErrorResponse
from app.services.embeddings import get_embedder
from app.services.docstore import DocStore
from app.services.rankers import get_claim_ranker
from app.services.utils import Timer, split_claims, classify_claim_type


logger = logging.getLogger(__name__)
bp = Blueprint('claim_match', __name__)


@bp.route('/claim_match', methods=['POST'])
@require_api_key
def claim_match():
    """Perform claim-to-claim similarity matching."""
    
    try:
        # Parse and validate request
        request_data = request.get_json()
        if not request_data:
            return jsonify(ErrorResponse(error="No JSON data provided").model_dump()), 400
        
        try:
            match_request = ClaimMatchRequest(**request_data)
        except ValidationError as e:
            return jsonify(ValidationErrorResponse(
                validation_errors=[{"field": str(err["loc"]), "message": err["msg"]} for err in e.errors()]
            ).model_dump()), 422
        
        # Get services
        embedder = get_embedder()
        docstore = DocStore()
        
        logger.info(f"Claim matching: user claim vs {len(match_request.candidate_ids)} patents")
        
        start_time = Timer("Claim matching")
        
        # Embed user claim
        with Timer("Embedding user claim"):
            user_claim_embedding = embedder.encode([match_request.user_claim])
            user_claim_norm = float(np.linalg.norm(user_claim_embedding[0]))
        
        # Get all documents for candidate patents
        with Timer("Fetching candidate patent documents"):
            candidate_docs = docstore.get_documents_by_patent_ids(
                match_request.candidate_ids,
                text_types=['independent_claim', 'dependent_claim', 'claim']
            )
        
        if not candidate_docs:
            return jsonify(ErrorResponse(
                error="No claim documents found for candidate patents"
            ).model_dump()), 400
        
        logger.info(f"Found {len(candidate_docs)} claim documents")
        
        # Group documents by patent and limit per patent
        patent_claims = {}
        for doc in candidate_docs:
            if doc.patent_id not in patent_claims:
                patent_claims[doc.patent_id] = []
            patent_claims[doc.patent_id].append(doc)
        
        # Limit claims per patent and prioritize independent claims
        limited_claims = []
        for patent_id, claims in patent_claims.items():
            # Sort claims: independent first, then dependent
            claims.sort(key=lambda x: (0 if x.text_type == 'independent_claim' else 1, x.id))
            
            # Take up to limit_per_patent claims
            selected_claims = claims[:match_request.limit_per_patent]
            limited_claims.extend(selected_claims)
        
        logger.info(f"Selected {len(limited_claims)} claims for comparison")
        
        # Get embeddings for claim texts (some may be cached)
        claim_texts = [doc.text for doc in limited_claims]
        
        with Timer("Embedding claim texts"):
            claim_embeddings = embedder.encode(claim_texts)
        
        # Calculate cosine similarities
        with Timer("Calculating similarities"):
            # Normalize embeddings
            user_embedding_norm = user_claim_embedding / np.linalg.norm(user_claim_embedding)
            claim_embeddings_norm = claim_embeddings / np.linalg.norm(claim_embeddings, axis=1, keepdims=True)
            
            # Compute cosine similarities
            similarities = np.dot(claim_embeddings_norm, user_embedding_norm.T).flatten()
        
        # Create claim matches
        matches = []
        for i, (doc, similarity) in enumerate(zip(limited_claims, similarities)):
            # Apply minimum similarity threshold
            if similarity < match_request.min_similarity:
                continue
            
            # Determine claim type
            claim_type = classify_claim_type(doc.text)
            
            match = ClaimMatch(
                patent_id=doc.patent_id,
                claim_id=doc.id,
                claim_text=doc.text if match_request.include_texts else None,
                similarity_score=float(similarity),
                claim_type=claim_type
            )
            matches.append(match)
        
        logger.info(f"Found {len(matches)} matches above threshold {match_request.min_similarity}")
        
        # Sort by similarity score (descending)
        matches.sort(key=lambda x: x.similarity_score, reverse=True)
        
        # Apply initial top-N limit
        if len(matches) > match_request.top_n:
            matches = matches[:match_request.top_n]
        
        # Apply cross-encoder re-ranking if requested
        rerank_applied = False
        if match_request.rerank and matches:
            try:
                with Timer("Cross-encoder re-ranking"):
                    claim_ranker = get_claim_ranker()
                    
                    # Prepare candidates for re-ranking
                    candidates = []
                    for match in matches:
                        candidate = {
                            'claim_text': match.claim_text or limited_claims[matches.index(match)].text,
                            'patent_id': match.patent_id,
                            'claim_id': match.claim_id,
                            'similarity_score': match.similarity_score,
                            'claim_type': match.claim_type
                        }
                        candidates.append(candidate)
                    
                    # Re-rank candidates
                    reranked_candidates = claim_ranker.rank_claim_matches(
                        user_claim=match_request.user_claim,
                        claim_matches=candidates,
                        top_n=match_request.top_n,
                        batch_size=32
                    )
                    
                    # Update matches with re-ranking scores
                    matches = []
                    for candidate in reranked_candidates:
                        match = ClaimMatch(
                            patent_id=candidate['patent_id'],
                            claim_id=candidate['claim_id'],
                            claim_text=candidate['claim_text'] if match_request.include_texts else None,
                            similarity_score=candidate['similarity_score'],
                            rerank_score=candidate.get('rerank_score'),
                            claim_type=candidate['claim_type']
                        )
                        matches.append(match)
                    
                    rerank_applied = True
                    logger.info(f"Re-ranking applied, final matches: {len(matches)}")
            
            except Exception as e:
                logger.warning(f"Re-ranking failed, using original similarity scores: {e}")
        
        # Create response
        response = ClaimMatchResponse(
            matches=matches,
            user_claim_embedding_norm=user_claim_norm,
            total_claims_compared=len(limited_claims),
            processing_time=start_time.elapsed_time,
            rerank_applied=rerank_applied
        )
        
        logger.info(f"Claim matching completed: {len(matches)} final matches in {start_time.elapsed_time:.3f}s")
        
        return jsonify(response.model_dump())
    
    except Exception as e:
        logger.error(f"Claim matching failed: {e}", exc_info=True)
        return jsonify(ErrorResponse(
            error="Claim matching failed",
            details=[{"message": str(e)}]
        ).model_dump()), 500
