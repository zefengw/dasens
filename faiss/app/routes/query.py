"""Semantic query endpoint."""

import logging
import numpy as np
from flask import Blueprint, request, jsonify
from pydantic import ValidationError

from app.config import require_api_key
from app.schemas.models import QueryRequest, QueryResponse, DocumentOut
from app.schemas.errors import ErrorResponse, ValidationErrorResponse
from app.services.embeddings import get_embedder
from app.services.faiss_index import get_faiss_manager
from app.services.shard_router import get_shard_router
from app.services.docstore import DocStore
from app.services.utils import Timer


logger = logging.getLogger(__name__)
bp = Blueprint('query', __name__)


@bp.route('/query', methods=['POST'])
@require_api_key
def semantic_query():
    """Perform semantic search across shards."""
    
    try:
        # Parse and validate request
        request_data = request.get_json()
        if not request_data:
            return jsonify(ErrorResponse(error="No JSON data provided").model_dump()), 400
        
        try:
            query_request = QueryRequest(**request_data)
        except ValidationError as e:
            return jsonify(ValidationErrorResponse(
                validation_errors=[{"field": str(err["loc"]), "message": err["msg"]} for err in e.errors()]
            ).model_dump()), 422
        
        # Get services
        embedder = get_embedder()
        faiss_manager = get_faiss_manager()
        shard_router = get_shard_router()
        docstore = DocStore()
        
        logger.info(f"Semantic query: '{query_request.query_text[:100]}...' k={query_request.k}")
        
        start_time = Timer("Semantic query")
        
        # Determine which shards to search
        target_shards = shard_router.determine_shards_for_query(
            filters=query_request.filters,
            requested_shards=query_request.shards
        )
        
        if not target_shards:
            return jsonify(ErrorResponse(
                error="No shards available for query"
            ).model_dump()), 400
        
        logger.info(f"Searching {len(target_shards)} shards: {target_shards}")
        
        # Embed the query
        with Timer("Embedding query"):
            query_embedding = embedder.encode([query_request.query_text])
            query_vector_norm = float(np.linalg.norm(query_embedding[0]))
        
        # Search each shard
        all_results = []
        
        for shard_id in target_shards:
            try:
                shard = faiss_manager.get_or_create_shard(shard_id)
                
                # Skip if shard is not loaded/trained
                if not shard.is_trained and not shard.is_loaded:
                    logger.warning(f"Shard {shard_id} is not trained, skipping")
                    continue
                
                # Load shard if not already loaded
                if not shard.is_loaded:
                    shard.load(use_mmap=True)
                
                # Search the shard
                with Timer(f"Searching shard {shard_id}"):
                    scores, vector_ids = shard.search(
                        query_embedding,
                        k=query_request.k,
                        nprobe=query_request.nprobe
                    )
                
                # Get vector mappings to document IDs
                vector_mappings = docstore.get_vector_mappings_by_shard(shard_id)
                vector_to_doc = {v_id: doc_id for doc_id, v_id in vector_mappings}
                
                # Convert results
                for i, (score, vector_id) in enumerate(zip(scores[0], vector_ids[0])):
                    if vector_id >= 0:  # Valid result
                        doc_id = vector_to_doc.get(vector_id)
                        if doc_id:
                            all_results.append({
                                'document_id': doc_id,
                                'similarity_score': float(score),
                                'shard_id': shard_id,
                                'vector_id': int(vector_id)
                            })
                
                logger.info(f"Found {len([r for r in all_results if r['shard_id'] == shard_id])} results from shard {shard_id}")
                
            except Exception as e:
                logger.error(f"Error searching shard {shard_id}: {e}", exc_info=True)
                continue
        
        # Sort all results by similarity score (FAISS returns squared L2 distances, lower is better)
        all_results.sort(key=lambda x: x['similarity_score'])
        
        # Take top-k results
        top_results = all_results[:query_request.k]
        
        if not top_results:
            return jsonify(QueryResponse(
                results=[],
                total_found=0,
                processing_time=start_time.elapsed_time,
                shards_searched=target_shards,
                query_vector_norm=query_vector_norm
            ).model_dump())
        
        # Fetch document details
        doc_ids = [result['document_id'] for result in top_results]
        
        with Timer("Fetching document details"):
            documents = docstore.get_documents_by_ids(doc_ids)
        
        # Create document mapping for quick lookup
        doc_map = {doc.id: doc for doc in documents}
        
        # Build response documents
        response_docs = []
        for result in top_results:
            doc_id = result['document_id']
            doc = doc_map.get(doc_id)
            
            if doc:
                # Convert similarity score (squared L2 distance to cosine similarity approximation)
                # For normalized vectors: cosine_sim ≈ 1 - (l2_distance² / 2)
                cosine_sim = max(0.0, 1.0 - (result['similarity_score'] / 2.0))
                
                response_doc = DocumentOut(
                    id=doc.id,
                    patent_id=doc.patent_id,
                    jurisdiction=doc.jurisdiction,
                    text_type=doc.text_type,
                    text=doc.text if query_request.return_text else "",
                    cpc_group=doc.cpc_group if query_request.return_metadata else None,
                    ipc_group=doc.ipc_group if query_request.return_metadata else None,
                    filing_date=doc.filing_date if query_request.return_metadata else None,
                    patent_date=doc.patent_date if query_request.return_metadata else None,
                    metadata=doc.metadata if query_request.return_metadata else None,
                    vector_id=result['vector_id'],
                    similarity_score=cosine_sim
                )
                response_docs.append(response_doc)
        
        # Create response
        response = QueryResponse(
            results=response_docs,
            total_found=len(response_docs),
            processing_time=start_time.elapsed_time,
            shards_searched=target_shards,
            query_vector_norm=query_vector_norm
        )
        
        logger.info(f"Query completed: {len(response_docs)} results in {start_time.elapsed_time:.3f}s")
        
        return jsonify(response.model_dump())
    
    except Exception as e:
        logger.error(f"Semantic query failed: {e}", exc_info=True)
        return jsonify(ErrorResponse(
            error="Semantic query failed",
            details=[{"message": str(e)}]
        ).model_dump()), 500
