"""Batch upsert endpoint for documents."""

import logging
import numpy as np
from flask import Blueprint, request, jsonify
from pydantic import ValidationError

from app.config import require_api_key, Config
from app.schemas.models import UpsertBatchRequest, UpsertBatchResponse, DocumentIn
from app.schemas.errors import ErrorResponse, ValidationErrorResponse
from app.services.embeddings import get_embedder
from app.services.faiss_index import get_faiss_manager
from app.services.shard_router import get_shard_router
from app.services.docstore import DocStore
from app.services.utils import Timer


logger = logging.getLogger(__name__)
bp = Blueprint('upsert', __name__)


@bp.route('/upsert_batch', methods=['POST'])
@require_api_key
def upsert_batch():
    """Batch upsert documents with embedding and indexing."""
    
    try:
        # Parse and validate request
        request_data = request.get_json()
        if not request_data:
            return jsonify(ErrorResponse(error="No JSON data provided").model_dump()), 400
        
        # Handle both direct document array and wrapped format
        if isinstance(request_data, list):
            # Direct array of documents
            request_data = {"documents": request_data}
        
        try:
            upsert_request = UpsertBatchRequest(**request_data)
        except ValidationError as e:
            return jsonify(ValidationErrorResponse(
                validation_errors=[{"field": str(err["loc"]), "message": err["msg"]} for err in e.errors()]
            ).model_dump()), 422
        
        # Validate batch size
        if len(upsert_request.documents) > Config.BATCH_SIZE_LIMIT:
            return jsonify(ErrorResponse(
                error=f"Batch size {len(upsert_request.documents)} exceeds limit {Config.BATCH_SIZE_LIMIT}"
            ).model_dump()), 400
        
        # Get services
        embedder = get_embedder()
        faiss_manager = get_faiss_manager()
        shard_router = get_shard_router()
        docstore = DocStore()
        
        logger.info(f"Processing batch upsert of {len(upsert_request.documents)} documents")
        
        start_time = Timer("Batch upsert")
        
        # Store documents in docstore first (using fast INSERT for fresh data)
        with Timer("Storing documents in docstore"):
            inserted, updated, errors = docstore.upsert_documents(upsert_request.documents, fresh_data=True)
        
        # Group documents by shard
        shard_groups = {}
        for doc in upsert_request.documents:
            shard_id = upsert_request.shard_id or shard_router.determine_shard_for_document(doc)
            
            if shard_id not in shard_groups:
                shard_groups[shard_id] = []
            shard_groups[shard_id].append(doc)
        
        logger.info(f"Documents grouped into {len(shard_groups)} shards: {list(shard_groups.keys())}")
        
        # Process each shard
        total_indexed = 0
        
        for shard_id, shard_docs in shard_groups.items():
            try:
                # Filter documents that should be embedded (only pre-selected types for performance)
                # Note: 'claim' type documents will be embedded during training phase for better performance
                embed_types = ['title', 'abstract', 'independent_claim']
                docs_to_embed = [doc for doc in shard_docs if doc.text_type in embed_types]
                
                if not docs_to_embed:
                    logger.info(f"No documents to embed for shard {shard_id}")
                    continue
                
                logger.info(f"Embedding {len(docs_to_embed)} documents for shard {shard_id}")
                
                # Get or create shard
                shard = faiss_manager.get_or_create_shard(shard_id)
                
                # Check if shard is trained
                if not shard.is_trained and not shard.is_loaded:
                    logger.warning(f"Shard {shard_id} is not trained, skipping indexing")
                    continue
                
                # Load shard if not already loaded
                if not shard.is_loaded:
                    shard.load(use_mmap=True)
                
                # Extract texts and embed them
                texts = [doc.text for doc in docs_to_embed]
                
                with Timer(f"Embedding {len(texts)} texts for shard {shard_id}"):
                    embeddings = embedder.encode(texts)
                
                # Generate vector IDs (use current total + offset)
                start_vector_id = shard.total_vectors
                vector_ids = np.arange(start_vector_id, start_vector_id + len(docs_to_embed), dtype=np.int64)
                
                # Add vectors to FAISS index
                with Timer(f"Adding {len(embeddings)} vectors to shard {shard_id}"):
                    added_count = shard.add_with_ids(embeddings, vector_ids)
                    total_indexed += added_count
                
                # Store vector mappings in docstore
                with Timer("Storing vector mappings"):
                    for i, doc in enumerate(docs_to_embed):
                        docstore.add_vector_mapping(doc.id, vector_ids[i], shard_id)
                
                # Register shard with router if not already registered
                shard_router.register_shard(shard_id)
                
                logger.info(f"Successfully indexed {added_count} vectors in shard {shard_id}")
                
            except Exception as e:
                error_msg = f"Failed to process shard {shard_id}: {str(e)}"
                logger.error(error_msg, exc_info=True)
                errors.append(error_msg)
        
        # Determine primary shard for response
        primary_shard = upsert_request.shard_id or list(shard_groups.keys())[0] if shard_groups else "unknown"
        
        # Create response
        # Periodic database maintenance for sustained performance (simplified)
        if inserted % 1000 == 0 and inserted > 0:  # Every 1000 documents in this batch
            logger.info("Performing periodic database maintenance")
            try:
                docstore.maintenance_optimize()
            except Exception as e:
                logger.warning(f"Database maintenance failed: {e}")
        
        response = UpsertBatchResponse(
            inserted=inserted,
            updated=updated,
            errors=errors,
            shard_id=primary_shard,
            processing_time=start_time.elapsed_time
        )
        
        logger.info(f"Batch upsert completed: {inserted} inserted, {updated} updated, "
                   f"{total_indexed} indexed, {len(errors)} errors")
        
        return jsonify(response.model_dump())
    
    except Exception as e:
        logger.error(f"Batch upsert failed: {e}", exc_info=True)
        return jsonify(ErrorResponse(
            error="Batch upsert failed",
            details=[{"message": str(e)}]
        ).model_dump()), 500
