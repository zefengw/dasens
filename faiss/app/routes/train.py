"""Training endpoint for FAISS indexes."""

import logging
import numpy as np
from flask import Blueprint, request, jsonify
from pydantic import ValidationError

from app.config import require_api_key
from app.schemas.models import TrainRequest, TrainResponse
from app.schemas.errors import ErrorResponse, ValidationErrorResponse
from app.services.embeddings import get_embedder
from app.services.faiss_index import get_faiss_manager
from app.services.shard_router import get_shard_router
from app.services.docstore import DocStore
from app.services.utils import Timer


logger = logging.getLogger(__name__)
bp = Blueprint('train', __name__)


@bp.route('/train', methods=['POST'])
@require_api_key
def train_shard():
    """Train a FAISS shard with sample vectors."""
    
    try:
        # Parse and validate request
        request_data = request.get_json()
        if not request_data:
            return jsonify(ErrorResponse(error="No JSON data provided").model_dump()), 400
        
        try:
            train_request = TrainRequest(**request_data)
        except ValidationError as e:
            return jsonify(ValidationErrorResponse(
                validation_errors=[{"field": err["loc"][0], "message": err["msg"]} for err in e.errors()]
            ).model_dump()), 422
        
        # Get services
        embedder = get_embedder()
        faiss_manager = get_faiss_manager()
        shard_router = get_shard_router()
        docstore = DocStore()
        
        logger.info(f"Training request for shard {train_request.shard_id}")
        
        # Check if shard already exists and force_retrain is False
        shard = faiss_manager.get_or_create_shard(train_request.shard_id)
        if (shard.is_trained or shard.is_loaded) and not train_request.force_retrain:
            return jsonify(ErrorResponse(
                error=f"Shard {train_request.shard_id} already trained. Use force_retrain=true to retrain."
            ).model_dump()), 400
        
        # Import configuration for batch processing
        from app.config import Config
        
        # Get documents for training (only pre-embedded types)
        embed_types = ['title', 'abstract', 'independent_claim', 'claim']
        
        # Count total documents to process for this specific shard
        with Timer("Counting documents for training"):
            total_docs = docstore.count_documents_for_embedding(embed_types, train_request.shard_id)
        
        if total_docs == 0:
            return jsonify(ErrorResponse(
                error=f"No documents found for training shard {train_request.shard_id}"
            ).model_dump()), 400
        
        logger.info(f"Found {total_docs} total documents for embedding")
        
        # Collect training samples first for FAISS training
        training_vectors = []
        training_docs_collected = 0
        batch_size = Config.TRAINING_BATCH_SIZE
        embedding_batch_size = Config.EMBEDDING_BATCH_SIZE
        
        logger.info(f"Phase 1: Collecting sample vectors for FAISS training (target: {train_request.sample_size})")
        
        # Phase 1: Collect sample vectors for training the index
        for batch_num, batch_docs in enumerate(docstore.get_documents_for_embedding_batched(embed_types, train_request.shard_id, batch_size)):
            if len(training_vectors) >= train_request.sample_size:
                break  # We have enough samples
                
            # Documents are already filtered by shard at the database level
            if not batch_docs:
                continue
                
            logger.info(f"Batch {batch_num + 1}: Processing {len(batch_docs)} documents for shard {train_request.shard_id}")
            
            # Embed documents in smaller sub-batches
            texts = [doc.text for doc in batch_docs]
            batch_embeddings = []
            
            for i in range(0, len(texts), embedding_batch_size):
                sub_batch_texts = texts[i:i + embedding_batch_size]
                try:
                    sub_embeddings = embedder.encode(sub_batch_texts)
                    batch_embeddings.extend(sub_embeddings)
                    logger.info(f"  Embedded {len(sub_embeddings)} texts ({i + len(sub_embeddings)}/{len(texts)} in batch)")
                except Exception as e:
                    logger.error(f"Failed to embed sub-batch: {e}")
                    continue
            
            # Add to training set
            training_vectors.extend(batch_embeddings)
            training_docs_collected += len(batch_docs)
            
            logger.info(f"Collected {len(training_vectors)} vectors so far ({training_docs_collected} docs processed)")
        
        if not training_vectors:
            return jsonify(ErrorResponse(
                error=f"No valid documents found for shard {train_request.shard_id}"
            ).model_dump()), 400
        
        # Sample vectors for training if we have too many
        actual_sample_size = min(train_request.sample_size, len(training_vectors))
        if actual_sample_size < len(training_vectors):
            logger.info(f"Sampling {actual_sample_size} vectors from {len(training_vectors)} for training")
            indices = np.random.choice(len(training_vectors), size=actual_sample_size, replace=False)
            train_vectors = np.array(training_vectors)[indices]
        else:
            train_vectors = np.array(training_vectors)
        
        # Train the index
        try:
            logger.info(f"Phase 2: Training FAISS index for shard {train_request.shard_id} with {len(train_vectors)} vectors")
            with Timer(f"Training FAISS index for {train_request.shard_id}"):
                train_result = shard.train(train_vectors, train_request.params)
            logger.info(f"FAISS training completed successfully")
        except Exception as e:
            logger.error(f"FAISS training failed: {e}", exc_info=True)
            return jsonify(ErrorResponse(
                error=f"FAISS training failed: {str(e)}"
            ).model_dump()), 500
        
        # Phase 3: Add all vectors to the trained index in batches
        logger.info(f"Phase 3: Adding all vectors to trained index in batches")
        
        total_added = 0
        current_vector_id = 0
        
        for batch_num, batch_docs in enumerate(docstore.get_documents_for_embedding_batched(embed_types, train_request.shard_id, batch_size)):
            # Documents are already filtered by shard at the database level
            if not batch_docs:
                continue
            
            logger.info(f"Adding batch {batch_num + 1}: {len(batch_docs)} documents")
            
            # Embed documents in smaller sub-batches
            texts = [doc.text for doc in batch_docs]
            batch_embeddings = []
            
            for i in range(0, len(texts), embedding_batch_size):
                sub_batch_texts = texts[i:i + embedding_batch_size]
                try:
                    sub_embeddings = embedder.encode(sub_batch_texts)
                    batch_embeddings.extend(sub_embeddings)
                except Exception as e:
                    logger.error(f"Failed to embed sub-batch during indexing: {e}")
                    continue
            
            if not batch_embeddings:
                continue
                
            # Add vectors to index
            try:
                batch_embeddings = np.array(batch_embeddings)
                vector_ids = np.arange(current_vector_id, current_vector_id + len(batch_embeddings), dtype=np.int64)
                shard.add_with_ids(batch_embeddings, vector_ids)
                
                # Store vector mappings
                for i, doc in enumerate(batch_docs):
                    if i < len(vector_ids):  # Safety check
                        docstore.add_vector_mapping(doc.id, vector_ids[i], train_request.shard_id)
                
                total_added += len(batch_embeddings)
                current_vector_id += len(batch_embeddings)
                
                logger.info(f"Added {len(batch_embeddings)} vectors (total: {total_added})")
                
            except Exception as e:
                logger.error(f"Failed to add batch to index: {e}")
                continue
        
        logger.info(f"Successfully added {total_added} total vectors to index")
        
        # Register shard with router
        shard_router.register_shard(train_request.shard_id)
        
        # Create response
        response = TrainResponse(
            shard_id=train_request.shard_id,
            vectors_sampled=len(train_vectors),
            training_time=train_result.get('training_time', 0),
            index_size_mb=train_result.get('index_size_mb', 0),
            nlist=train_result.get('nlist', 0),
            success=True
        )
        
        logger.info(f"Training completed for shard {train_request.shard_id}: {total_added} vectors indexed")
        
        return jsonify(response.model_dump())
    
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        return jsonify(ErrorResponse(
            error="Training failed",
            details=[{"message": str(e)}]
        ).model_dump()), 500
