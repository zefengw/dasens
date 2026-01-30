"""Health check endpoint."""

import time
from flask import Blueprint, jsonify
from app.schemas.models import HealthResponse
from app.config import Config
from app.services.embeddings import get_embedder
from app.services.faiss_index import get_faiss_manager
from app.services.shard_router import get_shard_router
from app import __version__


bp = Blueprint('health', __name__)

# Track startup time for uptime calculation
startup_time = time.time()


@bp.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint - no authentication required."""
    
    try:
        # Get service instances
        embedder = get_embedder()
        faiss_manager = get_faiss_manager()
        shard_router = get_shard_router()
        
        # Get loaded shards
        loaded_shards = faiss_manager.get_loaded_shards()
        
        # Calculate total vectors across all shards
        total_vectors = 0
        shard_stats = faiss_manager.get_shard_stats()
        for shard_id, stats in shard_stats.items():
            if stats.get('is_loaded') or stats.get('is_trained'):
                total_vectors += stats.get('total_vectors', 0)
        
        # Calculate uptime
        uptime_seconds = time.time() - startup_time
        
        # Create health response
        health_response = HealthResponse(
            status="healthy",
            version=__version__,
            model_name=embedder.model_name,
            model_dimensions=embedder.dimensions if embedder.model else 0,
            loaded_shards=loaded_shards,
            total_vectors=total_vectors,
            nprobe_default=Config.NPROBE_DEFAULT,
            memory_mapped=True,  # We use memory mapping by default
            uptime_seconds=uptime_seconds,
            config=Config.get_dict()
        )
        
        return jsonify(health_response.model_dump())
    
    except Exception as e:
        # Return unhealthy status
        return jsonify({
            "status": "unhealthy",
            "error": str(e),
            "version": __version__,
            "uptime_seconds": time.time() - startup_time
        }), 503
