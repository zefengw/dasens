"""Flask application factory and main server setup."""

import logging
import time
from flask import Flask, request, jsonify
from flask_cors import CORS

from app.config import Config, setup_logging
from app.routes import health, train, upsert, query, claim_match, doc, export_import, stats
from app.schemas.errors import ValidationErrorResponse, ErrorResponse
from app.services.embeddings import get_embedder
from app.services.faiss_index import get_faiss_manager
from app.services.shard_router import get_shard_router


logger = logging.getLogger(__name__)


def create_app() -> Flask:
    """Create and configure Flask application."""
    
    # Initialize logging
    setup_logging()
    
    app = Flask(__name__)
    
    # Configure CORS if enabled
    if Config.CORS_ENABLED:
        CORS(app)
    
    # Set up error handlers
    register_error_handlers(app)
    
    # Set up request/response middleware
    register_middleware(app)
    
    # Register blueprints
    register_blueprints(app)
    
    # Initialize services on startup
    initialize_services(app)
    
    logger.info(f"Flask application created successfully")
    return app


def register_error_handlers(app: Flask) -> None:
    """Register error handlers for the application."""
    
    @app.errorhandler(400)
    def bad_request(error):
        return jsonify(ErrorResponse(
            error="Bad Request",
            details=[{"message": str(error)}]
        ).model_dump()), 400
    
    @app.errorhandler(401)
    def unauthorized(error):
        return jsonify(ErrorResponse(
            error="Unauthorized",
            details=[{"message": "Invalid or missing API key"}]
        ).model_dump()), 401
    
    @app.errorhandler(404)
    def not_found(error):
        return jsonify(ErrorResponse(
            error="Not Found",
            details=[{"message": "Resource not found"}]
        ).model_dump()), 404
    
    @app.errorhandler(422)
    def validation_error(error):
        return jsonify(ValidationErrorResponse(
            validation_errors=[{"message": str(error)}]
        ).model_dump()), 422
    
    @app.errorhandler(500)
    def internal_error(error):
        logger.error(f"Internal server error: {error}")
        return jsonify(ErrorResponse(
            error="Internal Server Error",
            details=[{"message": "An unexpected error occurred"}]
        ).model_dump()), 500
    
    @app.errorhandler(Exception)
    def handle_exception(error):
        logger.error(f"Unhandled exception: {error}", exc_info=True)
        return jsonify(ErrorResponse(
            error="Internal Server Error",
            details=[{"message": "An unexpected error occurred"}]
        ).model_dump()), 500


def register_middleware(app: Flask) -> None:
    """Register middleware for request/response processing."""
    
    @app.before_request
    def before_request():
        """Log request start and add timing."""
        request.start_time = time.time()
        
        # Skip logging for health checks to reduce noise
        if request.endpoint != 'health.health_check':
            logger.info(f"Request started: {request.method} {request.path}")
    
    @app.after_request
    def after_request(response):
        """Log request completion with timing."""
        if hasattr(request, 'start_time'):
            duration = time.time() - request.start_time
            
            # Skip logging for health checks
            if request.endpoint != 'health.health_check':
                logger.info(f"Request completed: {request.method} {request.path} "
                          f"- Status: {response.status_code} - Duration: {duration:.3f}s")
        
        return response


def register_blueprints(app: Flask) -> None:
    """Register all route blueprints."""
    
    # Register all blueprints
    blueprints = [
        health.bp,
        train.bp,
        upsert.bp,
        query.bp,
        claim_match.bp,
        doc.bp,
        export_import.bp,
        stats.bp
    ]
    
    for blueprint in blueprints:
        app.register_blueprint(blueprint)
        logger.debug(f"Registered blueprint: {blueprint.name}")


def initialize_services(app: Flask) -> None:
    """Initialize services and load existing shards."""
    
    def startup():
        """Initialize services on application start."""
        logger.info("Initializing services...")
        
        try:
            # Initialize embedder (this will load the model on first use)
            embedder = get_embedder()
            logger.info(f"Embedder initialized: {embedder.model_name}")
            
            # Initialize FAISS manager and set dimensions
            faiss_manager = get_faiss_manager()
            faiss_manager.set_dimensions(embedder.dimensions)
            logger.info(f"FAISS manager initialized with {embedder.dimensions} dimensions")
            
            # Load existing shards
            results = faiss_manager.load_all_shards(use_mmap=True)
            if results:
                logger.info(f"Loaded {len(results)} existing shards")
                
                # Register loaded shards with router
                shard_router = get_shard_router()
                for shard_id, result in results.items():
                    if 'error' not in result:
                        shard_router.register_shard(shard_id)
                        logger.info(f"Registered shard {shard_id}: {result.get('total_vectors', 0)} vectors")
            else:
                logger.info("No existing shards found")
            
            logger.info("Service initialization complete")
            
        except Exception as e:
            logger.error(f"Failed to initialize services: {e}", exc_info=True)
            raise
    
    # Run startup immediately for newer Flask versions
    app.before_request_funcs.setdefault(None, []).append(
        lambda: startup() if not hasattr(app, '_services_initialized') else None
    )
    
    # Mark as initialized to avoid multiple runs
    @app.before_request
    def mark_initialized():
        if not hasattr(app, '_services_initialized'):
            startup()
            app._services_initialized = True


# For development/testing
if __name__ == '__main__':
    app = create_app()
    app.run(
        host=Config.HOST,
        port=Config.PORT,
        debug=Config.DEBUG
    )
