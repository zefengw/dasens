"""Configuration management for the patentability checker backend."""

import os
import logging
import json
from pathlib import Path
from typing import Optional, Dict, Any
from dotenv import load_dotenv

# Load environment variables from .env file if it exists
load_dotenv()


class Config:
    """Application configuration class."""
    
    # API Configuration
    API_KEY: str = os.getenv('API_KEY', 'change-me-in-production')
    HOST: str = os.getenv('HOST', '0.0.0.0')
    PORT: int = int(os.getenv('PORT', '8080'))
    DEBUG: bool = os.getenv('DEBUG', 'false').lower() == 'true'
    CORS_ENABLED: bool = os.getenv('CORS_ENABLED', 'false').lower() == 'true'
    
    # Embedding Configuration
    EMBED_MODEL_NAME: str = os.getenv('EMBED_MODEL_NAME', 'sentence-transformers/all-MiniLM-L6-v2')
    EMBED_BATCH_SIZE: int = int(os.getenv('EMBED_BATCH_SIZE', '64'))
    EMBED_CACHE_SIZE: int = int(os.getenv('EMBED_CACHE_SIZE', '100000'))
    
    # FAISS Configuration
    INDEX_ROOT: Path = Path(os.getenv('INDEX_ROOT', './data/faiss'))
    NPROBE_DEFAULT: int = int(os.getenv('NPROBE_DEFAULT', '64'))
    SHARDS: str = os.getenv('SHARDS', 'auto')
    
    # Database Configuration
    DOCSTORE_PATH: Path = Path(os.getenv('DOCSTORE_PATH', './data/docstore/patents.sqlite'))
    EMBEDDING_CACHE_PATH: Path = Path(os.getenv('EMBEDDING_CACHE_PATH', './data/cache/embeddings.lmdb'))
    
    # Performance Configuration
    MAX_WORKERS: int = int(os.getenv('MAX_WORKERS', '4'))
    SEARCH_TIMEOUT: int = int(os.getenv('SEARCH_TIMEOUT', '30'))
    BATCH_SIZE_LIMIT: int = int(os.getenv('BATCH_SIZE_LIMIT', '5000'))
    
    # Training Configuration
    TRAINING_TIMEOUT: int = int(os.getenv('TRAINING_TIMEOUT', '3600'))  # 1 hour for training
    TRAINING_BATCH_SIZE: int = int(os.getenv('TRAINING_BATCH_SIZE', '10000'))  # Documents per batch
    EMBEDDING_BATCH_SIZE: int = int(os.getenv('EMBEDDING_BATCH_SIZE', '1000'))  # Embeddings per batch
    
    # Logging Configuration
    LOG_LEVEL: str = os.getenv('LOG_LEVEL', 'INFO')
    LOG_FORMAT: str = os.getenv('LOG_FORMAT', 'json')
    
    @classmethod
    def ensure_directories(cls) -> None:
        """Ensure all required directories exist."""
        cls.INDEX_ROOT.mkdir(parents=True, exist_ok=True)
        cls.DOCSTORE_PATH.parent.mkdir(parents=True, exist_ok=True)
        cls.EMBEDDING_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def validate(cls) -> None:
        """Validate configuration settings."""
        if cls.API_KEY == 'change-me-in-production':
            logging.warning("Using default API key - change this in production!")
        
        if cls.EMBED_BATCH_SIZE <= 0:
            raise ValueError("EMBED_BATCH_SIZE must be positive")
        
        if cls.NPROBE_DEFAULT <= 0:
            raise ValueError("NPROBE_DEFAULT must be positive")
    
    @classmethod
    def get_dict(cls) -> Dict[str, Any]:
        """Get configuration as dictionary."""
        return {
            'api_key_set': bool(cls.API_KEY and cls.API_KEY != 'change-me-in-production'),
            'host': cls.HOST,
            'port': cls.PORT,
            'debug': cls.DEBUG,
            'cors_enabled': cls.CORS_ENABLED,
            'embed_model': cls.EMBED_MODEL_NAME,
            'embed_batch_size': cls.EMBED_BATCH_SIZE,
            'index_root': str(cls.INDEX_ROOT),
            'nprobe_default': cls.NPROBE_DEFAULT,
            'docstore_path': str(cls.DOCSTORE_PATH),
            'max_workers': cls.MAX_WORKERS,
            'search_timeout': cls.SEARCH_TIMEOUT,
            'log_level': cls.LOG_LEVEL
        }


def setup_logging() -> None:
    """Setup logging configuration."""
    level = getattr(logging, Config.LOG_LEVEL.upper())
    
    if Config.LOG_FORMAT.lower() == 'json':
        # JSON logging format for production
        logging.basicConfig(
            level=level,
            format='{"timestamp": "%(asctime)s", "level": "%(levelname)s", "module": "%(name)s", "message": "%(message)s"}',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
    else:
        # Standard logging format for development
        logging.basicConfig(
            level=level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )


def require_api_key(f):
    """Decorator to require API key authentication."""
    from functools import wraps
    from flask import request, jsonify
    
    @wraps(f)
    def decorated_function(*args, **kwargs):
        api_key = request.headers.get('X-API-Key')
        
        if not api_key:
            return jsonify({'error': 'Missing X-API-Key header'}), 401
        
        if api_key != Config.API_KEY:
            return jsonify({'error': 'Invalid API key'}), 401
        
        return f(*args, **kwargs)
    
    return decorated_function


# Initialize directories and validate config on import
Config.ensure_directories()
Config.validate()
setup_logging()
