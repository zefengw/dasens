"""Test configuration and fixtures."""

import pytest
import tempfile
import shutil
from pathlib import Path

from app.server import create_app
from app.config import Config
from app.services.docstore import DocStore
from app.services.embeddings import reset_embedder
from app.services.rankers import reset_rankers


@pytest.fixture(scope="session")
def temp_dir():
    """Create temporary directory for tests."""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture(scope="function")
def test_config(temp_dir):
    """Test configuration with temporary paths."""
    # Backup original config
    original_paths = {
        'INDEX_ROOT': Config.INDEX_ROOT,
        'DOCSTORE_PATH': Config.DOCSTORE_PATH,
        'EMBEDDING_CACHE_PATH': Config.EMBEDDING_CACHE_PATH
    }
    
    # Set test paths
    Config.INDEX_ROOT = temp_dir / "faiss"
    Config.DOCSTORE_PATH = temp_dir / "docstore" / "test.sqlite"
    Config.EMBEDDING_CACHE_PATH = temp_dir / "cache" / "test.lmdb"
    
    # Ensure directories exist
    Config.ensure_directories()
    
    yield Config
    
    # Restore original config
    for key, value in original_paths.items():
        setattr(Config, key, value)


@pytest.fixture(scope="function")
def app(test_config):
    """Create test Flask app."""
    app = create_app()
    app.config['TESTING'] = True
    app.config['API_KEY'] = 'test-api-key'
    
    # Reset global services
    reset_embedder()
    reset_rankers()
    
    return app


@pytest.fixture(scope="function")
def client(app):
    """Create test client."""
    return app.test_client()


@pytest.fixture(scope="function")
def docstore(test_config):
    """Create test docstore."""
    return DocStore()


@pytest.fixture(scope="function")
def api_headers():
    """Standard API headers for tests."""
    return {
        'X-API-Key': 'test-api-key',
        'Content-Type': 'application/json'
    }
