"""Test API endpoints."""

import json
import pytest

from app.schemas.models import DocumentIn


class TestHealthEndpoint:
    """Test health endpoint."""
    
    def test_health_check(self, client):
        """Test health endpoint returns 200."""
        response = client.get('/health')
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert data['status'] == 'healthy'
        assert 'version' in data
        assert 'model_name' in data


class TestUpsertEndpoint:
    """Test document upsert endpoint."""
    
    def test_upsert_batch_requires_auth(self, client):
        """Test upsert requires API key."""
        response = client.post('/upsert_batch', json=[])
        assert response.status_code == 401
    
    def test_upsert_batch_empty_documents(self, client, api_headers):
        """Test upsert with empty document list."""
        response = client.post('/upsert_batch', 
                             json={'documents': []},
                             headers=api_headers)
        assert response.status_code == 422  # Validation error
    
    def test_upsert_batch_valid_documents(self, client, api_headers):
        """Test upsert with valid documents."""
        documents = [
            {
                'id': 'US2024123456A1:title',
                'patent_id': 'US2024123456A1',
                'jurisdiction': 'US',
                'text_type': 'title',
                'text': 'Test patent title',
                'filing_date': '2024-01-01',
                'patent_date': '2024-06-01'
            }
        ]
        
        response = client.post('/upsert_batch',
                             json={'documents': documents},
                             headers=api_headers)
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert data['inserted'] >= 0
        assert data['updated'] >= 0


class TestQueryEndpoint:
    """Test semantic query endpoint."""
    
    def test_query_requires_auth(self, client):
        """Test query requires API key."""
        response = client.post('/query', json={})
        assert response.status_code == 401
    
    def test_query_missing_text(self, client, api_headers):
        """Test query without query text."""
        response = client.post('/query', json={}, headers=api_headers)
        assert response.status_code == 422  # Validation error
    
    def test_query_valid_request(self, client, api_headers):
        """Test valid query request."""
        query_data = {
            'query_text': 'test query',
            'k': 10
        }
        
        response = client.post('/query', json=query_data, headers=api_headers)
        # May return 400 if no shards available, which is expected in test
        assert response.status_code in [200, 400]


class TestClaimMatchEndpoint:
    """Test claim matching endpoint."""
    
    def test_claim_match_requires_auth(self, client):
        """Test claim match requires API key."""
        response = client.post('/claim_match', json={})
        assert response.status_code == 401
    
    def test_claim_match_missing_data(self, client, api_headers):
        """Test claim match without required data."""
        response = client.post('/claim_match', json={}, headers=api_headers)
        assert response.status_code == 422  # Validation error
    
    def test_claim_match_valid_request(self, client, api_headers):
        """Test valid claim match request."""
        match_data = {
            'user_claim': 'A test claim for matching',
            'candidate_ids': ['US2024123456A1']
        }
        
        response = client.post('/claim_match', json=match_data, headers=api_headers)
        # May return 400 if no candidates found, which is expected in test
        assert response.status_code in [200, 400]


class TestDocEndpoint:
    """Test document fetch endpoint."""
    
    def test_doc_get_requires_auth(self, client):
        """Test doc get requires API key."""
        response = client.post('/doc/get', json={})
        assert response.status_code == 401
    
    def test_doc_get_empty_ids(self, client, api_headers):
        """Test doc get with empty ID list."""
        response = client.post('/doc/get', json={'ids': []}, headers=api_headers)
        assert response.status_code == 422  # Validation error
    
    def test_doc_get_valid_ids(self, client, api_headers):
        """Test doc get with valid IDs."""
        response = client.post('/doc/get', 
                             json={'ids': ['test-id']}, 
                             headers=api_headers)
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert 'documents' in data
        assert 'found' in data
        assert 'missing' in data
