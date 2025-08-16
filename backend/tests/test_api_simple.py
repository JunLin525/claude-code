"""
Simple API tests that avoid complex mocking and focus on basic functionality.
"""

import pytest
from unittest.mock import patch, Mock, MagicMock
from fastapi.testclient import TestClient
from fastapi import status


@pytest.mark.api
class TestSimpleAPIEndpoints:
    """Simple API tests with minimal mocking"""
    
    def test_index_endpoint_basic(self):
        """Test index endpoint serves something"""
        # Create a test app with mocked RAG system
        with patch('app.rag_system') as mock_rag:
            mock_rag.get_course_analytics.return_value = {
                "total_courses": 0,
                "course_titles": []
            }
            
            from app import app
            client = TestClient(app)
            
            response = client.get('/')
            assert response.status_code in [200, 404]  # Either serves frontend or returns 404
    
    def test_courses_endpoint_mocked(self):
        """Test courses endpoint with mocked RAG system"""
        with patch('app.rag_system') as mock_rag:
            mock_rag.get_course_analytics.return_value = {
                "total_courses": 2,
                "course_titles": ["Course 1", "Course 2"]
            }
            
            from app import app
            client = TestClient(app)
            
            response = client.get('/api/courses')
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["total_courses"] == 2
            assert data["course_titles"] == ["Course 1", "Course 2"]
    
    def test_query_endpoint_mocked(self):
        """Test query endpoint with mocked RAG system"""
        with patch('app.rag_system') as mock_rag:
            mock_rag.query.return_value = (
                "This is a test response",
                [{"text": "source", "url": "http://example.com"}]
            )
            mock_rag.session_manager.create_session.return_value = "test_session_123"
            
            from app import app
            client = TestClient(app)
            
            query_data = {
                "query": "What is lesson 1 about?",
                "session_id": "test_session"
            }
            
            response = client.post('/api/query', json=query_data)
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["answer"] == "This is a test response"
            assert data["session_id"] == "test_session"
            assert len(data["sources"]) == 1
    
    def test_query_endpoint_without_session(self):
        """Test query endpoint creates session when none provided"""
        with patch('app.rag_system') as mock_rag:
            mock_rag.query.return_value = ("Response", [])
            mock_rag.session_manager.create_session.return_value = "generated_session"
            
            from app import app
            client = TestClient(app)
            
            query_data = {"query": "Test question"}
            
            response = client.post('/api/query', json=query_data)
            
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["session_id"] == "generated_session"
            mock_rag.session_manager.create_session.assert_called_once()
    
    def test_query_endpoint_validation_error(self):
        """Test query endpoint validation"""
        with patch('app.rag_system'):
            from app import app
            client = TestClient(app)
            
            # Missing query field
            response = client.post('/api/query', json={"session_id": "test"})
            assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    
    def test_query_endpoint_internal_error(self):
        """Test query endpoint error handling"""
        with patch('app.rag_system') as mock_rag:
            mock_rag.query.side_effect = Exception("Test error")
            
            from app import app
            client = TestClient(app)
            
            query_data = {"query": "Test", "session_id": "test"}
            
            response = client.post('/api/query', json=query_data)
            
            assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
            assert "Test error" in response.json()["detail"]
    
    def test_courses_endpoint_error(self):
        """Test courses endpoint error handling"""
        with patch('app.rag_system') as mock_rag:
            mock_rag.get_course_analytics.side_effect = Exception("Database error")
            
            from app import app
            client = TestClient(app)
            
            response = client.get('/api/courses')
            
            assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
            assert "Database error" in response.json()["detail"]


@pytest.mark.api
class TestAPIRequestValidation:
    """Test API request validation without complex setup"""
    
    def test_malformed_json(self):
        """Test malformed JSON handling"""
        with patch('app.rag_system'):
            from app import app
            client = TestClient(app)
            
            response = client.post(
                '/api/query',
                data="invalid json",
                headers={'Content-Type': 'application/json'}
            )
            
            assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    
    def test_empty_query(self):
        """Test empty query handling"""
        with patch('app.rag_system') as mock_rag:
            mock_rag.query.return_value = ("Empty query response", [])
            
            from app import app
            client = TestClient(app)
            
            query_data = {"query": "", "session_id": "test"}
            
            response = client.post('/api/query', json=query_data)
            
            # Empty string is valid for FastAPI but might be handled by business logic
            assert response.status_code in [200, 422, 400]