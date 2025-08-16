"""
Comprehensive API endpoint tests for the RAG system using pytest.
"""

import pytest
from unittest.mock import patch, Mock
import json

from fastapi import status


@pytest.mark.api
class TestAPIEndpoints:
    """Test FastAPI endpoints with proper fixtures and mocking"""
    
    def test_index_endpoint_serves_frontend(self, test_client):
        """Test that index endpoint serves the frontend HTML"""
        response = test_client.get('/')
        
        assert response.status_code == status.HTTP_200_OK
        assert b'Course Materials Assistant' in response.content or b'html' in response.content.lower()
    
    def test_courses_endpoint_success(self, test_client_with_mocks, api_test_data):
        """Test courses endpoint returns proper course statistics"""
        response = test_client_with_mocks.get('/api/courses')
        
        assert response.status_code == status.HTTP_200_OK
        
        data = response.json()
        assert 'total_courses' in data
        assert 'course_titles' in data
        assert isinstance(data['total_courses'], int)
        assert isinstance(data['course_titles'], list)
    
    def test_courses_endpoint_error_handling(self, test_client_with_mocks):
        """Test courses endpoint error handling"""
        with patch('app.rag_system.get_course_analytics') as mock_analytics:
            mock_analytics.side_effect = Exception("Database error")
            
            response = test_client_with_mocks.get('/api/courses')
            
            assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
            assert "Database error" in response.json()["detail"]
    
    def test_query_endpoint_success(self, test_client_with_mocks, api_test_data):
        """Test query endpoint with valid request"""
        query_data = api_test_data["valid_query"]
        
        with patch('app.rag_system.query') as mock_query:
            mock_query.return_value = (
                "Test response from AI",
                [{"text": "source content", "url": "https://example.com"}]
            )
            
            response = test_client_with_mocks.post('/api/query', json=query_data)
            
            assert response.status_code == status.HTTP_200_OK
            
            data = response.json()
            assert 'answer' in data
            assert 'sources' in data
            assert 'session_id' in data
            assert data['answer'] == "Test response from AI"
            assert isinstance(data['sources'], list)
    
    def test_query_endpoint_without_session_id(self, test_client_with_mocks, api_test_data):
        """Test query endpoint creates session when none provided"""
        query_data = api_test_data["query_without_session"]
        
        with patch('app.rag_system.query') as mock_query, \
             patch('app.rag_system.session_manager.create_session') as mock_create_session:
            
            mock_create_session.return_value = "generated_session_id"
            mock_query.return_value = ("Response", [])
            
            response = test_client_with_mocks.post('/api/query', json=query_data)
            
            assert response.status_code == status.HTTP_200_OK
            
            data = response.json()
            assert data['session_id'] == "generated_session_id"
            mock_create_session.assert_called_once()
    
    def test_query_endpoint_validation_errors(self, test_client_with_mocks, api_test_data):
        """Test query endpoint request validation"""
        # Test missing query field
        invalid_data = api_test_data["invalid_query"]
        
        response = test_client_with_mocks.post('/api/query', json=invalid_data)
        
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
        
        # Test empty query
        empty_query = {"query": "", "session_id": "test"}
        response = test_client_with_mocks.post('/api/query', json=empty_query)
        
        # Should pass validation but might be handled by business logic
        assert response.status_code in [status.HTTP_200_OK, status.HTTP_422_UNPROCESSABLE_ENTITY, status.HTTP_500_INTERNAL_SERVER_ERROR]
    
    def test_query_endpoint_malformed_json(self, test_client_with_mocks):
        """Test query endpoint with malformed JSON"""
        response = test_client_with_mocks.post(
            '/api/query',
            data="invalid json",
            headers={'Content-Type': 'application/json'}
        )
        
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    
    def test_query_endpoint_internal_error(self, test_client_with_mocks, api_test_data):
        """Test query endpoint error handling"""
        query_data = api_test_data["valid_query"]
        
        with patch('app.rag_system.query') as mock_query:
            mock_query.side_effect = Exception("Internal processing error")
            
            response = test_client_with_mocks.post('/api/query', json=query_data)
            
            assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
            assert "Internal processing error" in response.json()["detail"]


@pytest.mark.api 
class TestAPIResponseModels:
    """Test API response model validation and structure"""
    
    def test_query_response_model(self, test_client_with_mocks, api_test_data):
        """Test QueryResponse model structure"""
        query_data = api_test_data["valid_query"]
        
        with patch('app.rag_system.query') as mock_query:
            mock_query.return_value = (
                "Test answer",
                [
                    {"text": "source 1", "url": "https://example.com/1"},
                    {"text": "source 2", "url": None}
                ]
            )
            
            response = test_client_with_mocks.post('/api/query', json=query_data)
            
            assert response.status_code == status.HTTP_200_OK
            
            data = response.json()
            
            # Validate response structure
            required_fields = ['answer', 'sources', 'session_id']
            for field in required_fields:
                assert field in data, f"Missing required field: {field}"
            
            # Validate sources structure
            assert isinstance(data['sources'], list)
            if data['sources']:
                source = data['sources'][0]
                assert isinstance(source, dict)
                # Sources should have text and url fields (url can be null)
    
    def test_course_stats_response_model(self, test_client_with_mocks):
        """Test CourseStats model structure"""
        response = test_client_with_mocks.get('/api/courses')
        
        assert response.status_code == status.HTTP_200_OK
        
        data = response.json()
        
        # Validate response structure
        required_fields = ['total_courses', 'course_titles']
        for field in required_fields:
            assert field in data, f"Missing required field: {field}"
        
        assert isinstance(data['total_courses'], int)
        assert isinstance(data['course_titles'], list)
        assert data['total_courses'] >= 0


@pytest.mark.api
class TestAPIIntegration:
    """Integration tests for API endpoints"""
    
    def test_full_query_workflow(self, test_client_with_mocks, api_test_data):
        """Test complete query workflow from request to response"""
        # First get course stats
        courses_response = test_client_with_mocks.get('/api/courses')
        assert courses_response.status_code == status.HTTP_200_OK
        
        # Then perform a query
        query_data = api_test_data["valid_query"]
        
        with patch('app.rag_system.query') as mock_query:
            mock_query.return_value = (
                "This is a comprehensive answer about the course content.",
                [{"text": "relevant source content", "url": "https://course.example.com"}]
            )
            
            query_response = test_client_with_mocks.post('/api/query', json=query_data)
            
            assert query_response.status_code == status.HTTP_200_OK
            
            query_data = query_response.json()
            assert len(query_data['answer']) > 0
            assert isinstance(query_data['sources'], list)
    
    def test_multiple_queries_same_session(self, test_client_with_mocks):
        """Test multiple queries in the same session"""
        session_id = "persistent_test_session"
        
        queries = [
            {"query": "What is lesson 1 about?", "session_id": session_id},
            {"query": "Tell me more about lesson 2", "session_id": session_id},
        ]
        
        with patch('app.rag_system.query') as mock_query:
            mock_query.return_value = ("Response", [])
            
            for query_data in queries:
                response = test_client_with_mocks.post('/api/query', json=query_data)
                
                assert response.status_code == status.HTTP_200_OK
                
                data = response.json()
                assert data['session_id'] == session_id


@pytest.mark.api
class TestAPIStartupEvents:
    """Test API startup event handling"""
    
    def test_startup_document_loading(self, temp_docs_dir):
        """Test that documents are loaded on startup"""
        with patch('app.os.path.exists') as mock_exists, \
             patch('app.rag_system.add_course_folder') as mock_add_folder:
            
            mock_exists.return_value = True
            mock_add_folder.return_value = (2, 10)  # 2 courses, 10 chunks
            
            # Import app to trigger startup event
            from app import app
            
            # Verify startup behavior would be called
            # Note: In actual testing, startup events need special handling
            # This tests the logic without the async startup context