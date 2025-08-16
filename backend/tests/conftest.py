"""
Shared test fixtures and configuration for the RAG system tests.
"""

import pytest
import os
import tempfile
import shutil
from unittest.mock import Mock, patch, MagicMock
from typing import Dict, List, Any

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
from config import Config
from models import Course, Lesson, CourseChunk


@pytest.fixture
def mock_config():
    """Create a mock configuration for testing"""
    config = Mock(spec=Config)
    config.CHUNK_SIZE = 800
    config.CHUNK_OVERLAP = 100
    config.MAX_RESULTS = 5
    config.MAX_HISTORY = 2
    config.ANTHROPIC_API_KEY = "test_key"
    config.ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
    config.EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    config.CHROMA_PATH = ":memory:"
    return config


@pytest.fixture
def sample_courses():
    """Sample course data for testing"""
    return [
        Course(
            title="Test Course 1",
            instructor="Test Instructor 1",
            lessons=[
                Lesson(number=1, title="Introduction"),
                Lesson(number=2, title="Advanced Topics")
            ],
            links=["https://example.com/course1"]
        ),
        Course(
            title="Test Course 2",
            instructor="Test Instructor 2",
            lessons=[
                Lesson(number=1, title="Getting Started"),
                Lesson(number=2, title="Deep Dive")
            ],
            links=["https://example.com/course2"]
        )
    ]


@pytest.fixture
def sample_chunks():
    """Sample course chunks for testing"""
    return [
        CourseChunk(
            content="This is lesson 1 content about introduction to the topic.",
            course_title="Test Course 1",
            lesson_number=1,
            lesson_title="Introduction"
        ),
        CourseChunk(
            content="This is lesson 2 content covering advanced topics in detail.",
            course_title="Test Course 1",
            lesson_number=2,
            lesson_title="Advanced Topics"
        ),
        CourseChunk(
            content="Getting started with the fundamentals of the subject.",
            course_title="Test Course 2",
            lesson_number=1,
            lesson_title="Getting Started"
        )
    ]


@pytest.fixture
def mock_vector_store():
    """Mock vector store for testing"""
    mock_store = Mock()
    mock_store.add_courses.return_value = None
    mock_store.add_chunks.return_value = None
    mock_store.search_courses.return_value = []
    mock_store.search_chunks.return_value = []
    mock_store.get_course_analytics.return_value = {
        "total_courses": 2,
        "course_titles": ["Test Course 1", "Test Course 2"]
    }
    return mock_store


@pytest.fixture
def mock_anthropic_client():
    """Mock Anthropic client for testing"""
    mock_client = Mock()
    mock_response = Mock()
    mock_response.content = [Mock(text="Test response from AI")]
    mock_client.messages.create.return_value = mock_response
    return mock_client


@pytest.fixture
def mock_rag_system(mock_config, mock_vector_store, mock_anthropic_client):
    """Mock RAG system for testing"""
    with patch('vector_store.VectorStore') as mock_vs_class, \
         patch('ai_generator.anthropic.Anthropic') as mock_anthropic_class:
        
        mock_vs_class.return_value = mock_vector_store
        mock_anthropic_class.return_value = mock_anthropic_client
        
        from rag_system import RAGSystem
        rag_system = RAGSystem(mock_config)
        yield rag_system


@pytest.fixture
def test_client():
    """Create a test client for the FastAPI app"""
    # Import here to avoid circular imports
    from app import app
    return TestClient(app)


@pytest.fixture
def test_client_with_mocks(mock_rag_system):
    """Test client with mocked RAG system"""
    with patch('app.rag_system', mock_rag_system):
        from app import app
        return TestClient(app)


@pytest.fixture
def temp_docs_dir():
    """Create temporary directory with test documents"""
    temp_dir = tempfile.mkdtemp()
    
    # Create sample course documents
    course1_content = """Course Title: Test Course 1
Course Link: https://example.com/course1
Course Instructor: Test Instructor 1

Lesson 1: Introduction
This is the introduction lesson content.

Lesson 2: Advanced Topics
This covers advanced topics in detail.
"""
    
    course2_content = """Course Title: Test Course 2
Course Link: https://example.com/course2
Course Instructor: Test Instructor 2

Lesson 1: Getting Started
Getting started with the fundamentals.

Lesson 2: Deep Dive
A deep dive into complex concepts.
"""
    
    with open(os.path.join(temp_dir, "course1.txt"), "w") as f:
        f.write(course1_content)
    
    with open(os.path.join(temp_dir, "course2.txt"), "w") as f:
        f.write(course2_content)
    
    yield temp_dir
    
    # Cleanup
    shutil.rmtree(temp_dir)


@pytest.fixture
def api_test_data():
    """Test data for API endpoints"""
    return {
        "valid_query": {
            "query": "What is covered in lesson 1?",
            "session_id": "test_session"
        },
        "query_without_session": {
            "query": "Tell me about the course content"
        },
        "invalid_query": {
            "session_id": "test_session"
        },
        "expected_response": {
            "answer": "Test response from AI",
            "sources": [],
            "session_id": "test_session"
        },
        "expected_courses": {
            "total_courses": 2,
            "course_titles": ["Test Course 1", "Test Course 2"]
        }
    }


@pytest.fixture(autouse=True)
def setup_test_environment():
    """Setup test environment before each test"""
    # Set test environment variables
    os.environ["ANTHROPIC_API_KEY"] = "test_key"
    yield
    # Cleanup if needed
    pass