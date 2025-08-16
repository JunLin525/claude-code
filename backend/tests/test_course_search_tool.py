import unittest
import sys
import os
from unittest.mock import Mock, patch

# Add parent directory to path so we can import our modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from search_tools import CourseSearchTool
from vector_store import VectorStore, SearchResults


class TestCourseSearchTool(unittest.TestCase):
    """Test cases for CourseSearchTool execute method"""
    
    def setUp(self):
        """Set up test fixtures"""
        # Create a mock vector store
        self.mock_vector_store = Mock(spec=VectorStore)
        self.search_tool = CourseSearchTool(self.mock_vector_store)
    
    def test_execute_with_valid_search_results(self):
        """Test execute method with successful search results"""
        # Create mock search results
        mock_results = SearchResults(
            documents=["This is test content from lesson 1", "More content from lesson 2"],
            metadata=[
                {"course_title": "Test Course", "lesson_number": 1},
                {"course_title": "Test Course", "lesson_number": 2}
            ],
            distances=[0.1, 0.2],
            error=None
        )
        
        # Mock the vector store search method
        self.mock_vector_store.search.return_value = mock_results
        self.mock_vector_store.get_lesson_link.return_value = "https://test.com/lesson/1"
        
        # Execute the search
        result = self.search_tool.execute("test query", "Test Course")
        
        # Verify the search was called correctly
        self.mock_vector_store.search.assert_called_once_with(
            query="test query",
            course_name="Test Course",
            lesson_number=None
        )
        
        # Verify result format
        self.assertIn("[Test Course - Lesson 1]", result)
        self.assertIn("This is test content from lesson 1", result)
        self.assertIn("[Test Course - Lesson 2]", result)
        self.assertIn("More content from lesson 2", result)
        
        # Verify sources were stored
        self.assertEqual(len(self.search_tool.last_sources), 2)
        self.assertEqual(self.search_tool.last_sources[0]["text"], "Test Course - Lesson 1")
    
    def test_execute_with_search_error(self):
        """Test execute method when vector store returns error"""
        # Create mock error results
        mock_results = SearchResults(
            documents=[],
            metadata=[],
            distances=[],
            error="Search failed: Connection timeout"
        )
        
        self.mock_vector_store.search.return_value = mock_results
        
        # Execute the search
        result = self.search_tool.execute("test query")
        
        # Verify error is returned
        self.assertEqual(result, "Search failed: Connection timeout")
    
    def test_execute_with_empty_results(self):
        """Test execute method when no results are found"""
        # Create mock empty results
        mock_results = SearchResults(
            documents=[],
            metadata=[],
            distances=[],
            error=None
        )
        
        self.mock_vector_store.search.return_value = mock_results
        
        # Execute the search
        result = self.search_tool.execute("test query", "Nonexistent Course")
        
        # Verify appropriate message is returned
        self.assertEqual(result, "No relevant content found in course 'Nonexistent Course'.")
    
    def test_execute_with_lesson_filter(self):
        """Test execute method with lesson number filter"""
        mock_results = SearchResults(
            documents=["Lesson 3 content"],
            metadata=[{"course_title": "Test Course", "lesson_number": 3}],
            distances=[0.1],
            error=None
        )
        
        self.mock_vector_store.search.return_value = mock_results
        self.mock_vector_store.get_lesson_link.return_value = None
        
        # Execute with lesson filter
        result = self.search_tool.execute("test query", "Test Course", 3)
        
        # Verify search parameters
        self.mock_vector_store.search.assert_called_once_with(
            query="test query",
            course_name="Test Course", 
            lesson_number=3
        )
        
        # Verify result includes lesson info
        self.assertIn("[Test Course - Lesson 3]", result)
    
    def test_tool_definition(self):
        """Test that tool definition is correctly structured"""
        tool_def = self.search_tool.get_tool_definition()
        
        # Verify required fields
        self.assertEqual(tool_def["name"], "search_course_content")
        self.assertIn("description", tool_def)
        self.assertIn("input_schema", tool_def)
        
        # Verify input schema
        schema = tool_def["input_schema"]
        self.assertEqual(schema["type"], "object")
        self.assertIn("query", schema["properties"])
        self.assertIn("course_name", schema["properties"])
        self.assertIn("lesson_number", schema["properties"])
        self.assertEqual(schema["required"], ["query"])
    
    def test_format_results_method(self):
        """Test the _format_results method directly"""
        # Create test results
        results = SearchResults(
            documents=["Test content 1", "Test content 2"],
            metadata=[
                {"course_title": "Course A", "lesson_number": 1},
                {"course_title": "Course B", "lesson_number": None}
            ],
            distances=[0.1, 0.2]
        )
        
        self.mock_vector_store.get_lesson_link.side_effect = ["https://link1.com", None]
        
        formatted = self.search_tool._format_results(results)
        
        # Verify formatting
        self.assertIn("[Course A - Lesson 1]", formatted)
        self.assertIn("[Course B]", formatted)  # No lesson number
        self.assertIn("Test content 1", formatted)
        self.assertIn("Test content 2", formatted)
        
        # Verify sources were stored correctly
        self.assertEqual(len(self.search_tool.last_sources), 2)
        self.assertEqual(self.search_tool.last_sources[0]["url"], "https://link1.com")
        self.assertEqual(self.search_tool.last_sources[1]["url"], None)


if __name__ == '__main__':
    unittest.main()