import unittest
import sys
import os
from unittest.mock import Mock, patch, MagicMock

# Add parent directory to path so we can import our modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag_system import RAGSystem


class MockConfig:
    """Mock configuration object"""
    def __init__(self):
        self.CHUNK_SIZE = 800
        self.CHUNK_OVERLAP = 100
        self.CHROMA_PATH = "test_chroma"
        self.EMBEDDING_MODEL = "test_model"
        self.MAX_RESULTS = 5
        self.ANTHROPIC_API_KEY = "test_key"
        self.ANTHROPIC_MODEL = "test_model"
        self.MAX_HISTORY = 2


class TestRAGSystem(unittest.TestCase):
    """Test cases for RAG system content query handling"""
    
    def setUp(self):
        """Set up test fixtures with mocked dependencies"""
        self.config = MockConfig()
        
        # Mock all the dependencies
        with patch('rag_system.DocumentProcessor') as mock_doc_proc, \
             patch('rag_system.VectorStore') as mock_vector_store, \
             patch('rag_system.AIGenerator') as mock_ai_gen, \
             patch('rag_system.SessionManager') as mock_session_mgr, \
             patch('rag_system.ToolManager') as mock_tool_mgr, \
             patch('rag_system.CourseSearchTool') as mock_search_tool, \
             patch('rag_system.CourseOutlineTool') as mock_outline_tool:
            
            # Store mocks for access in tests
            self.mock_doc_processor = mock_doc_proc.return_value
            self.mock_vector_store = mock_vector_store.return_value
            self.mock_ai_generator = mock_ai_gen.return_value
            self.mock_session_manager = mock_session_mgr.return_value
            self.mock_tool_manager = mock_tool_mgr.return_value
            self.mock_search_tool = mock_search_tool.return_value
            self.mock_outline_tool = mock_outline_tool.return_value
            
            # Create RAG system
            self.rag_system = RAGSystem(self.config)
    
    def test_rag_system_initialization(self):
        """Test RAG system initializes all components correctly"""
        # Verify all components were created with correct parameters
        self.assertIsNotNone(self.rag_system.document_processor)
        self.assertIsNotNone(self.rag_system.vector_store)
        self.assertIsNotNone(self.rag_system.ai_generator)
        self.assertIsNotNone(self.rag_system.session_manager)
        self.assertIsNotNone(self.rag_system.tool_manager)
        
        # Verify tools were registered
        self.mock_tool_manager.register_tool.assert_any_call(self.mock_search_tool)
        self.mock_tool_manager.register_tool.assert_any_call(self.mock_outline_tool)
    
    def test_query_method_basic_flow(self):
        """Test the query method with basic content query"""
        # Mock AI generator response
        self.mock_ai_generator.generate_response.return_value = "AI response to content query"
        
        # Mock tool manager sources
        self.mock_tool_manager.get_last_sources.return_value = [
            {"text": "Test Course - Lesson 1", "url": "https://test.com/lesson1"}
        ]
        
        # Mock session manager
        self.mock_session_manager.get_conversation_history.return_value = None
        
        # Execute query
        response, sources = self.rag_system.query(
            "What is covered in lesson 1 of the computer use course?",
            session_id="test_session"
        )
        
        # Verify AI generator was called with correct parameters
        self.mock_ai_generator.generate_response.assert_called_once()
        call_args = self.mock_ai_generator.generate_response.call_args[1]
        
        # Check query parameter
        expected_prompt = "Answer this question about course materials: What is covered in lesson 1 of the computer use course?"
        self.assertEqual(call_args["query"], expected_prompt)
        
        # Check tools were passed
        self.assertIsNotNone(call_args["tools"])
        self.assertIsNotNone(call_args["tool_manager"])
        
        # Verify tool manager methods were called
        self.mock_tool_manager.get_tool_definitions.assert_called_once()
        self.mock_tool_manager.get_last_sources.assert_called_once()
        self.mock_tool_manager.reset_sources.assert_called_once()
        
        # Verify session manager was called
        self.mock_session_manager.get_conversation_history.assert_called_once_with("test_session")
        self.mock_session_manager.add_exchange.assert_called_once_with(
            "test_session", 
            "What is covered in lesson 1 of the computer use course?", 
            "AI response to content query"
        )
        
        # Verify response
        self.assertEqual(response, "AI response to content query")
        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]["text"], "Test Course - Lesson 1")
    
    def test_query_method_with_conversation_history(self):
        """Test query method uses conversation history"""
        # Mock conversation history
        conversation_history = "User: Hello\nAssistant: Hi there!"
        self.mock_session_manager.get_conversation_history.return_value = conversation_history
        
        self.mock_ai_generator.generate_response.return_value = "Response with context"
        self.mock_tool_manager.get_last_sources.return_value = []
        
        response, sources = self.rag_system.query(
            "Follow up question",
            session_id="test_session"
        )
        
        # Verify history was passed to AI generator
        call_args = self.mock_ai_generator.generate_response.call_args[1]
        self.assertEqual(call_args["conversation_history"], conversation_history)
    
    def test_query_method_without_session(self):
        """Test query method without session ID"""
        self.mock_ai_generator.generate_response.return_value = "Response without session"
        self.mock_tool_manager.get_last_sources.return_value = []
        
        response, sources = self.rag_system.query("What is AI?")
        
        # Verify session manager methods were not called
        self.mock_session_manager.get_conversation_history.assert_not_called()
        self.mock_session_manager.add_exchange.assert_not_called()
        
        # Verify AI generator was still called
        self.mock_ai_generator.generate_response.assert_called_once()
        call_args = self.mock_ai_generator.generate_response.call_args[1]
        self.assertIsNone(call_args["conversation_history"])
    
    def test_query_method_handles_ai_generator_exception(self):
        """Test query method handles AI generator exceptions gracefully"""
        # Mock AI generator to raise exception
        self.mock_ai_generator.generate_response.side_effect = Exception("API Error")
        
        # Execute query and expect exception to bubble up
        with self.assertRaises(Exception) as context:
            self.rag_system.query("Test query")
        
        self.assertEqual(str(context.exception), "API Error")
    
    def test_query_method_with_tool_sources(self):
        """Test query method correctly handles tool sources"""
        self.mock_ai_generator.generate_response.return_value = "Response using tools"
        
        # Mock multiple sources from different tools
        mock_sources = [
            {"text": "Course A - Lesson 1", "url": "https://a.com/1"},
            {"text": "Course B - Outline", "url": "https://b.com/outline"}
        ]
        self.mock_tool_manager.get_last_sources.return_value = mock_sources
        
        response, sources = self.rag_system.query("Complex query requiring multiple tools")
        
        # Verify sources are returned correctly
        self.assertEqual(len(sources), 2)
        self.assertEqual(sources[0]["text"], "Course A - Lesson 1")
        self.assertEqual(sources[1]["url"], "https://b.com/outline")
    
    def test_get_course_analytics(self):
        """Test get_course_analytics method"""
        # Mock vector store methods
        self.mock_vector_store.get_course_count.return_value = 5
        self.mock_vector_store.get_existing_course_titles.return_value = [
            "Course 1", "Course 2", "Course 3", "Course 4", "Course 5"
        ]
        
        analytics = self.rag_system.get_course_analytics()
        
        # Verify analytics structure
        self.assertIn("total_courses", analytics)
        self.assertIn("course_titles", analytics)
        self.assertEqual(analytics["total_courses"], 5)
        self.assertEqual(len(analytics["course_titles"]), 5)


class TestRAGSystemIntegration(unittest.TestCase):
    """Integration tests for RAG system with semi-real components"""
    
    def test_tool_manager_integration(self):
        """Test that RAG system correctly integrates with tool manager"""
        config = MockConfig()
        
        with patch('rag_system.DocumentProcessor'), \
             patch('rag_system.VectorStore') as mock_vector_store, \
             patch('rag_system.AIGenerator') as mock_ai_gen, \
             patch('rag_system.SessionManager'):
            
            # Use real ToolManager but mock the tools
            with patch('rag_system.CourseSearchTool') as mock_search_tool, \
                 patch('rag_system.CourseOutlineTool') as mock_outline_tool:
                
                # Create mock tool instances
                mock_search_instance = Mock()
                mock_outline_instance = Mock()
                mock_search_tool.return_value = mock_search_instance
                mock_outline_tool.return_value = mock_outline_instance
                
                # Mock tool definitions
                mock_search_instance.get_tool_definition.return_value = {
                    "name": "search_course_content",
                    "description": "Search tool"
                }
                mock_outline_instance.get_tool_definition.return_value = {
                    "name": "get_course_outline",
                    "description": "Outline tool"
                }
                
                # Create RAG system
                rag_system = RAGSystem(config)
                
                # Verify tool manager has both tools registered
                tool_definitions = rag_system.tool_manager.get_tool_definitions()
                self.assertEqual(len(tool_definitions), 2)
                
                tool_names = [tool["name"] for tool in tool_definitions]
                self.assertIn("search_course_content", tool_names)
                self.assertIn("get_course_outline", tool_names)


class TestRAGSystemErrorHandling(unittest.TestCase):
    """Test error handling in RAG system"""
    
    def test_query_handles_tool_manager_errors(self):
        """Test query method handles tool manager errors"""
        config = MockConfig()
        
        with patch('rag_system.DocumentProcessor'), \
             patch('rag_system.VectorStore'), \
             patch('rag_system.AIGenerator') as mock_ai_gen, \
             patch('rag_system.SessionManager'), \
             patch('rag_system.ToolManager') as mock_tool_mgr, \
             patch('rag_system.CourseSearchTool'), \
             patch('rag_system.CourseOutlineTool'):
            
            # Mock tool manager to raise error on get_tool_definitions
            mock_tool_manager = mock_tool_mgr.return_value
            mock_tool_manager.get_tool_definitions.side_effect = Exception("Tool error")
            
            # Mock AI generator
            mock_ai_generator = mock_ai_gen.return_value
            mock_ai_generator.generate_response.return_value = "Fallback response"
            
            rag_system = RAGSystem(config)
            
            # Execute query - should handle error gracefully
            with self.assertRaises(Exception):
                rag_system.query("Test query")


if __name__ == '__main__':
    unittest.main()