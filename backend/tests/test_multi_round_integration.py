import unittest
import sys
import os
from unittest.mock import Mock, patch, MagicMock

# Add parent directory to path so we can import our modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_generator import AIGenerator, ToolExecutionError
from search_tools import ToolManager, CourseSearchTool, CourseOutlineTool
from vector_store import VectorStore, SearchResults


class MockVectorStore:
    """Mock vector store for integration testing"""
    
    def __init__(self):
        self.course_catalog = Mock()
        self.course_content = Mock()
        
    def search(self, query, course_name=None, lesson_number=None):
        """Mock search method"""
        # Simulate different responses based on query
        if "vector databases" in query.lower():
            return SearchResults(
                documents=["Vector databases are specialized databases for storing and querying high-dimensional vectors..."],
                metadata=[{"course_title": "Advanced RAG Systems", "lesson_number": 3}],
                distances=[0.2]
            )
        elif course_name and "advanced rag" in course_name.lower():
            return SearchResults(
                documents=["Vector databases are specialized databases for storing and querying high-dimensional vectors..."],
                metadata=[{"course_title": "Advanced RAG Systems", "lesson_number": 3}],
                distances=[0.2]
            )
        else:
            return SearchResults(documents=[], metadata=[], distances=[])
            
    def _resolve_course_name(self, course_name):
        """Mock course name resolution"""
        if "mcp" in course_name.lower():
            return "Introduction to MCP"
        return None
        
    def get_lesson_link(self, course_title, lesson_number):
        """Mock lesson link retrieval"""
        return f"https://example.com/{course_title.replace(' ', '-').lower()}/lesson-{lesson_number}"


class TestMultiRoundIntegration(unittest.TestCase):
    """Integration tests for multi-round tool calling with real tool infrastructure"""
    
    def setUp(self):
        """Set up integration test fixtures"""
        # Mock vector store
        self.mock_vector_store = MockVectorStore()
        
        # Create real tool instances with mocked vector store
        self.search_tool = CourseSearchTool(self.mock_vector_store)
        self.outline_tool = CourseOutlineTool(self.mock_vector_store)
        
        # Create real tool manager
        self.tool_manager = ToolManager()
        self.tool_manager.register_tool(self.search_tool)
        self.tool_manager.register_tool(self.outline_tool)
        
        # Mock AI generator with real tools
        with patch('ai_generator.anthropic.Anthropic') as mock_anthropic:
            self.mock_client = Mock()
            mock_anthropic.return_value = self.mock_client
            self.ai_generator = AIGenerator("test_key", "test_model")
    
    def test_course_topic_comparison_workflow(self):
        """Test workflow: get course outline, then search for similar topics"""
        # Round 1: Get course outline
        round1_response = Mock()
        round1_response.stop_reason = "tool_use"
        round1_response.content = [
            Mock(type="text", text="I'll first get the course outline"),
            Mock(type="tool_use", name="get_course_outline", 
                 input={"course_name": "MCP"}, id="call_1")
        ]
        
        # Round 2: Search for similar content
        round2_response = Mock()
        round2_response.stop_reason = "tool_use"  
        round2_response.content = [
            Mock(type="text", text="Now I'll search for vector database content"),
            Mock(type="tool_use", name="search_course_content",
                 input={"query": "vector databases"}, id="call_2")
        ]
        
        # Final response
        final_response = Mock()
        final_response.stop_reason = "end_turn"
        final_response.content = [
            Mock(type="text", text="Based on the course outline and search results, I found that lesson 4 of the MCP course covers Vector Databases. Similar content can be found in the Advanced RAG Systems course.")
        ]
        
        # Set up API call sequence
        self.mock_client.messages.create.side_effect = [
            round1_response, round2_response, final_response
        ]
        
        # Mock outline tool with course catalog data
        self.mock_vector_store.course_catalog.get.return_value = {
            'metadatas': [{'title': 'Introduction to MCP', 'course_link': 'https://example.com/mcp', 
                          'instructor': 'John Doe', 'lessons_json': '[{"lesson_number": 4, "lesson_title": "Vector Databases"}]'}]
        }
        
        result = self.ai_generator.generate_response(
            "Find courses that discuss the same topic as lesson 4 of MCP course",
            tools=self.tool_manager.get_tool_definitions(),
            tool_manager=self.tool_manager,
            max_rounds=2
        )
        
        # Verify the workflow executed correctly
        self.assertEqual(self.mock_client.messages.create.call_count, 3)
        self.assertIn("Vector Databases", result)
        self.assertIn("Advanced RAG Systems", result)
        
        # Verify sources were tracked
        sources = self.tool_manager.get_last_sources()
        self.assertGreater(len(sources), 0)
    
    def test_tool_failure_graceful_degradation(self):
        """Test that tool failures are handled gracefully in multi-round scenario"""
        # Round 1: Tool call that will fail
        round1_response = Mock()
        round1_response.stop_reason = "tool_use"
        round1_response.content = [
            Mock(type="tool_use", name="get_course_outline", 
                 input={"course_name": "NonexistentCourse"}, id="call_1")
        ]
        
        # Round 2: Fallback search
        round2_response = Mock()
        round2_response.stop_reason = "tool_use"
        round2_response.content = [
            Mock(type="tool_use", name="search_course_content",
                 input={"query": "general search"}, id="call_2")
        ]
        
        # Final response
        final_response = Mock()
        final_response.stop_reason = "end_turn"
        final_response.content = [
            Mock(type="text", text="I couldn't find the specific course, but here are some general results...")
        ]
        
        self.mock_client.messages.create.side_effect = [
            round1_response, round2_response, final_response
        ]
        
        # Mock vector store to return None for nonexistent course
        self.mock_vector_store._resolve_course_name = Mock(return_value=None)
        
        result = self.ai_generator.generate_response(
            "Find information about NonexistentCourse",
            tools=self.tool_manager.get_tool_definitions(),
            tool_manager=self.tool_manager,
            max_rounds=2
        )
        
        # Should complete gracefully despite first tool failure
        self.assertIn("general results", result)
        self.assertEqual(self.mock_client.messages.create.call_count, 3)
    
    def test_single_round_with_multi_round_capability(self):
        """Test that simple queries still work in single round"""
        # Single response without tool use
        response = Mock()
        response.stop_reason = "end_turn"
        response.content = [
            Mock(type="text", text="Machine learning is a subset of artificial intelligence...")
        ]
        
        self.mock_client.messages.create.return_value = response
        
        result = self.ai_generator.generate_response(
            "What is machine learning?",
            tools=self.tool_manager.get_tool_definitions(),
            tool_manager=self.tool_manager,
            max_rounds=2
        )
        
        # Should complete in single round
        self.assertEqual(self.mock_client.messages.create.call_count, 1)
        self.assertIn("Machine learning", result)
    
    def test_complex_query_with_context_preservation(self):
        """Test that conversation context is preserved across rounds"""
        # Add conversation history
        conversation_history = "User asked about course recommendations earlier."
        
        # Round 1: Search with context
        round1_response = Mock()
        round1_response.stop_reason = "tool_use"
        round1_response.content = [
            Mock(type="tool_use", name="search_course_content",
                 input={"query": "beginner courses", "course_name": "MCP"}, id="call_1")
        ]
        
        # Final response
        final_response = Mock()
        final_response.stop_reason = "end_turn"
        final_response.content = [
            Mock(type="text", text="Based on your earlier question about recommendations, here are beginner-friendly courses...")
        ]
        
        self.mock_client.messages.create.side_effect = [round1_response, final_response]
        
        result = self.ai_generator.generate_response(
            "Show me beginner content from MCP course",
            conversation_history=conversation_history,
            tools=self.tool_manager.get_tool_definitions(),
            tool_manager=self.tool_manager
        )
        
        # Verify context was included in system prompt
        call_args = self.mock_client.messages.create.call_args_list[0][1]
        self.assertIn(conversation_history, call_args["system"])
        
        self.assertIn("beginner-friendly courses", result)


class TestRealToolBehavior(unittest.TestCase):
    """Test real tool behavior in isolation"""
    
    def setUp(self):
        """Set up real tool testing"""
        self.mock_vector_store = MockVectorStore()
        self.search_tool = CourseSearchTool(self.mock_vector_store)
        self.outline_tool = CourseOutlineTool(self.mock_vector_store)
    
    def test_search_tool_with_course_filter(self):
        """Test search tool with course filtering"""
        result = self.search_tool.execute(
            query="vector databases",
            course_name="Advanced RAG"
        )
        
        self.assertIn("Vector databases", result)
        self.assertIn("Advanced RAG Systems", result)
    
    def test_outline_tool_with_course_resolution(self):
        """Test outline tool with course name resolution"""
        # Mock the catalog response
        self.mock_vector_store.course_catalog.get.return_value = {
            'metadatas': [{'title': 'Introduction to MCP', 'course_link': 'https://example.com/mcp',
                          'instructor': 'John Doe', 'lessons_json': '[{"lesson_number": 4, "lesson_title": "Vector Databases"}]'}]
        }
        
        result = self.outline_tool.execute(course_name="MCP")
        
        self.assertIn("Introduction to MCP", result)
        self.assertIn("Vector Databases", result)
        self.assertIn("John Doe", result)
    
    def test_tool_manager_error_handling(self):
        """Test tool manager's error handling"""
        tool_manager = ToolManager()
        tool_manager.register_tool(self.search_tool)
        
        # Test nonexistent tool
        with self.assertRaises(ToolExecutionError):
            tool_manager.execute_tool("nonexistent_tool")
        
        # Test valid tool execution
        result = tool_manager.execute_tool("search_course_content", query="test")
        self.assertIsInstance(result, str)


if __name__ == '__main__':
    unittest.main()