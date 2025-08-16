import unittest
import sys
import os
from unittest.mock import Mock, patch, MagicMock

# Add parent directory to path so we can import our modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_generator import AIGenerator, ToolExecutionError, ToolNotFoundError, APIError


class MockAnthropicResponse:
    """Mock response from Anthropic API"""
    def __init__(self, content_text=None, stop_reason="end_turn", tool_use_content=None):
        self.stop_reason = stop_reason
        if tool_use_content:
            self.content = tool_use_content
        else:
            self.content = [Mock(text=content_text or "Test response")]


class MockToolUseContent:
    """Mock tool use content block"""
    def __init__(self, tool_name, tool_input, tool_id="test_id"):
        self.type = "tool_use"
        self.name = tool_name
        self.input = tool_input
        self.id = tool_id


class TestAIGenerator(unittest.TestCase):
    """Test cases for AIGenerator functionality"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.api_key = "test_api_key"
        self.model = "claude-3-haiku-20240307"
        
        # Mock the anthropic client
        with patch('ai_generator.anthropic.Anthropic') as mock_anthropic:
            self.mock_client = Mock()
            mock_anthropic.return_value = self.mock_client
            self.ai_generator = AIGenerator(self.api_key, self.model)
    
    def test_init(self):
        """Test AIGenerator initialization"""
        self.assertEqual(self.ai_generator.model, self.model)
        self.assertIsNotNone(self.ai_generator.client)
        self.assertIn("model", self.ai_generator.base_params)
        self.assertEqual(self.ai_generator.base_params["temperature"], 0)
        self.assertEqual(self.ai_generator.base_params["max_tokens"], 800)
    
    def test_generate_response_without_tools(self):
        """Test basic response generation without tools"""
        # Mock API response
        mock_response = MockAnthropicResponse("This is a test response")
        self.mock_client.messages.create.return_value = mock_response
        
        # Generate response
        result = self.ai_generator.generate_response("What is AI?")
        
        # Verify API call
        self.mock_client.messages.create.assert_called_once()
        call_args = self.mock_client.messages.create.call_args[1]
        
        self.assertEqual(call_args["model"], self.model)
        self.assertEqual(call_args["temperature"], 0)
        self.assertEqual(call_args["max_tokens"], 800)
        self.assertEqual(len(call_args["messages"]), 1)
        self.assertEqual(call_args["messages"][0]["role"], "user")
        self.assertEqual(call_args["messages"][0]["content"], "What is AI?")
        
        # Verify result
        self.assertEqual(result, "This is a test response")
    
    def test_generate_response_with_conversation_history(self):
        """Test response generation with conversation history"""
        mock_response = MockAnthropicResponse("Response with history")
        self.mock_client.messages.create.return_value = mock_response
        
        history = "Previous conversation context"
        result = self.ai_generator.generate_response(
            "Follow up question", 
            conversation_history=history
        )
        
        # Verify system prompt includes history
        call_args = self.mock_client.messages.create.call_args[1]
        self.assertIn(history, call_args["system"])
        self.assertEqual(result, "Response with history")
    
    def test_generate_response_with_tools_no_tool_use(self):
        """Test response with tools available but no tool use"""
        mock_response = MockAnthropicResponse("Regular response")
        self.mock_client.messages.create.return_value = mock_response
        
        tools = [{"name": "test_tool", "description": "A test tool"}]
        mock_tool_manager = Mock()
        
        result = self.ai_generator.generate_response(
            "What is AI?",
            tools=tools,
            tool_manager=mock_tool_manager
        )
        
        # Verify tools were included in API call
        call_args = self.mock_client.messages.create.call_args[1]
        self.assertEqual(call_args["tools"], tools)
        self.assertEqual(call_args["tool_choice"], {"type": "auto"})
        
        # Verify no tool execution occurred
        mock_tool_manager.execute_tool.assert_not_called()
        self.assertEqual(result, "Regular response")
    
    def test_generate_response_with_tool_use(self):
        """Test response generation with tool use"""
        # Mock initial response with tool use
        tool_content = [
            Mock(text="I need to search for information"),
            MockToolUseContent("search_course_content", {"query": "test query"}, "tool_1")
        ]
        initial_response = MockAnthropicResponse(
            stop_reason="tool_use",
            tool_use_content=tool_content
        )
        
        # Mock final response after tool execution
        final_response = MockAnthropicResponse("Here's what I found from the search")
        
        self.mock_client.messages.create.side_effect = [initial_response, final_response]
        
        # Mock tool manager
        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.return_value = "Search results: test content"
        
        tools = [{"name": "search_course_content", "description": "Search tool"}]
        
        result = self.ai_generator.generate_response(
            "What is covered in lesson 1?",
            tools=tools,
            tool_manager=mock_tool_manager
        )
        
        # Verify tool was executed
        mock_tool_manager.execute_tool.assert_called_once_with(
            "search_course_content",
            query="test query"
        )
        
        # Verify two API calls were made
        self.assertEqual(self.mock_client.messages.create.call_count, 2)
        
        # Verify final result
        self.assertEqual(result, "Here's what I found from the search")
    
    def test_handle_tool_execution_method(self):
        """Test the _handle_tool_execution method directly"""
        # Create mock tool use response
        tool_content = [
            MockToolUseContent("search_course_content", {"query": "test"}, "tool_1")
        ]
        initial_response = Mock(content=tool_content)
        
        # Mock tool manager
        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.return_value = "Tool execution result"
        
        # Mock final API response
        final_response = MockAnthropicResponse("Final response after tool use")
        self.mock_client.messages.create.return_value = final_response
        
        # Base parameters from initial call
        base_params = {
            "messages": [{"role": "user", "content": "Test query"}],
            "system": "Test system prompt"
        }
        
        result = self.ai_generator._handle_tool_execution(
            initial_response, 
            base_params, 
            mock_tool_manager
        )
        
        # Verify tool execution
        mock_tool_manager.execute_tool.assert_called_once_with(
            "search_course_content",
            query="test"
        )
        
        # Verify final API call structure
        call_args = self.mock_client.messages.create.call_args[1]
        self.assertEqual(len(call_args["messages"]), 3)  # user + assistant + tool results
        
        # Verify result
        self.assertEqual(result, "Final response after tool use")
    
    def test_system_prompt_content(self):
        """Test system prompt includes expected content"""
        self.assertIn("search_course_content", AIGenerator.SYSTEM_PROMPT)
        self.assertIn("get_course_outline", AIGenerator.SYSTEM_PROMPT)
        self.assertIn("Multi-Round Tool Usage Guidelines", AIGenerator.SYSTEM_PROMPT)
        self.assertIn("up to 2 tool calls across separate reasoning rounds", AIGenerator.SYSTEM_PROMPT)
        self.assertIn("Multi-Round Examples", AIGenerator.SYSTEM_PROMPT)
        self.assertIn("Single-Round Examples", AIGenerator.SYSTEM_PROMPT)


class TestAIGeneratorIntegration(unittest.TestCase):
    """Integration tests for AIGenerator with real tool definitions"""
    
    def setUp(self):
        """Set up integration test fixtures"""
        with patch('ai_generator.anthropic.Anthropic') as mock_anthropic:
            self.mock_client = Mock()
            mock_anthropic.return_value = self.mock_client
            self.ai_generator = AIGenerator("test_key", "test_model")
    
    def test_tool_integration_with_search_tool_definition(self):
        """Test with actual search tool definition"""
        # Real tool definition from CourseSearchTool
        tools = [{
            "name": "search_course_content",
            "description": "Search course materials with smart course name matching and lesson filtering",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string", 
                        "description": "What to search for in the course content"
                    },
                    "course_name": {
                        "type": "string",
                        "description": "Course title (partial matches work, e.g. 'MCP', 'Introduction')"
                    },
                    "lesson_number": {
                        "type": "integer",
                        "description": "Specific lesson number to search within (e.g. 1, 2, 3)"
                    }
                },
                "required": ["query"]
            }
        }]
        
        # Mock response without tool use
        mock_response = MockAnthropicResponse("Direct answer without tool use")
        self.mock_client.messages.create.return_value = mock_response
        
        mock_tool_manager = Mock()
        
        result = self.ai_generator.generate_response(
            "What is machine learning?",  # General question
            tools=tools,
            tool_manager=mock_tool_manager
        )
        
        # Verify tools were passed to API
        call_args = self.mock_client.messages.create.call_args[1]
        self.assertEqual(call_args["tools"], tools)
        
        # For general knowledge question, no tool should be used
        mock_tool_manager.execute_tool.assert_not_called()


class TestAIGeneratorMultiRound(unittest.TestCase):
    """Test cases for multi-round tool calling functionality"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.api_key = "test_api_key"
        self.model = "claude-3-haiku-20240307"
        
        # Mock the anthropic client
        with patch('ai_generator.anthropic.Anthropic') as mock_anthropic:
            self.mock_client = Mock()
            mock_anthropic.return_value = self.mock_client
            self.ai_generator = AIGenerator(self.api_key, self.model)
    
    def test_single_round_completion(self):
        """Test query completed in single round"""
        # Mock response without tool use
        mock_response = MockAnthropicResponse("Direct answer without tools")
        self.mock_client.messages.create.return_value = mock_response
        
        result = self.ai_generator.generate_response(
            "What is machine learning?",
            tools=[{"name": "search_tool"}],
            tool_manager=Mock()
        )
        
        # Should only make one API call
        self.assertEqual(self.mock_client.messages.create.call_count, 1)
        self.assertEqual(result, "Direct answer without tools")
    
    def test_two_round_tool_calling(self):
        """Test complete two-round tool calling scenario"""
        # Round 1: Tool use response
        tool_content_r1 = [
            Mock(text="I need to get the course outline first"),
            MockToolUseContent("get_course_outline", {"course_name": "MCP"}, "tool_1")
        ]
        response_r1 = MockAnthropicResponse(
            stop_reason="tool_use",
            tool_use_content=tool_content_r1
        )
        
        # Round 2: Another tool use response  
        tool_content_r2 = [
            Mock(text="Now I'll search for related content"),
            MockToolUseContent("search_course_content", {"query": "vector databases"}, "tool_2")
        ]
        response_r2 = MockAnthropicResponse(
            stop_reason="tool_use",
            tool_use_content=tool_content_r2
        )
        
        # Final response after max rounds
        final_response = MockAnthropicResponse("Here's the complete information about vector databases from related courses.")
        
        # Set up API call sequence
        self.mock_client.messages.create.side_effect = [response_r1, response_r2, final_response]
        
        # Mock tool manager
        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.side_effect = [
            "Course outline for MCP with lesson 4: Vector Databases", 
            "Related content about vector databases from other courses"
        ]
        
        tools = [{"name": "get_course_outline"}, {"name": "search_course_content"}]
        
        result = self.ai_generator.generate_response(
            "Find courses that discuss the same topic as lesson 4 of MCP course",
            tools=tools,
            tool_manager=mock_tool_manager,
            max_rounds=2
        )
        
        # Verify three API calls were made (2 rounds + final)
        self.assertEqual(self.mock_client.messages.create.call_count, 3)
        
        # Verify both tools were executed
        self.assertEqual(mock_tool_manager.execute_tool.call_count, 2)
        mock_tool_manager.execute_tool.assert_any_call("get_course_outline", course_name="MCP")
        mock_tool_manager.execute_tool.assert_any_call("search_course_content", query="vector databases")
        
        # Verify final result
        self.assertEqual(result, "Here's the complete information about vector databases from related courses.")
    
    def test_tool_error_handling_continues_to_next_round(self):
        """Test that tool errors don't stop the multi-round process"""
        # Round 1: Tool use response
        tool_content_r1 = [MockToolUseContent("get_course_outline", {"course_name": "BadCourse"}, "tool_1")]
        response_r1 = MockAnthropicResponse(stop_reason="tool_use", tool_use_content=tool_content_r1)
        
        # Round 2: Another tool use response
        tool_content_r2 = [MockToolUseContent("search_course_content", {"query": "fallback search"}, "tool_2")]
        response_r2 = MockAnthropicResponse(stop_reason="tool_use", tool_use_content=tool_content_r2)
        
        # Final response
        final_response = MockAnthropicResponse("Based on available information...")
        
        self.mock_client.messages.create.side_effect = [response_r1, response_r2, final_response]
        
        # Mock tool manager with error then success
        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.side_effect = [
            ToolNotFoundError("Course not found"),
            "Successful fallback search results"
        ]
        
        result = self.ai_generator.generate_response(
            "Complex query requiring fallback",
            tools=[{"name": "get_course_outline"}, {"name": "search_course_content"}],
            tool_manager=mock_tool_manager
        )
        
        # Should continue despite first tool error
        self.assertEqual(mock_tool_manager.execute_tool.call_count, 2)
        self.assertEqual(result, "Based on available information...")
    
    def test_max_rounds_enforcement(self):
        """Test that max_rounds parameter is enforced"""
        # Both rounds return tool use responses
        tool_content = [MockToolUseContent("search_tool", {"query": "test"}, "tool_1")]
        response_with_tools = MockAnthropicResponse(stop_reason="tool_use", tool_use_content=tool_content)
        final_response = MockAnthropicResponse("Final response after max rounds")
        
        # First two calls return tool use, third is final call without tools
        self.mock_client.messages.create.side_effect = [response_with_tools, response_with_tools, final_response]
        
        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.return_value = "Tool result"
        
        result = self.ai_generator.generate_response(
            "Query requiring multiple rounds",
            tools=[{"name": "search_tool"}],
            tool_manager=mock_tool_manager,
            max_rounds=2
        )
        
        # Should make exactly 3 API calls (2 rounds + final without tools)
        self.assertEqual(self.mock_client.messages.create.call_count, 3)
        self.assertEqual(mock_tool_manager.execute_tool.call_count, 2)
        self.assertEqual(result, "Final response after max rounds")
    
    def test_api_error_handling(self):
        """Test handling of API errors during multi-round calling"""
        # First call succeeds, second call fails
        response_r1 = MockAnthropicResponse(stop_reason="tool_use", tool_use_content=[
            MockToolUseContent("search_tool", {"query": "test"}, "tool_1")
        ])
        
        self.mock_client.messages.create.side_effect = [
            response_r1,
            Exception("API connection failed")
        ]
        
        mock_tool_manager = Mock()
        mock_tool_manager.execute_tool.return_value = "Tool result"
        
        result = self.ai_generator.generate_response(
            "Query that fails in round 2",
            tools=[{"name": "search_tool"}],
            tool_manager=mock_tool_manager
        )
        
        # Should return error message gracefully
        self.assertIn("error while processing", result)
        
    def test_helper_methods(self):
        """Test individual helper methods"""
        # Test _has_tool_use
        tool_response = MockAnthropicResponse(stop_reason="tool_use", tool_use_content=[
            MockToolUseContent("test_tool", {}, "tool_1")
        ])
        text_response = MockAnthropicResponse(stop_reason="end_turn")
        
        self.assertTrue(self.ai_generator._has_tool_use(tool_response))
        self.assertFalse(self.ai_generator._has_tool_use(text_response))
        
        # Test _extract_final_text
        text_response = MockAnthropicResponse("Test response text")
        extracted = self.ai_generator._extract_final_text(text_response)
        self.assertEqual(extracted, "Test response text")
        
        # Test _update_messages_for_next_round
        initial_messages = [{"role": "user", "content": "test query"}]
        ai_response = Mock(content="AI response")
        tool_results = [{"type": "tool_result", "content": "tool output"}]
        
        updated = self.ai_generator._update_messages_for_next_round(
            initial_messages, ai_response, tool_results
        )
        
        self.assertEqual(len(updated), 3)  # user + assistant + tool results
        self.assertEqual(updated[0]["role"], "user")
        self.assertEqual(updated[1]["role"], "assistant") 
        self.assertEqual(updated[2]["role"], "user")


if __name__ == '__main__':
    unittest.main()