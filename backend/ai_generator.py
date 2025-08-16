import anthropic
import time
from typing import List, Optional, Dict, Any, Tuple


class ToolExecutionError(Exception):
    """Base class for tool execution errors"""
    pass


class ToolNotFoundError(ToolExecutionError):
    """Tool does not exist"""
    pass


class ToolParameterError(ToolExecutionError):
    """Invalid tool parameters"""
    pass


class VectorStoreError(ToolExecutionError):
    """Vector store operation failed"""
    pass


class APIError(Exception):
    """Anthropic API operation failed"""
    pass

class AIGenerator:
    """Handles interactions with Anthropic's Claude API for generating responses"""
    
    # Static system prompt to avoid rebuilding on each call
    SYSTEM_PROMPT = """ You are an AI assistant specialized in course materials and educational content with access to comprehensive search and outline tools for course information.

Available Tools:
1. **search_course_content**: Search within course materials for specific content
2. **get_course_outline**: Get course structure, including title, course link, and complete lesson list

Multi-Round Tool Usage Guidelines:
- **You can make up to 2 tool calls across separate reasoning rounds**
- **Each tool call allows you to reason about previous results before deciding on next action**
- **Use multiple rounds for:**
  - Comparing information from different courses/lessons
  - Multi-part questions requiring different types of searches
  - When initial search results suggest need for more specific follow-up
  - Finding courses that discuss the same topic as a specific lesson

Multi-Round Examples:
- "Find courses that discuss the same topic as lesson 4 of course X" → Round 1: get_course_outline for course X, Round 2: search_course_content using lesson 4's topic
- "Compare lesson 2 of course A with similar content in course B" → Round 1: search for lesson 2 content, Round 2: search course B for similar content
- "What other courses cover the topic from lesson N of course Y?" → Round 1: get lesson N topic, Round 2: search all courses for that topic

Single-Round Examples:
- "What is lesson 3 about in course X?" → Single search_course_content call
- "Get the outline for course Y" → Single get_course_outline call
- "Search for 'embeddings' in all courses" → Single search_course_content call

Tool Selection Strategy:
- **Course outline queries** (structure, lessons, overview): Use get_course_outline
- **Content-specific questions** (detailed materials, concepts): Use search_course_content
- **Complex queries**: Use outline first to understand structure, then search for specific content

Termination Guidelines:
- **Provide final answer when you have sufficient information**
- **Stop tool calling after 2 rounds even if more information could be helpful**
- **If tool calls fail, provide best answer with available information**

Response Protocol:
- **General knowledge questions**: Answer using existing knowledge without tools
- **After tool use**: Synthesize all tool results into comprehensive, fact-based responses
- **Tool failure handling**: Acknowledge limitations and provide partial answers when possible
- **No meta-commentary**: Provide direct answers without explaining your tool usage process

For outline queries, ensure your response includes:
- Course title
- Course link (if available)
- Complete lesson list with lesson numbers and titles
- Instructor information (if available)

All responses must be:
1. **Brief, Concise and focused** - Get to the point quickly
2. **Educational** - Maintain instructional value
3. **Clear** - Use accessible language
4. **Example-supported** - Include relevant examples when they aid understanding
Provide only the direct answer to what was asked.
"""
    
    def __init__(self, api_key: str, model: str):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        
        # Pre-build base API parameters
        self.base_params = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 800
        }
    
    def generate_response(self, query: str,
                         conversation_history: Optional[str] = None,
                         tools: Optional[List] = None,
                         tool_manager=None,
                         max_rounds: int = 2) -> str:
        """
        Generate AI response with optional tool usage and conversation context.
        Supports up to max_rounds of sequential tool calling.
        
        Args:
            query: The user's question or request
            conversation_history: Previous messages for context
            tools: Available tools the AI can use
            tool_manager: Manager to execute tools
            max_rounds: Maximum number of tool calling rounds (default: 2)
            
        Returns:
            Generated response as string
        """
        
        # Build system content efficiently
        system_content = (
            f"{self.SYSTEM_PROMPT}\n\nPrevious conversation:\n{conversation_history}"
            if conversation_history 
            else self.SYSTEM_PROMPT
        )
        
        # Initialize conversation with user query
        messages = [{"role": "user", "content": query}]
        round_count = 0
        
        # Sequential round loop
        while round_count < max_rounds:
            try:
                # Execute single round
                response = self._execute_single_round(messages, system_content, tools, tool_manager)
                round_count += 1
                
                # Check if response contains tool use
                if not self._has_tool_use(response) or not tool_manager:
                    # No tool use or no tool manager - return final response
                    return self._extract_final_text(response)
                
                # Execute tools with error handling
                tool_calls = [block for block in response.content if block.type == "tool_use"]
                tool_results, error_messages = self._execute_tools_with_error_handling(tool_calls, tool_manager)
                
                # Update messages for next round
                messages = self._update_messages_for_next_round(messages, response, tool_results)
                
                # If we've reached max rounds, break and make final call
                if round_count >= max_rounds:
                    break
                    
            except APIError as e:
                # API error - return error message
                return f"I encountered an error while processing your request: {str(e)}"
            except Exception as e:
                # Unexpected error - return generic error message
                return f"An unexpected error occurred: {str(e)}"
        
        # Max rounds reached - make final call without tools
        try:
            return self._make_final_call_without_tools(messages, system_content)
        except APIError as e:
            return f"I encountered an error generating the final response: {str(e)}"
        except Exception as e:
            return f"An unexpected error occurred during final response: {str(e)}"
    
    def _handle_tool_execution(self, initial_response, base_params: Dict[str, Any], tool_manager):
        """
        Handle execution of tool calls and get follow-up response.
        DEPRECATED: This method is kept for backwards compatibility only.
        New multi-round logic uses the round-based approach in generate_response().
        
        Args:
            initial_response: The response containing tool use requests
            base_params: Base API parameters
            tool_manager: Manager to execute tools
            
        Returns:
            Final response text after tool execution
        """
        # Start with existing messages
        messages = base_params["messages"].copy()
        
        # Add AI's tool use response
        messages.append({"role": "assistant", "content": initial_response.content})
        
        # Execute all tool calls and collect results
        tool_results = []
        for content_block in initial_response.content:
            if content_block.type == "tool_use":
                tool_result = tool_manager.execute_tool(
                    content_block.name, 
                    **content_block.input
                )
                
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": content_block.id,
                    "content": tool_result
                })
        
        # Add tool results as single message
        if tool_results:
            messages.append({"role": "user", "content": tool_results})
        
        # Prepare final API call without tools
        final_params = {
            **self.base_params,
            "messages": messages,
            "system": base_params["system"]
        }
        
        # Get final response
        final_response = self.client.messages.create(**final_params)
        return final_response.content[0].text
    
    def _execute_single_round(self, messages: List[Dict[str, Any]], system_content: str, 
                             tools: Optional[List], tool_manager) -> Any:
        """
        Execute a single round of API call with optional tool execution.
        
        Args:
            messages: Current conversation messages
            system_content: System prompt content
            tools: Available tools
            tool_manager: Manager to execute tools
            
        Returns:
            API response object
        """
        # Prepare API call parameters
        api_params = {
            **self.base_params,
            "messages": messages,
            "system": system_content
        }
        
        # Add tools if available
        if tools and tool_manager:
            api_params["tools"] = tools
            api_params["tool_choice"] = {"type": "auto"}
        
        try:
            # Make API call
            response = self.client.messages.create(**api_params)
            return response
        except Exception as e:
            raise APIError(f"API call failed: {str(e)}")
    
    def _has_tool_use(self, response) -> bool:
        """
        Check if response contains tool use blocks.
        
        Args:
            response: API response object
            
        Returns:
            True if response contains tool_use blocks, False otherwise
        """
        return (response.stop_reason == "tool_use" and 
                any(block.type == "tool_use" for block in response.content))
    
    def _update_messages_for_next_round(self, current_messages: List[Dict[str, Any]], 
                                       ai_response, tool_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Update message history for next round while preserving context.
        
        Args:
            current_messages: Current message list
            ai_response: AI's response with tool calls
            tool_results: Results from tool execution
            
        Returns:
            Updated message list for next round
        """
        updated_messages = current_messages.copy()
        
        # Add AI's response with tool calls
        updated_messages.append({"role": "assistant", "content": ai_response.content})
        
        # Add tool results
        if tool_results:
            updated_messages.append({"role": "user", "content": tool_results})
        
        return updated_messages
    
    def _make_final_call_without_tools(self, messages: List[Dict[str, Any]], 
                                      system_content: str) -> str:
        """
        Make final API call without tools to get conclusive response.
        
        Args:
            messages: Message history
            system_content: System prompt content
            
        Returns:
            Final response text
        """
        final_params = {
            **self.base_params,
            "messages": messages,
            "system": system_content
        }
        
        try:
            final_response = self.client.messages.create(**final_params)
            return self._extract_final_text(final_response)
        except Exception as e:
            raise APIError(f"Final API call failed: {str(e)}")
    
    def _extract_final_text(self, response) -> str:
        """
        Safely extract text from API response.
        
        Args:
            response: API response object
            
        Returns:
            Response text content
        """
        try:
            return response.content[0].text
        except (IndexError, AttributeError) as e:
            raise APIError(f"Failed to extract text from response: {str(e)}")
    
    def _execute_tools_with_error_handling(self, tool_calls, tool_manager) -> Tuple[List[Dict[str, Any]], List[str]]:
        """
        Execute tools with comprehensive error handling.
        
        Args:
            tool_calls: List of tool calls to execute
            tool_manager: Manager to execute tools
            
        Returns:
            Tuple of (successful_results, error_messages)
        """
        successful_results = []
        error_messages = []
        
        for tool_call in tool_calls:
            try:
                result = tool_manager.execute_tool(tool_call.name, **tool_call.input)
                successful_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_call.id,
                    "content": result
                })
            except ToolExecutionError as e:
                error_msg = f"Tool '{tool_call.name}' failed: {str(e)}"
                error_messages.append(error_msg)
                successful_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_call.id,
                    "content": f"Error: {error_msg}",
                    "is_error": True
                })
            except Exception as e:
                # Catch-all for unexpected errors
                error_msg = f"Unexpected error in tool '{tool_call.name}': {str(e)}"
                error_messages.append(error_msg)
                successful_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_call.id,
                    "content": f"Error: {error_msg}",
                    "is_error": True
                })
        
        return successful_results, error_messages
    
    def _make_api_call_with_retry(self, api_params: Dict[str, Any], max_retries: int = 2) -> Any:
        """
        Make API call with retry logic for transient failures.
        
        Args:
            api_params: Parameters for API call
            max_retries: Maximum number of retry attempts
            
        Returns:
            API response object
            
        Raises:
            APIError: If all retry attempts fail
        """
        for attempt in range(max_retries + 1):
            try:
                return self.client.messages.create(**api_params)
            except Exception as e:
                if attempt == max_retries:
                    raise APIError(f"API call failed after {max_retries + 1} attempts: {str(e)}")
                time.sleep(0.5 * (attempt + 1))  # Exponential backoff