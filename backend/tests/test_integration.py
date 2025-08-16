#!/usr/bin/env python3
"""
Integration tests to diagnose actual system issues
"""

import unittest
import sys
import os
import tempfile
import shutil

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag_system import RAGSystem
from config import Config
from vector_store import VectorStore
from search_tools import CourseSearchTool, ToolManager
from ai_generator import AIGenerator


class TestRealSystemIntegration(unittest.TestCase):
    """Test the actual system with real configuration"""
    
    def setUp(self):
        """Set up test with temporary directory"""
        self.temp_dir = tempfile.mkdtemp()
        self.temp_chroma_path = os.path.join(self.temp_dir, "test_chroma")
        
    def tearDown(self):
        """Clean up temporary directory"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_vector_store_initialization(self):
        """Test that vector store initializes correctly"""
        try:
            vector_store = VectorStore(
                chroma_path=self.temp_chroma_path,
                embedding_model="all-MiniLM-L6-v2",  # Using same as config
                max_results=5
            )
            
            # Test basic operations
            course_count = vector_store.get_course_count()
            self.assertIsInstance(course_count, int)
            print(f"✅ VectorStore initialized successfully. Course count: {course_count}")
            
        except Exception as e:
            self.fail(f"VectorStore initialization failed: {e}")
    
    def test_course_search_tool_with_empty_store(self):
        """Test CourseSearchTool with empty vector store"""
        try:
            vector_store = VectorStore(
                chroma_path=self.temp_chroma_path,
                embedding_model="all-MiniLM-L6-v2",
                max_results=5
            )
            
            search_tool = CourseSearchTool(vector_store)
            
            # Test search on empty store
            result = search_tool.execute("test query")
            print(f"Search result on empty store: {result}")
            
            # Should return "no content found" message
            self.assertIn("No relevant content found", result)
            print("✅ CourseSearchTool handles empty store correctly")
            
        except Exception as e:
            self.fail(f"CourseSearchTool test failed: {e}")
    
    def test_tool_manager_registration(self):
        """Test tool manager with real tools"""
        try:
            vector_store = VectorStore(
                chroma_path=self.temp_chroma_path,
                embedding_model="all-MiniLM-L6-v2",
                max_results=5
            )
            
            tool_manager = ToolManager()
            search_tool = CourseSearchTool(vector_store)
            
            # Register tool
            tool_manager.register_tool(search_tool)
            
            # Test tool definitions
            definitions = tool_manager.get_tool_definitions()
            self.assertEqual(len(definitions), 1)
            self.assertEqual(definitions[0]["name"], "search_course_content")
            
            # Test tool execution
            result = tool_manager.execute_tool("search_course_content", query="test")
            self.assertIsInstance(result, str)
            
            print("✅ ToolManager works correctly with real tools")
            
        except Exception as e:
            self.fail(f"ToolManager test failed: {e}")
    
    def test_config_loading(self):
        """Test configuration loading"""
        try:
            # Test if we can load config
            config = Config()
            
            # Check critical values
            self.assertIsNotNone(config.ANTHROPIC_API_KEY)
            self.assertIsNotNone(config.EMBEDDING_MODEL)
            self.assertIsNotNone(config.CHROMA_PATH)
            
            print(f"✅ Config loaded successfully")
            print(f"  - API Key present: {'yes' if config.ANTHROPIC_API_KEY else 'no'}")
            print(f"  - Embedding model: {config.EMBEDDING_MODEL}")
            print(f"  - Chroma path: {config.CHROMA_PATH}")
            print(f"  - Max results: {config.MAX_RESULTS}")
            
        except Exception as e:
            print(f"❌ Config loading failed: {e}")
            raise
    
    def test_ai_generator_with_real_config(self):
        """Test AIGenerator with real configuration (without API call)"""
        try:
            config = Config()
            
            # Check if API key is available
            if not config.ANTHROPIC_API_KEY or config.ANTHROPIC_API_KEY == "your_api_key_here":
                print("⚠️  No real API key configured, skipping AI generator test")
                return
            
            ai_generator = AIGenerator(config.ANTHROPIC_API_KEY, config.ANTHROPIC_MODEL)
            
            # Test initialization
            self.assertIsNotNone(ai_generator.client)
            self.assertEqual(ai_generator.model, config.ANTHROPIC_MODEL)
            
            print("✅ AIGenerator initialized successfully with real config")
            
        except Exception as e:
            self.fail(f"AIGenerator initialization failed: {e}")


class TestActualDataIntegration(unittest.TestCase):
    """Test with actual course data if available"""
    
    def test_actual_vector_store_data(self):
        """Test with the actual chroma database"""
        try:
            config = Config()
            
            # Test if actual chroma database exists
            if not os.path.exists(config.CHROMA_PATH):
                print(f"⚠️  No existing chroma database found at {config.CHROMA_PATH}")
                return
            
            vector_store = VectorStore(
                chroma_path=config.CHROMA_PATH,
                embedding_model=config.EMBEDDING_MODEL,
                max_results=config.MAX_RESULTS
            )
            
            # Test basic operations
            course_count = vector_store.get_course_count()
            print(f"Existing course count: {course_count}")
            
            if course_count > 0:
                # Test course titles
                course_titles = vector_store.get_existing_course_titles()
                print(f"Course titles: {course_titles}")
                
                # Test search with actual data
                search_tool = CourseSearchTool(vector_store)
                result = search_tool.execute("introduction")
                print(f"Search result length: {len(result)}")
                
                if "No relevant content found" in result:
                    print("❌ Search returned no results despite having courses")
                    print(f"Full result: {result}")
                else:
                    print("✅ Search returned results")
            else:
                print("❌ No courses found in existing database")
                
        except Exception as e:
            print(f"❌ Actual data test failed: {e}")
            raise


class TestSystemEndToEnd(unittest.TestCase):
    """End-to-end system tests"""
    
    def test_rag_system_query_flow(self):
        """Test complete RAG system query flow with debugging"""
        try:
            config = Config()
            
            # Skip if no API key
            if not config.ANTHROPIC_API_KEY or config.ANTHROPIC_API_KEY == "your_api_key_here":
                print("⚠️  No API key configured, skipping end-to-end test")
                return
            
            # Create RAG system
            rag_system = RAGSystem(config)
            
            # Test analytics first
            analytics = rag_system.get_course_analytics()
            print(f"Course analytics: {analytics}")
            
            if analytics["total_courses"] == 0:
                print("❌ No courses loaded in RAG system")
                return
            
            # Test actual query (this might fail due to API issues)
            try:
                response, sources = rag_system.query("What is covered in the first course?")
                print(f"Query response: {response}")
                print(f"Sources: {sources}")
                
                if "query failed" in response.lower():
                    print("❌ Query returned 'query failed' message")
                else:
                    print("✅ Query completed successfully")
                    
            except Exception as query_error:
                print(f"❌ Query execution failed: {query_error}")
                # This might be the root cause of the "query failed" issue
                
        except Exception as e:
            print(f"❌ RAG system test failed: {e}")
            raise


def run_integration_tests():
    """Run integration tests with detailed output"""
    
    print("=" * 80)
    print("RUNNING INTEGRATION TESTS")
    print("=" * 80)
    
    # Load test suites
    suite = unittest.TestSuite()
    
    # Add tests in logical order
    suite.addTest(TestRealSystemIntegration('test_config_loading'))
    suite.addTest(TestRealSystemIntegration('test_vector_store_initialization'))
    suite.addTest(TestRealSystemIntegration('test_course_search_tool_with_empty_store'))
    suite.addTest(TestRealSystemIntegration('test_tool_manager_registration'))
    suite.addTest(TestRealSystemIntegration('test_ai_generator_with_real_config'))
    suite.addTest(TestActualDataIntegration('test_actual_vector_store_data'))
    suite.addTest(TestSystemEndToEnd('test_rag_system_query_flow'))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_integration_tests()
    sys.exit(0 if success else 1)