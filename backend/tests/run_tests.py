#!/usr/bin/env python3
"""
Test runner script for diagnosing RAG system issues
"""

import unittest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def run_tests():
    """Run all test suites and generate report"""
    
    print("=" * 80)
    print("RUNNING RAG SYSTEM DIAGNOSTIC TESTS")
    print("=" * 80)
    
    # Discover and run tests
    test_loader = unittest.TestLoader()
    test_suite = test_loader.discover('tests', pattern='test_*.py')
    
    # Run tests with detailed output
    runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout)
    result = runner.run(test_suite)
    
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    if result.failures:
        print("\nFAILURES:")
        print("-" * 40)
        for test, traceback in result.failures:
            print(f"FAILED: {test}")
            print(f"Traceback: {traceback}")
            print("-" * 40)
    
    if result.errors:
        print("\nERRORS:")
        print("-" * 40)
        for test, traceback in result.errors:
            print(f"ERROR: {test}")
            print(f"Traceback: {traceback}")
            print("-" * 40)
    
    if result.wasSuccessful():
        print("\n✅ ALL TESTS PASSED")
        return True
    else:
        print(f"\n❌ {len(result.failures + result.errors)} TESTS FAILED")
        return False

if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)