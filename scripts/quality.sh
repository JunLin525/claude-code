#!/bin/bash

# Run all code quality checks
echo "Running comprehensive code quality checks..."
echo "================================================"

# Format code
echo "1. Formatting code with black..."
uv run black backend/ main.py
echo ""

# Lint code
echo "2. Running ruff linter..."
uv run ruff check backend/ main.py
echo ""

# Type check
echo "3. Running mypy type checker..."
uv run mypy backend/ main.py
echo ""

# Run tests
echo "4. Running tests..."
cd backend && uv run python tests/run_tests.py
cd ..
echo ""

echo "================================================"
echo "All code quality checks complete!"