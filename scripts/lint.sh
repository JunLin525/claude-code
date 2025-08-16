#!/bin/bash

# Run ruff linter
echo "Running ruff linter..."
uv run ruff check backend/ main.py

echo "Linting complete!"