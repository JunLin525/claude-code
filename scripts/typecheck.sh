#!/bin/bash

# Run mypy type checker
echo "Running mypy type checker..."
uv run mypy backend/ main.py

echo "Type checking complete!"