#!/bin/bash

# Format code with black
echo "Running black formatter..."
uv run black backend/ main.py

echo "Code formatting complete!"