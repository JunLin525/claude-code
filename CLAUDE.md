# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

### Setup & Installation
```bash
# Install dependencies
uv sync

# Set up environment
cp .env.example .env
# Edit .env to add your ANTHROPIC_API_KEY
```

### Running the Application
```bash
# Quick start
chmod +x run.sh
./run.sh

# Manual start (development mode with reload)
cd backend && uv run uvicorn app:app --reload --port 8000

# Access points
# - Web Interface: http://localhost:8000
# - API Documentation: http://localhost:8000/docs
```

### Development Workflow
```bash
# Add new course documents to docs/ folder
# Documents should follow format:
# Line 1: Course Title: [title]
# Line 2: Course Link: [url]
# Line 3: Course Instructor: [instructor]
# Line 4+: Lesson N: [title] markers with content

# Clear and rebuild vector database (if needed)
# No specific command - delete backend/chroma_db/ folder and restart
```

### Code Quality Tools
```bash
# Format code with black
./scripts/format.sh

# Lint code with ruff
./scripts/lint.sh

# Type check with mypy
./scripts/typecheck.sh

# Run all quality checks (format, lint, typecheck, tests)
./scripts/quality.sh

# Individual commands (if needed)
uv run black backend/ main.py
uv run ruff check backend/ main.py
uv run mypy backend/ main.py
```

## Architecture Overview

### Core System Design
This is a **Retrieval-Augmented Generation (RAG) system** with a **tool-based architecture** where Claude AI intelligently decides when to search course materials vs. use general knowledge.

### Key Architectural Components

**1. RAG System (`rag_system.py`)** - Central orchestrator
- Coordinates between document processing, vector storage, AI generation, and session management
- Manages tool-based search workflow where Claude decides when to search

**2. Vector Storage Strategy** - Dual ChromaDB collections
- `course_catalog` collection: Course metadata with semantic course name matching
- `course_content` collection: Text chunks with course/lesson filtering
- Smart course resolution: Partial course names resolved via semantic search

**3. AI Tool Architecture** (`search_tools.py`, `ai_generator.py`)
- **Tool System**: Pluggable tools implementing abstract `Tool` interface
- **Intelligent Search**: Claude analyzes queries and decides whether to use search tools
- **Source Tracking**: Tools track which course materials were used for responses

**4. Document Processing Pipeline** (`document_processor.py`)
- **Structured Parsing**: Extracts course metadata, lesson markers, and content
- **Smart Chunking**: Sentence-based chunking with overlap, preserves context
- **Context Enhancement**: Adds course/lesson prefixes to chunks for better retrieval

**5. Session Management** (`session_manager.py`)
- Maintains conversation history with configurable limits
- Formats previous exchanges for AI context

### Request Flow Architecture
```
Frontend (script.js) → FastAPI (app.py) → RAG System → Claude AI → Search Tools → Vector Store → Response Assembly
```

**Key Flow Characteristics:**
- **Tool Decision**: Claude autonomously decides when to search vs. use general knowledge
- **Parallel Processing**: Search tool and vector store operations can run concurrently
- **Context Preservation**: Session history and conversation context maintained throughout
- **Source Attribution**: Search results tracked and returned to UI for transparency

### Configuration & Models

**Config System** (`config.py`):
- Environment-based configuration with sensible defaults
- Key settings: chunk size (800), overlap (100), max results (5), conversation history (2)

**Data Models** (`models.py`):
- `Course`: Title, instructor, lessons, links
- `Lesson`: Number, title, optional link  
- `CourseChunk`: Content with course/lesson metadata for vector storage

### Frontend Integration
- **Static File Serving**: FastAPI serves frontend files with no-cache headers for development
- **Session Persistence**: Frontend maintains session IDs for conversation continuity
- **Loading States**: UI shows loading animations during processing
- **Source Display**: Collapsible sources section shows which materials informed responses

### Development Notes
- **Vector Database**: ChromaDB persisted in `backend/chroma_db/`
- **Document Processing**: Course documents in `docs/` auto-loaded on startup
- **API Documentation**: FastAPI auto-generates docs at `/docs` endpoint
- **Environment**: Uses `uv` for dependency management, requires Python 3.13+
- **API Key**: Anthropic Claude API key required in `.env` file
- always use uv to run the server do not use pip directly