#!/bin/bash
cd "$(dirname "$0")"
source venv/bin/activate
echo ""
echo "  YouTube Face Finder"
echo "  Open http://localhost:8000 in your browser"
echo ""
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
