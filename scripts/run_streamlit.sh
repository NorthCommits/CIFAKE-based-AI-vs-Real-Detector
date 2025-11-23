#!/bin/bash

set -e

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_ROOT"

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Check if streamlit is installed
if ! command -v streamlit &> /dev/null; then
    echo "Error: Streamlit not found. Please install dependencies:"
    echo "  pip install -r requirements.txt"
    exit 1
fi

# Run Streamlit app
echo "Starting Streamlit app..."
echo "Open your browser to http://localhost:8501"
echo ""

streamlit run src/streamlit_app.py --server.port 8501 --server.address localhost

